# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini with its DFlash 2 draft (KRAFTON/Raon-1-mini-dflash2), CPU only.

- the speculative config the draft resolves to (DFlash 2, 8 query tokens,
  taps 2 / 7 / 12 / 17 / 22 of 4 x 2560 = the draft's fc input 51200);
- the draft built on the meta device and fed meta tensors with its
  checkpoint's header shapes: every tensor consumed, every parameter loaded
  except the ones it shares with the target (embedding, LM head);
- the target's taps (`Raon1MiniModel.forward` on stub layers) and its
  SupportsEagle3 hooks;
- the RDA verify path (`Raon1MiniRDA._forward` with spec rows, the kernels
  stubbed): q / k / v reach `fused_recurrent_kda` with one token stride and v
  carries the write-gate scale.

    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
        pytest tests/models/raon1_mini/test_raon1_mini_dflash2.py -q
"""

import json
import os
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

CKPT = Path(os.environ.get("RAON1_MINI_CKPT", "/mnt/8tb-usb/models/Raon-1-mini"))
DRAFT = Path(
    os.environ.get("RAON1_MINI_DFLASH2_CKPT", "/mnt/8tb-usb/models/Raon-1-mini-dflash2")
)
NUM_SPEC = 7

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}

# The module-scoped distributed setup outlives single tests.
pytestmark = pytest.mark.skip_global_cleanup

needs_checkpoints = pytest.mark.skipif(
    not ((CKPT / "config.json").exists() and (DRAFT / "config.json").exists()),
    reason=f"Raon-1-mini ({CKPT}) or its DFlash 2 draft ({DRAFT}) not found",
)


def draft_headers() -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    index = json.loads((DRAFT / "model.safetensors.index.json").read_text())
    out = {}
    for file in sorted(set(index["weight_map"].values())):
        with open(DRAFT / file, "rb") as fh:
            (size,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(size))
        for name, info in header.items():
            if name != "__metadata__":
                out[name] = (_DTYPES[info["dtype"]], tuple(info["shape"]))
    assert set(out) == set(index["weight_map"])
    return out


@pytest.fixture(scope="module")
def spec_config():
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    # MLA attention asks the device for its compute units at init.
    platform_cls = type(current_platform)
    saved = platform_cls.__dict__.get("num_compute_units")
    platform_cls.num_compute_units = classmethod(lambda cls, *a, **k: 40)
    model_config = ModelConfig(model=str(CKPT), max_model_len=4096, enforce_eager=True)
    parallel_config = ParallelConfig()
    speculative_config = SpeculativeConfig(
        method="dflash",
        model=str(DRAFT),
        num_speculative_tokens=NUM_SPEC,
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype="auto"),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )
    fd, store = tempfile.mkstemp()
    os.close(fd)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=f"file://{store}",
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            yield vllm_config
    finally:
        torch.set_default_dtype(dtype)
        if saved is None:
            del platform_cls.num_compute_units
        else:
            platform_cls.num_compute_units = saved
        cleanup_dist_env_and_memory()
        if os.path.exists(store):
            os.unlink(store)


@needs_checkpoints
def test_draft_config(spec_config):
    from vllm.model_executor.models.qwen3_dflash import (
        _get_dflash_fc_input_size,
        dflash_has_any_non_causal,
        dflash_has_any_sliding,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        dflash_aux_feature_size,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import (
        DFlash2SpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    spec = spec_config.speculative_config
    target = spec_config.model_config.hf_text_config
    draft = spec.draft_model_config.hf_config
    assert draft.architectures == ["DFlash2DraftModel"]
    assert isinstance(spec.speculator_config, DFlash2SpeculatorConfig)
    # Fill-in layout: the bonus token plus one mask query per draft token.
    assert spec.speculator_config.num_query_tokens == NUM_SPEC + 1
    taps = get_eagle3_aux_layers_from_config(spec)
    assert taps == (2, 7, 12, 17, 22)
    assert taps == tuple(i + 1 for i in draft.dflash_config["target_layer_ids"])
    width = target.raon_mhc_streams * target.hidden_size
    assert dflash_aux_feature_size(spec_config) == width == 10240
    assert _get_dflash_fc_input_size(spec_config) == len(taps) * width == 51200
    assert draft.dflash_config["target_feature_size"] == 51200
    assert dflash_has_any_non_causal(draft) and dflash_has_any_sliding(draft)
    assert draft.dflash_config["mask_token_id"] < target.vocab_size


@needs_checkpoints
def test_draft_every_tensor_and_parameter_loaded(spec_config, monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models import qwen3_dflash
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    loaded: list[set[str]] = []

    class RecordingLoader(qwen3_dflash.AutoWeightsLoader):
        def load_weights(self, *args, **kwargs):
            names = super().load_weights(*args, **kwargs)
            loaded.append(set(names))
            return names

    monkeypatch.setattr(qwen3_dflash, "AutoWeightsLoader", RecordingLoader)
    with set_current_vllm_config(spec_config), torch.device("meta"):
        model = DFlash2Qwen3ForCausalLM(vllm_config=spec_config)

    draft = spec_config.speculative_config.draft_model_config.hf_config
    for layer in model.model.layers:
        assert layer.self_attn.causal is False
        assert layer.self_attn.sliding_window == 2048
        assert (layer.self_attn.num_heads, layer.self_attn.num_kv_heads) == (20, 5)
        for conv in (layer.attention_conv, layer.mlp_conv):
            assert conv.block_size == NUM_SPEC + 1
            assert (conv.taps, conv.group_size) == (2, 16)
    selector = model.model.candidate_selector
    assert selector.top_k == draft.dflash_config["selector_top_k"] == 16
    assert selector.hidden_projection.weight.shape == (256, 2560)
    assert model.model.fc.weight.shape == (2560, 51200)
    assert model.draft_id_to_target_id is None

    headers = draft_headers()
    model.load_weights(
        (name, torch.empty(shape, dtype=dtype, device="meta"))
        for name, (dtype, shape) in headers.items()
    )
    # The outermost loader (the CausalLM) reports full parameter names.
    got = loaded[-1]
    params = set(dict(model.named_parameters()))
    assert got <= params
    # Shared with the target at load (load_dflash_model), or unused (no
    # mask_embedding.pt in the release).
    assert params - got == {
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.mask_embedding",
    }
    # q / k / v and gate / up land in their stacked parameters.
    assert "model.layers.0.self_attn.qkv_proj.weight" in got
    assert "model.layers.4.mlp.gate_up_proj.weight" in got
    assert len(headers) == len(got) + 5 * 3  # 5 layers: q/k/v -> 1, gate/up -> 1


@needs_checkpoints
def test_target_eagle3_hooks(spec_config):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.interfaces import supports_eagle3
    from vllm.models.raon1_mini.amd.model import Raon1MiniForCausalLM
    from vllm.models.raon1_mini.amd.rda import Raon1MiniRDA

    with set_current_vllm_config(spec_config), torch.device("meta"):
        model = Raon1MiniForCausalLM(vllm_config=spec_config)
    assert supports_eagle3(model)
    assert model.get_eagle3_default_aux_hidden_state_layers() == (2, 7, 12, 17, 22)
    model.set_aux_hidden_state_layers((22, 2, 7, 17, 12, 7))
    assert model.model.aux_hidden_state_layers == (2, 7, 12, 17, 22)
    with pytest.raises(ValueError, match="aux hidden state layers"):
        model.set_aux_hidden_state_layers((2, 26))
    # One recurrent state per verify position; the conv window grows by NUM_SPEC.
    rda = model.model.layers[0].self_attn
    assert isinstance(rda, Raon1MiniRDA) and rda.num_spec == NUM_SPEC
    conv_shape, _ = rda.get_state_shape()
    assert rda.conv_size - 1 + NUM_SPEC in conv_shape


class _StubLayer(nn.Module):
    def __init__(self, idx: int) -> None:
        super().__init__()
        self.idx = idx

    def forward(self, positions, stream):
        return (stream.float() * 1.5 + self.idx + 1).to(stream.dtype)


def test_taps_are_the_carriers_after_each_layer():
    from vllm.models.raon1_mini.amd.model import Raon1MiniModel

    num_layers, n, c, tokens = 6, 4, 8, 3
    model = Raon1MiniModel.__new__(Raon1MiniModel)
    nn.Module.__init__(model)
    model.num_streams = n
    model.layers = nn.ModuleList(_StubLayer(i) for i in range(num_layers))
    model.norm = lambda x: x
    embeds = torch.randn(tokens, c, dtype=torch.bfloat16)
    positions = torch.arange(tokens)

    carriers = [embeds.unsqueeze(1).expand(-1, n, -1).contiguous()]
    for layer in model.layers:
        carriers.append(layer(positions, carriers[-1]))

    model.aux_hidden_state_layers = ()
    plain = model(None, positions, embeds)
    assert isinstance(plain, torch.Tensor)

    model.aux_hidden_state_layers = (0, 2, 5, num_layers)
    hidden, aux = model(None, positions, embeds)
    assert torch.equal(hidden, plain)
    assert len(aux) == 4
    for tap, ids in zip(aux, model.aux_hidden_state_layers):
        # [T, 4 * C], stream-major: stream s at columns [s * C, (s + 1) * C).
        assert tap.shape == (tokens, n * c)
        assert torch.equal(tap.view(tokens, n, c), carriers[ids])


# ------------------------------------------------------------- RDA verify


def _stub_rda(heads: int, head_dim: int, width: int):
    from vllm.models.raon1_mini.amd.rda import Raon1MiniRDA

    rda = Raon1MiniRDA.__new__(Raon1MiniRDA)
    nn.Module.__init__(rda)
    rda.prefix = "model.layers.0.self_attn"
    rda.head_dim = head_dim
    rda.local_num_heads = heads
    rda.local_projection_size = heads * head_dim
    rda.conv1d = SimpleNamespace(
        weight=torch.zeros(3 * heads * head_dim, 1, width), bias=None
    )
    rda.A_log = torch.zeros(heads)
    rda.dt_bias = torch.zeros(heads * head_dim)
    rda.gate_lower_bound = -5.0
    return rda


def test_rda_verify_rows_share_one_stride(monkeypatch):
    from vllm.models.raon1_mini.amd import rda as rda_mod
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    heads, d, width, reqs, q_len = 2, 16, 4, 2, 3
    p = heads * d
    t = reqs * q_len
    rda = _stub_rda(heads, d, width)
    rda.kv_cache = (
        torch.zeros(8, width - 1 + q_len - 1, 3 * p),
        torch.zeros(8 * q_len, heads, d, d),
    )
    seen = {}

    def conv_update(x, conv_state, weight, bias, activation, out, **kw):
        assert kw["num_accepted_tokens"] is not None
        out.copy_(x)
        return out

    def recurrent(q, k, v, raw_g, raw_beta, out=None, **kw):
        # The kernel's contract (fused_recurrent_kda_fwd asserts it).
        assert q.stride(1) == k.stride(1) == v.stride(1)
        assert kw["num_accepted_tokens"] is not None
        seen["v"] = v.clone()
        o = torch.zeros_like(v) if out is None else out
        o.copy_(v)
        return o, None

    monkeypatch.setattr(rda_mod, "causal_conv1d_update", conv_update)
    monkeypatch.setattr(rda_mod, "fused_recurrent_kda", recurrent)
    m = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=reqs,
        num_spec_decode_tokens=t,
        num_actual_tokens=t,
        spec_query_start_loc=torch.arange(0, t + 1, q_len, dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(t, dtype=torch.int32).view(reqs, q_len),
        spec_sequence_masks=torch.ones(reqs, dtype=torch.bool),
        num_accepted_tokens=torch.ones(reqs, dtype=torch.int32),
    )
    monkeypatch.setattr(
        rda_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={rda.prefix: m}),
    )

    g = torch.Generator().manual_seed(3)
    mixed_qkv = torch.randn(t, 3 * p, generator=g).to(torch.bfloat16)
    beta_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    w_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    v_scale = rda_mod.rda_value_scale(beta_raw, w_raw).unsqueeze(0)
    g1 = torch.randn(1, t, heads, d, generator=g).to(torch.bfloat16)
    out = torch.zeros(1, t, heads, d, dtype=torch.bfloat16)
    before = mixed_qkv.clone()
    rda._forward(
        mixed_qkv=mixed_qkv,
        g1=g1,
        beta=beta_raw.unsqueeze(0),
        v_scale=v_scale,
        core_attn_out=out,
    )
    assert torch.equal(mixed_qkv, before), "the projection output is not written"
    want = rda_mod._scale_v(mixed_qkv[:, 2 * p :], v_scale[0], d).view(t, heads, d)
    assert torch.equal(seen["v"][0], want)
    assert torch.equal(out[0], want)

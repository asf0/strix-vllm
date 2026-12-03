# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini weight loading, CPU only, no weight data read.

Builds the model on the meta device and feeds `load_weights` meta tensors
with the shapes and dtypes of the checkpoint's safetensors headers, so the
real loaders (merged-linear shards, packed conv, interleaved expert rows,
mHC fields) check every shape. Asserts that every checkpoint tensor lands in
a parameter, every parameter is loaded, and every merged parameter receives
each of its shards (each expert's gate / up / down weight and scale).

    RAON1_MINI_CKPT=/path/to/Raon-1-mini HIP_VISIBLE_DEVICES= \
        pytest tests/models/raon1_mini/test_raon1_mini_weights.py -q
"""

import json
import os
import struct
import tempfile
from collections import defaultdict
from pathlib import Path

import pytest
import torch

CKPT = Path(os.environ.get("RAON1_MINI_CKPT", "/mnt/8tb-usb/models/Raon-1-mini"))

pytestmark = pytest.mark.skipif(
    not (CKPT / "model.safetensors.index.json").exists(),
    reason=f"Raon-1-mini checkpoint not found at {CKPT} (set RAON1_MINI_CKPT)",
)

_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "U8": torch.uint8,
    "I8": torch.int8,
}


def checkpoint_headers(path: Path) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Name -> (dtype, shape) from the safetensors headers only."""
    index = json.loads((path / "model.safetensors.index.json").read_text())
    out = {}
    for file in sorted(set(index["weight_map"].values())):
        with open(path / file, "rb") as fh:
            (size,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(size))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            out[name] = (_DTYPES[info["dtype"]], tuple(info["shape"]))
    assert set(out) == set(index["weight_map"]), "index and headers disagree"
    return out


@pytest.fixture(scope="module")
def meta_model():
    from vllm.config import (
        CacheConfig,
        ModelConfig,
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
    model_config = ModelConfig(
        model=str(CKPT), trust_remote_code=False, max_model_len=4096, enforce_eager=True
    )
    vllm_config = VllmConfig(
        model_config=model_config, cache_config=CacheConfig(cache_dtype="auto")
    )
    fd, store = tempfile.mkstemp()
    os.close(fd)
    from vllm.models.raon1_mini.amd.model import Raon1MiniForCausalLM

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
            with torch.device("meta"):
                model = Raon1MiniForCausalLM(vllm_config=vllm_config)
            yield model, vllm_config
    finally:
        torch.set_default_dtype(dtype)
        if saved is None:
            del platform_cls.num_compute_units
        else:
            platform_cls.num_compute_units = saved
        cleanup_dist_env_and_memory()
        if os.path.exists(store):
            os.unlink(store)


def test_config_layers():
    from vllm.models.raon1_mini.config import Raon1MiniConfig

    config = Raon1MiniConfig(**json.loads((CKPT / "config.json").read_text()))
    mla = [i for i in range(config.num_hidden_layers) if not config.is_rda_layer(i)]
    assert mla == [3, 7, 11, 15, 19, 23, 24]
    assert config.layer_types.count("linear_attention") == 18
    assert not config.is_moe_layer(0) and all(
        config.is_moe_layer(i) for i in range(1, 25)
    )
    assert config.rda_decay_rank == 128


def test_every_tensor_and_parameter_loaded(meta_model):
    from vllm.models.raon1_mini.amd.model import raon_weight_target

    model, vllm_config = meta_model
    config = vllm_config.model_config.hf_text_config
    headers = checkpoint_headers(CKPT)
    params = dict(model.named_parameters())

    # Which shards each merged parameter receives.
    shards: dict[str, set] = defaultdict(set)
    targets = {}
    for name in headers:
        target = raon_weight_target(name, config)
        assert target is not None, f"{name} is dropped"
        param_name, how = target
        assert param_name in params, f"{name} -> {param_name}: no such parameter"
        targets[name] = target
        if how[0] in ("shard", "mhc"):
            shards[param_name].add(how[1])
        elif how[0] == "expert":
            shards[param_name].add((how[1], how[2]))

    loaded = model.load_weights(
        (name, torch.empty(shape, dtype=dtype, device="meta"))
        for name, (dtype, shape) in headers.items()
    )
    missing = sorted(set(params) - loaded)
    assert not missing, f"parameters never loaded: {missing[:20]} ({len(missing)})"
    assert loaded <= set(params)

    experts = config.num_experts
    for param_name, got in shards.items():
        if ".in_proj." in param_name:
            assert got == set(range(7)), (param_name, got)
        elif ".conv1d." in param_name or ".fused_qkv_a_proj." in param_name:
            assert got == {0, 1, 2}, (param_name, got)
        elif ".gate_up_proj." in param_name:
            assert got == {0, 1}, (param_name, got)
        elif "_raon_mhc." in param_name:
            field = param_name.rsplit(".", 1)[1]
            want = {
                "phi": {"phi_pre", "phi_post", "res.phi_z"},
                "alpha": {"alpha_pre", "alpha_post", "res.alpha_z"},
                "bias": {"b_pre", "b_post", "res.b_z"},
                "eta": {"res.eta"},
            }[field]
            assert got == want, (param_name, got)
        elif ".experts.w13_" in param_name:
            want = {(e, p) for e in range(experts) for p in ("gate_proj", "up_proj")}
            assert got == want, param_name
        elif ".experts.w2_" in param_name:
            assert got == {(e, "down_proj") for e in range(experts)}, param_name
        else:
            raise AssertionError(f"unexpected merged parameter {param_name}")

    # Merged shard sizes add up to the parameter (RDA in_proj: plus padding).
    in_proj = params["model.layers.0.self_attn.in_proj.weight"]
    rows = sum(
        headers[f"model.layers.0.self_attn.{p}.weight"][1][0]
        for p in (
            "q_proj",
            "k_proj",
            "v_proj",
            "g_proj",
            "f_a_proj",
            "b_proj",
            "rda_w_proj",
        )
    )
    assert rows <= in_proj.shape[0] < rows + 16 and in_proj.shape[0] % 16 == 0
    fused = params["model.layers.3.self_attn.fused_qkv_a_proj.weight"]
    assert fused.shape[0] == sum(
        headers[f"model.layers.3.self_attn.{p}.weight"][1][0]
        for p in ("q_a_proj", "kv_a_proj_with_mqa", "g_proj")
    )

    # Steering vectors only on the configured layers.
    steered = {
        int(n.split(".")[2]) for n in headers if n.endswith("reasoning_effort_steering")
    }
    assert steered == set(config.reasoning_effort_steering["layers"])


def test_expert_rows_interleaved():
    """Gate rows land at 2i, up rows at 2i + 1 (the Inkling2 w13 layout)."""
    from types import SimpleNamespace

    from vllm.models.raon1_mini.amd.moe import Raon1MiniExperts

    config = SimpleNamespace(
        num_experts=2,
        num_experts_per_token=1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        hidden_size=64,
        moe_intermediate_size=32,
    )
    experts = Raon1MiniExperts(config)
    gate = torch.randn(32, 64).to(torch.float8_e4m3fn)
    up = torch.randn(32, 64).to(torch.float8_e4m3fn)
    gs = torch.randint(110, 130, (32, 2), dtype=torch.uint8)
    us = torch.randint(110, 130, (32, 2), dtype=torch.uint8)
    experts.load_expert(gate, 1, "gate_proj", False)
    experts.load_expert(up, 1, "up_proj", False)
    experts.load_expert(gs, 1, "gate_proj", True)
    experts.load_expert(us, 1, "up_proj", True)
    w = experts.w13_weight.data[1].view(torch.uint8)
    assert torch.equal(w[0::2], gate.view(torch.uint8))
    assert torch.equal(w[1::2], up.view(torch.uint8))
    s = experts.w13_weight_scale.data[1]
    assert torch.equal(s[0::2], gs) and torch.equal(s[1::2], us)

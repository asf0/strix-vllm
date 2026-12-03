# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini (KRAFTON) on ROCm.

25 decoder layers on a 4-stream Raon_mHC residual (`mhc.py`): 18 Raon Delta
Attention layers (`rda.py`, Kimi Delta Attention with a split write gate) and
7 NoPE MLA layers with a sigmoid output gate (0-based 3, 7, ..., 23, 24; the
Kimi-K3 ROCm MLA wrapper, latent KV 512 + 64), a dense SiTU-GLU MLP in layer 0
and a 128-expert top-6 MXFP8 MoE with one shared expert in layers 1-24
(`moe.py`). Untied bf16 LM head over a 259,840-token vocabulary.

Reasoning-effort steering: the checkpoint's fp32 vectors
(`model.layers.L.moe.reasoning_effort_steering`, alpha 1) are added to the MoE
output of the listed layers as `bf16(fp32(moe_out) + alpha * c)`. vLLM gives
the model no per-request effort here, so one alpha applies to every token: the
`RAON_REASONING_EFFORT` env var (none / low / medium / high / xhigh / max;
default: the config's default effort, "high", alpha 0.05), or
`RAON_REASONING_EFFORT_ALPHA` (a number) directly. "none" (thinking off) uses
the config's "none" alpha when above 0, else 0.1, as the checkpoint's own
`set_reasoning_effort` does.

No torch.compile (as the kimi_k3 / inkling2 ROCm ports): the forward is plain
torch and graph-capture safe; the RDA core breaks capture only under breakable
CUDA graphs.

Speculative decoding (KRAFTON/Raon-1-mini-dflash2, `DFlash2DraftModel`): the
draft reads the 4-stream carrier, not the stream mean. Aux id `L` (vLLM's
1-based layer boundaries; the draft's `target_layer_ids` + 1) is the bf16
carrier [T, 4, C] after layer `L - 1`, flattened stream-major to [T, 4 * C];
the runner concatenates the taps in order (5 x 10240 = the draft's fc input,
51200), as KRAFTON's vLLM and the training hook do. The libstrix plugin's
`model_forward` (fused mHC sites) taps the same carriers.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    KimiK3MergedQKVGateLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsEagle3,
)
from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
from vllm.models.raon1_mini.config import Raon1MiniConfig

from .mhc import RaonMHC, mhc_aggregate, mhc_mix, rms_norm_fp32
from .moe import Raon1MiniMLP, Raon1MiniMoE
from .rda import RDA_IN_PROJ_SHARDS, Raon1MiniRDA

logger = init_logger(__name__)

NO_THINKING = "none"
NO_THINKING_ALPHA = 0.1


def steering_alpha(config: Raon1MiniConfig) -> float:
    """Reasoning-effort alpha of every token (see the module docstring)."""
    raw = os.environ.get("RAON_REASONING_EFFORT_ALPHA", "").strip()
    if raw:
        return float(raw)
    steering = getattr(config, "reasoning_effort_steering", None) or {}
    if not steering:
        return 0.0
    alpha = steering.get("alpha", {})
    effort = os.environ.get("RAON_REASONING_EFFORT", "").strip() or steering.get(
        "default"
    )
    if effort is None:
        return 0.0
    if effort == NO_THINKING:
        return float(alpha.get(NO_THINKING, 0) or NO_THINKING_ALPHA)
    if effort not in alpha:
        names = ", ".join(dict.fromkeys([NO_THINKING, *alpha]))
        raise ValueError(
            f"RAON_REASONING_EFFORT must be one of {names}; got {effort!r}"
        )
    return float(alpha[effort])


class RaonParamNorm(nn.Module):
    """Plain RMSNorm weight applied by `rms_norm_fp32` (the checkpoint's
    rounding: fp32 statistics and weight, one rounding)."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(x, self.weight, self.eps)


class Raon1MiniMLA(nn.Module):
    """NoPE MLA with a sigmoid output gate (q_lora 576, kv_lora 512, qk 128 +
    64 unrotated, v 128). q_a / kv_a / g projections are one GEMM."""

    def __init__(self, config: Raon1MiniConfig, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        assert config.mla_use_nope, "Raon MLA is NoPE"
        assert config.mla_use_output_gate
        tp = get_tensor_model_parallel_world_size()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads
        assert self.num_heads % tp == 0
        self.num_local_heads = self.num_heads // tp
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_head_dim**-0.5
        eps = config.mla_latent_norm_eps
        self.fused_qkv_a_proj = KimiK3MergedQKVGateLinear(
            hidden_size=hidden,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            total_num_heads=self.num_heads,
            v_head_dim=self.v_head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            hidden,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )
        mla_modules = MLAModules(  # type: ignore[call-arg]
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=None,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj,
            kv_a_proj_with_mqa=None,
            q_a_layernorm=self.q_a_layernorm,
            q_b_proj=self.q_b_proj,
            q_proj=None,
            indexer=None,
            is_sparse=False,
            topk_indices_buffer=None,
            g_proj=None,
        )
        self.mla_attn = KimiK3MultiHeadLatentAttentionWrapper(
            hidden,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            vllm_config.cache_config,
            None,
            prefix,
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


class Raon1MiniDecoderLayer(nn.Module):
    def __init__(
        self,
        config: Raon1MiniConfig,
        vllm_config: VllmConfig,
        prefix: str,
        alpha: float,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx = int(prefix.rsplit(".", 1)[1])
        self.is_rda = config.is_rda_layer(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.num_streams = config.raon_mhc_streams
        if self.is_rda:
            self.self_attn = Raon1MiniRDA(
                config, vllm_config, prefix=f"{prefix}.self_attn"
            )
        else:
            self.self_attn = Raon1MiniMLA(
                config, vllm_config, prefix=f"{prefix}.self_attn"
            )
        self.self_attn_raon_mhc = RaonMHC(config)
        self.mlp_raon_mhc = RaonMHC(config)
        self.input_layernorm = RaonParamNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RaonParamNorm(
            config.hidden_size, config.rms_norm_eps
        )
        steering = getattr(config, "reasoning_effort_steering", None) or {}
        steered = self.is_moe and layer_idx in steering.get("layers", ())
        if self.is_moe:
            self.moe = Raon1MiniMoE(config, prefix=f"{prefix}.moe", steered=steered)
        else:
            self.mlp = Raon1MiniMLP(
                config, config.intermediate_size, prefix=f"{prefix}.mlp"
            )
        self.effort_alpha = alpha if steered else 0.0

    def forward(self, positions: torch.Tensor, stream: torch.Tensor) -> torch.Tensor:
        """`stream` [T, n, C] bf16 -> [T, n, C]."""
        tokens, n, dim = stream.shape
        dtype = stream.dtype

        h_pre, h_post, h_res = self.self_attn_raon_mhc.route(
            stream.view(tokens, n * dim)
        )
        sf = stream.float()
        branch_in = self.input_layernorm(mhc_aggregate(sf, h_pre, dtype))
        branch_out = self.self_attn(hidden_states=branch_in, positions=positions)
        stream = mhc_mix(sf, branch_out, h_post, h_res, dtype)

        h_pre, h_post, h_res = self.mlp_raon_mhc.route(stream.view(tokens, n * dim))
        sf = stream.float()
        branch_in = self.post_attention_layernorm(mhc_aggregate(sf, h_pre, dtype))
        if self.is_moe:
            branch_out = self.moe(branch_in)
            if self.effort_alpha:
                c = self.moe.reasoning_effort_steering
                branch_out = (branch_out.float() + self.effort_alpha * c).to(dtype)
        else:
            branch_out = self.mlp(branch_in)
        return mhc_mix(sf, branch_out, h_post, h_res, dtype)


class Raon1MiniModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Raon1MiniConfig = vllm_config.model_config.hf_text_config
        self.config = config
        assert get_pp_group().world_size == 1, "Raon-1-mini: no pipeline parallelism"
        assert get_tensor_model_parallel_world_size() == 1, "Raon-1-mini: TP 1 only"
        self.num_streams = config.raon_mhc_streams
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.effort_alpha = steering_alpha(config)
        if self.effort_alpha:
            logger.info_once("Raon-1-mini reasoning-effort alpha %g", self.effort_alpha)
        self.layers = nn.ModuleList(
            Raon1MiniDecoderLayer(
                config, vllm_config, f"{prefix}.layers.{i}", self.effort_alpha
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = RaonParamNorm(config.hidden_size, config.rms_norm_eps)
        # 1-based layer boundaries whose streams the speculator reads.
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        n = self.num_streams
        stream = inputs_embeds.unsqueeze(1).expand(-1, n, -1).contiguous()
        aux: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:
                aux.append(stream.flatten(1))
            stream = layer(positions, stream)
        if len(self.layers) in self.aux_hidden_state_layers:
            aux.append(stream.flatten(1))
        hidden = self.norm(stream.float().mean(1).to(stream.dtype))
        if self.aux_hidden_state_layers:
            return hidden, aux
        return hidden


def raon_weight_target(
    name: str, config: Raon1MiniConfig
) -> tuple[str, tuple[Any, ...]] | None:
    """Model parameter and loader arguments of checkpoint tensor `name`:

    - ("shard", id): merged linear shard (RDA in_proj, MLA fused q/kv/g,
      packed conv, MLP gate_up);
    - ("expert", e, proj, is_scale): routed expert tensor;
    - ("mhc", field): Raon_mHC selector field;
    - ("plain",): one parameter as is.

    None for a tensor the model does not use (none in the release).
    """
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
    if m is None:
        return name, ("plain",)
    layer = int(m.group(1))
    rest = m.group(2)
    base = f"model.layers.{layer}."
    mm = re.fullmatch(r"(self_attn|mlp)_raon_mhc\.(.+)", rest)
    if mm:
        param, _ = _mhc_param(mm.group(2))
        return f"{base}{mm.group(1)}_raon_mhc.{param}", ("mhc", mm.group(2))
    me = re.fullmatch(
        r"moe\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)",
        rest,
    )
    if me:
        expert, proj, kind = int(me.group(1)), me.group(2), me.group(3)
        target = "w2" if proj == "down_proj" else "w13"
        suffix = "weight_scale" if kind == "weight_scale_inv" else "weight"
        return f"{base}moe.experts.{target}_{suffix}", (
            "expert",
            expert,
            proj,
            kind == "weight_scale_inv",
        )
    ms = re.fullmatch(r"(mlp|moe\.shared_experts)\.(gate_proj|up_proj)\.weight", rest)
    if ms:
        return f"{base}{ms.group(1)}.gate_up_proj.weight", (
            "shard",
            0 if ms.group(2) == "gate_proj" else 1,
        )
    ma = re.fullmatch(r"self_attn\.(\w+)\.weight", rest)
    if ma:
        proj = ma.group(1)
        if config.is_rda_layer(layer):
            if proj in RDA_IN_PROJ_SHARDS:
                return f"{base}self_attn.in_proj.weight", (
                    "shard",
                    RDA_IN_PROJ_SHARDS[proj],
                )
            conv = {"q_conv1d": 0, "k_conv1d": 1, "v_conv1d": 2}
            if proj in conv:
                return f"{base}self_attn.conv1d.weight", ("shard", conv[proj])
        else:
            fused = {"q_a_proj": 0, "kv_a_proj_with_mqa": 1, "g_proj": 2}
            if proj in fused:
                return f"{base}self_attn.fused_qkv_a_proj.weight", (
                    "shard",
                    fused[proj],
                )
    return name, ("plain",)


def _mhc_param(field: str) -> tuple[str, Any]:
    if field.startswith("phi") or field == "res.phi_z":
        return "phi", None
    if field.startswith("alpha") or field == "res.alpha_z":
        return "alpha", None
    if field.startswith("b_") or field == "res.b_z":
        return "bias", None
    if field == "res.eta":
        return "eta", None
    raise KeyError(field)


class Raon1MiniForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.config: Raon1MiniConfig = vllm_config.model_config.hf_text_config
        self.model = Raon1MiniModel(
            vllm_config=vllm_config, prefix=f"{prefix}.model" if prefix else "model"
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            quant_config=None,
            prefix=f"{prefix}.lm_head" if prefix else "lm_head",
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Carriers the speculator reads (see the module docstring); returned
        in increasing id order."""
        layers = tuple(sorted(set(layers)))
        num_layers = len(self.model.layers)
        if any(not 0 <= i <= num_layers for i in layers):
            raise ValueError(
                f"Raon-1-mini aux hidden state layers must be in [0, {num_layers}] "
                f"(layer boundaries, 0 = the embedding), got {layers}"
            )
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        # KRAFTON/Raon-1-mini-dflash2's target_layer_ids [1, 6, 11, 16, 21] + 1.
        return (2, 7, 12, 17, 22)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        config = vllm_config.model_config.hf_text_config
        spec = vllm_config.speculative_config
        return MambaStateShapeCalculator.kda_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.rda_num_heads,
            config.rda_head_dim,
            conv_kernel_size=config.rda_conv_kernel_size,
            num_spec=spec.num_speculative_tokens if spec else 0,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        modules = dict(self.named_modules())
        loaded: set[str] = set()
        for name, tensor in weights:
            target = raon_weight_target(name, self.config)
            if target is None:
                continue
            param_name, how = target
            if param_name not in params:
                raise KeyError(
                    f"Raon-1-mini: no parameter for checkpoint tensor {name}"
                )
            param = params[param_name]
            kind = how[0]
            if kind == "expert":
                experts = modules[param_name.rsplit(".", 1)[0]]
                experts.load_expert(tensor, how[1], how[2], how[3])
            elif kind == "mhc":
                modules[param_name.rsplit(".", 1)[0]].load_field(how[1], tensor)
            elif kind == "shard":
                param.weight_loader(param, tensor, how[1])
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, tensor)
            loaded.add(param_name)
        return loaded

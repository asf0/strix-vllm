# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini mixture of experts (ROCm): 128 MXFP8 routed experts, top-6
sigmoid routing with a selection bias, renormalized weights, one bf16 shared
expert and SiTU-GLU (softcaps 4 / 25) activations.

The routed experts are kept in the layout of the Inkling2 port
(`inkling2.amd.moe.Inkling2Experts`): `w13_weight` [E, 2I, H] e4m3 with
interleaved (gate, up) rows, `w2_weight` [E, H, I], and their e8m0 block
scales (`*_weight_scale`, uint8, one per 32 columns), so the libstrix plugin's
Inkling2 expert kernels take them as they are. The checkpoint stores one
gate / up / down projection per expert (`moe.experts.N.*_proj.weight` and
`.weight_scale_inv`); the loader interleaves them.

`Raon1MiniMoE.forward_routed` is the routed half; the libstrix plugin replaces
it (STRIX_DISABLE=raon1_moe keeps this one).
"""

from __future__ import annotations

import torch
from torch import nn

import vllm.envs as envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling2.amd.ops import triton_bmm

from .ops.moe import (
    RaonRouting,
    expert_layout,
    select_experts,
    situ_glu_interleaved,
    w8a16_grouped_gemm,
    weighted_combine,
)


class Raon1MiniMLP(nn.Module):
    """SiTU-GLU MLP (dense layer 0 and the shared expert), bf16."""

    def __init__(self, config, intermediate_size: int, prefix: str = "") -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SituAndMul(
            beta=config.activation_situ_beta,
            linear_beta=config.activation_situ_linear_beta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class Raon1MiniGate(nn.Module):
    """Router weight (bf16 [E, H]) and selection bias (fp32 [E])."""

    def __init__(self, config) -> None:
        super().__init__()
        num_experts, hidden = config.num_experts, config.hidden_size
        self.topk = config.num_experts_per_token
        self.renormalize = config.moe_renormalize
        self.route_scale = float(config.routed_scaling_factor)
        if config.moe_router_activation_func != "sigmoid":
            raise NotImplementedError("Raon-1-mini uses the sigmoid router")
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        for param in (self.weight, self.e_score_correction_bias):
            set_weight_attrs(param, {"weight_loader": default_weight_loader})
        # fp32 copy for the fp32 router GEMM (filled after loading).
        self.register_buffer(
            "weight_f32",
            torch.empty(num_experts, hidden, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        self.weight_f32.copy_(self.weight.float())


class Raon1MiniExperts(nn.Module):
    _SHARDS = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}

    def __init__(self, config) -> None:
        super().__init__()
        # Single rank: every expert is local (the layout keeps EP bounds).
        self.ep_rank, self.ep_size = 0, 1
        self.num_experts = config.num_experts
        self.topk = config.num_experts_per_token
        self.gate_cap = float(config.activation_situ_beta)
        self.up_cap = float(config.activation_situ_linear_beta)
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        assert hidden % 32 == 0 and inter % 32 == 0
        self.hidden_size, self.intermediate_size = hidden, inter
        self.nvfp4 = False
        e = self.num_experts
        for name, (n, k) in (("w13", (2 * inter, hidden)), ("w2", (hidden, inter))):
            weight = nn.Parameter(
                torch.empty(e, n, k, dtype=torch.float8_e4m3fn), requires_grad=False
            )
            scale = nn.Parameter(
                torch.empty(e, n, k // 32, dtype=torch.uint8), requires_grad=False
            )
            self.register_parameter(f"{name}_weight", weight)
            self.register_parameter(f"{name}_weight_scale", scale)
        self.register_buffer(
            "expert_bounds",
            torch.tensor([0, e], dtype=torch.int32),
            persistent=False,
        )
        # Kept for kernels that count rows per expert (the port's routing).
        self.register_buffer(
            "counts", torch.zeros(e, dtype=torch.int32), persistent=False
        )

    def plan(self, tokens: int) -> triton_bmm.ExpertPlan:
        return triton_bmm.expert_plan(tokens, self.topk, self.num_experts)

    def load_expert(
        self, loaded: torch.Tensor, expert: int, proj: str, is_scale: bool
    ) -> None:
        """One checkpoint tensor: `moe.experts.<expert>.<proj>.weight` (e4m3)
        or `.weight_scale_inv` (uint8 e8m0)."""
        shard = self._SHARDS[proj]
        name = "w2" if shard == 2 else "w13"
        param = getattr(self, f"{name}_weight_scale" if is_scale else f"{name}_weight")
        dst = param.data[expert]
        if shard < 2:
            # Interleaved rows: gate at 2i, up at 2i + 1.
            dst = dst[shard::2]
        if is_scale:
            loaded = loaded.view(torch.uint8) if loaded.dtype != torch.uint8 else loaded
        else:
            assert loaded.dtype == torch.float8_e4m3fn, loaded.dtype
        assert dst.shape == loaded.shape, (name, tuple(dst.shape), tuple(loaded.shape))
        dst.copy_(loaded)


class Raon1MiniMoE(nn.Module):
    def __init__(self, config, prefix: str = "", steered: bool = False) -> None:
        super().__init__()
        self.gate = Raon1MiniGate(config)
        self.experts = Raon1MiniExperts(config)
        self.shared_experts = (
            Raon1MiniMLP(
                config,
                config.moe_intermediate_size * config.num_shared_experts,
                prefix=f"{prefix}.shared_experts",
            )
            if config.num_shared_experts
            else None
        )
        # Reasoning-effort steering vector (fp32 [H], alpha 1), see model.py.
        self.reasoning_effort_steering: torch.Tensor | None
        if steered:
            self.reasoning_effort_steering = nn.Parameter(
                torch.zeros(config.hidden_size, dtype=torch.float32),
                requires_grad=False,
            )
            set_weight_attrs(
                self.reasoning_effort_steering,
                {"weight_loader": default_weight_loader},
            )
        else:
            self.reasoning_effort_steering = None

    def route(self, x: torch.Tensor, tile: int, max_ctas: int) -> RaonRouting:
        """Router + expert layout for `x` [T, H] (bf16)."""
        gate, experts = self.gate, self.experts
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
        top, weights = select_experts(
            x,
            gate.weight_f32,
            gate.e_score_correction_bias,
            gate.topk,
            gate.renormalize,
            gate.route_scale,
        )
        return expert_layout(
            top,
            weights,
            experts.num_experts,
            0,
            tile,
            max_ctas,
            is_padding,
        )

    def forward_routed(self, x: torch.Tensor) -> torch.Tensor:
        """Routed experts, W8A16 (bf16 rows x exact MXFP8 weights), weights
        applied after the down projection in fp32: the checkpoint's own math."""
        experts = self.experts
        plan = experts.plan(x.shape[0])
        routing = self.route(x, plan.tile, plan.max_ctas)
        gate_up = w8a16_grouped_gemm(
            x,
            experts.w13_weight,
            experts.w13_weight_scale,
            routing.tiles,
            plan.tile,
            plan.max_ctas,
            row_token=routing.row_token,
        )
        act = situ_glu_interleaved(gate_up, experts.gate_cap, experts.up_cap)
        del gate_up
        down = w8a16_grouped_gemm(
            act,
            experts.w2_weight,
            experts.w2_weight_scale,
            routing.tiles,
            plan.tile,
            plan.max_ctas,
        )
        return weighted_combine(down, routing.src2dst, routing.weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = self.forward_routed(x)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out

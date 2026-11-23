# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 short convolutions with their state kept in a sliding-window cache.

Each decoder layer owns one `Inkling2ConvState` (Inkling v1's conv state)
holding its four conv streams (K, V, attn-out, mlp-out) packed head-major. K/V
are TP-sharded with the KV heads; the attn-/mlp-output streams are replicated
full-width on every rank.
"""

import os
from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.amd.sconv_swa_attn import (
    InklingConvState,
    InklingSconvBackend,
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.core.single_type_kv_cache_manager import ConvStateWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from .ops.linear import linear_k_groups
from .ops.sconv import short_conv

K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM = range(4)

# The conv-state cache backs only each step's tail (ConvStateWindowManager);
# 0 restores a plain sliding window that backs every token of a chunk.
CONV_STATE_TAIL = os.environ.get("INKLING2_CONV_STATE_TAIL", "1") != "0"


def conv_state_layer_config(
    spec: AttentionSpec, kernel_size: int, vllm_config: VllmConfig
) -> KVCacheLayerConfig:
    """The tail-backed conv-state window of a `kernel_size`-wide conv."""
    return ConvStateWindowManager.layer_config(
        spec,
        sliding_window=kernel_size,
        num_speculative_tokens=max(
            vllm_config.num_speculative_tokens, vllm_config.num_scheduled_spec_tokens
        ),
        max_in_flight_steps=vllm_config.max_concurrent_batches,
        num_lookahead_tokens=vllm_config.num_lookahead_tokens,
    )


def redirect_null_block_writes(
    slot_mapping: torch.Tensor,
    seq_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_reqs: int,
    block_size: int,
) -> None:
    """Point each token's conv-state write that lands in the null block (block
    0, the unbacked part of a chunk) at the slot of its request's position
    `seq_len` instead, in place. That slot is backed (ConvStateWindowManager
    backs one slot past the target tokens) and nothing reads it before the step
    holding that position writes it; the conv kernels gate a token's taps on
    its slot being valid, so the write cannot simply be dropped."""
    if num_reqs == 0 or slot_mapping.numel() == 0:
        return
    seq_lens = seq_lens[:num_reqs].to(torch.int64)
    width = block_table.shape[1]
    col = seq_lens // block_size
    entry = (
        block_table[:num_reqs]
        .gather(1, col.clamp(max=width - 1).unsqueeze(1))
        .squeeze(1)
        .to(torch.int64)
    )
    # -1: no backed slot (never expected); keep the null-block write then.
    junk = torch.where(
        (col < width) & (entry > 0), entry * block_size + seq_lens % block_size, -1
    )
    num_tokens = slot_mapping.shape[0]
    token_junk = junk[seq_idx[:num_tokens].to(torch.int64).clamp(max=num_reqs - 1)]
    in_null_block = (
        (slot_mapping >= 0) & (slot_mapping < block_size) & (token_junk >= 0)
    )
    slot_mapping.copy_(torch.where(in_null_block, token_junk, slot_mapping))


class Inkling2SconvMetadataBuilder(InklingSconvMetadataBuilder):
    """Inkling v1's conv metadata, with the writes of a chunk's unbacked
    tokens moved off the null block (see `redirect_null_block_writes`)."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        owner = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        # A step no longer than the tail backs all its tokens (decode never
        # needs the remap).
        self.tail_tokens = (
            conv_state_layer_config(
                kv_cache_spec, owner.sliding_window, vllm_config
            ).manager_config.params.tail_tokens
            if CONV_STATE_TAIL
            else None
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if (
            self.tail_tokens is not None
            and common_attn_metadata.max_query_len > self.tail_tokens
        ):
            redirect_null_block_writes(
                metadata.slot_mapping,
                metadata.seq_idx,
                metadata.block_table,
                common_attn_metadata.seq_lens,
                common_attn_metadata.num_reqs,
                self.kv_cache_spec.block_size,
            )
        return metadata


class Inkling2SconvBackend(InklingSconvBackend):
    @staticmethod
    def get_name() -> str:
        return "INKLING2_SCONV_SWA"

    @staticmethod
    def get_builder_cls() -> type[Inkling2SconvMetadataBuilder]:
        return Inkling2SconvMetadataBuilder


class Inkling2ConvState(InklingConvState):
    """Inkling v1's conv state with the hidden streams replicated: each rank
    spreads the full hidden width over its local KV heads (the NVIDIA
    state's `replicate_hidden`). Its cache backs only each step's tail
    (`ConvStateWindowManager`): the conv reads just `kernel_size - 1` cached
    inputs before a step."""

    def __init__(self, *, hidden_size: int, **kwargs) -> None:
        # The v1 state divides the hidden width over the KV heads of all ranks.
        tp_size = get_tensor_model_parallel_world_size()
        super().__init__(hidden_size=hidden_size * tp_size, **kwargs)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2SconvBackend if CONV_STATE_TAIL else InklingSconvBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        layer_config = super().get_kv_cache_config(vllm_config)
        if not CONV_STATE_TAIL:
            return layer_config
        return conv_state_layer_config(
            layer_config.spec, self.sliding_window, vllm_config
        )


def conv_metadata(owner: InklingConvState) -> InklingSconvMetadata | None:
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or owner.kv_cache.numel() == 0:
        return None
    return cast(InklingSconvMetadata | None, attn_metadata.get(owner.prefix))


class Inkling2ShortConv(nn.Module):
    """Causal depthwise conv (+ residual, scaled) over one conv-state stream.

    Static: `weight` of shape `(dim, 1, W)`. Dynamic: per-token taps
    `static_w (W, dim) + weight_proj(dynamic_input)` per head. The K/V convs
    only hold weights; the attention prologue kernel runs both.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        owner: InklingConvState,
        stream: int,
        *,
        dynamic_input_size: int | None = None,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.owner = owner
        self.stream = stream
        self.dynamic = dynamic_input_size is not None
        self.tp_rank = get_tensor_model_parallel_rank()
        if dynamic_input_size is not None:
            self.static_w = nn.Parameter(
                torch.empty(kernel_size, dim), requires_grad=False
            )
            self.weight_proj = nn.Parameter(
                torch.empty(num_heads * kernel_size, dynamic_input_size),
                requires_grad=False,
            )
            set_weight_attrs(self.static_w, {"weight_loader": self._load_dim1})
            set_weight_attrs(self.weight_proj, {"weight_loader": self._load_dim0})
        else:
            self.weight = nn.Parameter(
                torch.empty(dim, 1, kernel_size), requires_grad=False
            )
            set_weight_attrs(self.weight, {"weight_loader": self._load_dim0})

    def _load(self, param: nn.Parameter, loaded: torch.Tensor, dim: int) -> None:
        size = param.shape[dim]
        if loaded.shape[dim] != size:
            loaded = loaded.narrow(dim, self.tp_rank * size, size)
        param.data.copy_(loaded)

    def _load_dim0(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        self._load(param, loaded, 0)

    def _load_dim1(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        self._load(param, loaded, 1)

    @property
    def conv_weight(self) -> torch.Tensor:
        """Static `(dim, W)` taps, or `(W, dim)` static part of dynamic taps."""
        return self.static_w if self.dynamic else self.weight.squeeze(1)

    def dynamic_taps(self, x: torch.Tensor) -> torch.Tensor | None:
        """Per-token tap deltas `(T, num_heads * W)` projected from `x`."""
        if not self.dynamic:
            return None
        # Same dispatch as the reference ``linear``: fp32 1024-wide K groups.
        if self.weight_proj.shape[1] >= 2560 and self.weight_proj.shape[0] not in (
            1,
            2,
            4,
        ):
            return linear_k_groups(x.contiguous(), self.weight_proj, x.dtype)
        return nn.functional.linear(x, self.weight_proj)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        owner: InklingConvState | None = None,
    ) -> torch.Tensor:
        """Static conv of `x`; with `addend`, returns `(residual + addend)
        + conv(x)` accumulated in fp32 (written to `out` if given). `owner`
        overrides the conv-state cache (a loop pass after the first)."""
        assert not self.dynamic
        if owner is None:
            owner = self.owner
        m = conv_metadata(owner)
        if m is None:
            # No conv state (profile run): skip the conv, keep the residual sum.
            if addend is not None:
                acc = addend.float() if residual is None else residual + addend.float()
                x = (acc + x.to(addend.dtype).float()).to(addend.dtype)
            return x if out is None else out.copy_(x)
        offset, width = owner.stream_ranges[self.stream]
        return short_conv(
            x,
            self.conv_weight,
            owner.kv_cache,
            positions,
            m.block_table,
            m.seq_idx,
            m.slot_mapping,
            m.query_start,
            offset,
            width,
            addend,
            residual,
            out,
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon Delta Attention (RDA): Kimi Delta Attention with a split write gate.

Per head h and token t (`modeling_raon1_mini.Raon1MiniRDA`):

- q, k, v: projections, depthwise causal conv (width 4) + SiLU, l2-normalized
  q / k (q scaled by head_dim ** -0.5);
- per-key-channel log decay `lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x))
  + dt_bias))` (lower bound -5), erase gate `beta = sigmoid(b)`;
- write gate `sigmoid(b + w)`: realized as a value scale
  `exp(logsigmoid(b + w) - logsigmoid(b))` applied to v after the conv, in
  fp32 and rounded once to bf16, so the KDA kernels (one beta for erase and
  write) run unchanged;
- per-head RMSNorm of the output, times sigmoid(g) (full-rank gate).

Built on the shared Kimi KDA layer (`kimi_gdn_linear_attn`): the same Triton
kernels (`kimi_k3/amd/ops/third_party/kda`), state layout and metadata. The
causal conv is the module-level `causal_conv1d_fn` (the libstrix plugin
rebinds it, STRIX_DISABLE=gdn_conv) and the gated norm is vLLM's
`RMSNormGated` (libstrix: STRIX_DISABLE=rms_norm_gated).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _KDA_GATE_LOGBOUND_MIN,
    _KimiGDNMergedColumnParallelLinear,
    _make_fused_conv1d_weight_loader,
    a_log_weight_loader,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.amd.ops.third_party.kda import (
    chunk_kda_with_fused_gate,
    fused_recurrent_kda,
    fused_recurrent_kda_packed_decode,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

# Shard order of the merged input projection.
RDA_IN_PROJ_SHARDS = {
    "q_proj": 0,
    "k_proj": 1,
    "v_proj": 2,
    "g_proj": 3,
    "f_a_proj": 4,
    "b_proj": 5,
    "rda_w_proj": 6,
}


def rda_value_scale(beta_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
    """fp32 `sigmoid(b + w) / sigmoid(b)` as the checkpoint computes it."""
    b = beta_raw.float()
    return torch.exp(F.logsigmoid(b + w_raw.float()) - F.logsigmoid(b))


def _scale_v(v: torch.Tensor, scale: torch.Tensor, head_dim: int) -> torch.Tensor:
    """bf16 v [T, H * D] times the per-head fp32 `scale` [T, H], rounded once."""
    t = v.shape[0]
    scaled = v.float().view(t, -1, head_dim) * scale.unsqueeze(-1)
    return scaled.to(v.dtype).reshape(t, -1)


def chunk_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    **kwargs,
):
    """Prefill chunk KDA of the RDA layer: `chunk_kda_with_fused_gate` on v
    [1, T, H, D] scaled by the write gate's `v_scale` [T, H] (fp32, rounded
    once to bf16 by `_scale_v`). The libstrix plugin runs it as one kernel
    that scales v as it reads it (STRIX_DISABLE=kda_chunk keeps this)."""
    _, t, h, d = v.shape
    v = _scale_v(v[0].reshape(t, h * d), v_scale, d).view(1, t, h, d)
    return chunk_kda_with_fused_gate(q=q, k=k, v=v, **kwargs)


def kda_decode(
    mixed_qkv: torch.Tensor,
    v_scale: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    head_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One recurrent KDA step per row of `mixed_qkv` (post-conv packed q | k |
    v [B, 3P], v not yet scaled: scaled here in place), `v_scale` [B, H] fp32,
    `raw_g` [1, B, H, D], `raw_beta` [1, B, H], the state of row i in slot
    `state_indices[i]`. Returns [1, B, H, D] (written to `out` when given).
    A module global, so the libstrix plugin can rebind it."""
    P = mixed_qkv.shape[1] // 3
    v_part = mixed_qkv[:, 2 * P :]
    v_part.copy_(_scale_v(v_part, v_scale, head_dim))
    o, _ = fused_recurrent_kda_packed_decode(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=state,
        state_indices=state_indices,
    )
    if out is not None:
        out.copy_(o)
        return out
    return o


def kda_verify(
    mixed_qkv: torch.Tensor,
    v_scale: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    head_dim: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recurrent KDA over each request's verify positions (speculative
    decode): request n's rows `cu_seqlens[n]:cu_seqlens[n + 1]` of
    `mixed_qkv` (as in `kda_decode`) start from the state in slot
    `state_indices[n, num_accepted_tokens[n] - 1]` and write position t's
    state to `state_indices[n, t]`. Returns [1, T, H, D] (`out` when given).
    A module global, so the libstrix plugin can rebind it."""
    P = mixed_qkv.shape[1] // 3
    # Scale v in place: fused_recurrent_kda takes q / k / v with one token
    # stride (the conv output's).
    v_part = mixed_qkv[:, 2 * P :]
    v_part.copy_(_scale_v(v_part, v_scale, head_dim))
    q, k, v = (
        rearrange(x, "n (h d) -> 1 n h d", d=head_dim)
        for x in mixed_qkv.split(P, dim=-1)
    )
    o, _ = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        out=out,
    )
    return o


class Raon1MiniRDA(GatedDeltaNetAttention):
    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment("triton")

    def __init__(self, config, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(config, vllm_config, prefix)
        self.head_dim = config.rda_head_dim
        self.num_heads = config.rda_num_heads
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        self.conv_size = config.rda_conv_kernel_size
        self.decay_rank = config.rda_decay_rank

        # [q | k | v | g | f_a | b | w], f_a replicated over TP; padded so
        # each TP-local row is a multiple of 16 (aligned bf16 GEMM path).
        in_proj_sizes = [self.projection_size] * 4 + [
            self.decay_rank,
            self.num_heads,
            self.num_heads,
        ]
        local_size = (
            4 * self.local_projection_size + self.decay_rank + 2 * self.local_num_heads
        )
        self.in_proj_padding = -local_size % 16
        self.in_proj = _KimiGDNMergedColumnParallelLinear(
            self.hidden_size,
            in_proj_sizes,
            replicated_shard_id=4,
            tp_size=self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.in_proj",
        )
        if self.in_proj_padding:
            # Never loaded: keep the pad rows finite (int8 copies of this
            # weight are checked against its bf16 product at load).
            self.in_proj.weight.data[-self.in_proj_padding :].zero_()
        self.f_b_proj = ColumnParallelLinear(
            self.decay_rank,
            self.projection_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_projection_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # One packed [q | k | v] conv weight, kept in the checkpoint's bf16
        # (the libstrix conv takes bf16 weights; fp32 sums either way).
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=3 * self.projection_size,
            bias=False,
            params_dtype=vllm_config.model_config.dtype,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_fused_conv1d_weight_loader(
                    [self.projection_size] * 3, self.tp_size, self.tp_rank
                )
            },
        )

        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        self.gate_lower_bound: float | None = config.rda_gate_lower_bound
        if self.gate_lower_bound is not None:
            assert _KDA_GATE_LOGBOUND_MIN <= self.gate_lower_bound < 0, (
                f"RDA gate lower bound must be in [{_KDA_GATE_LOGBOUND_MIN}, 0), "
                f"got {self.gate_lower_bound}"
            )
        self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
            state_len=self.conv_size - 1
        )
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        if vllm_config.cache_config.enable_prefix_caching:
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_dim,
                self.get_state_dtype()[1],
            )

        self.o_norm = RMSNormGated(
            self.head_dim,
            eps=config.rms_norm_eps,
            norm_before_gate=True,
            activation="sigmoid",
        )
        self.o_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        _, recurrent_state_shape = self.get_state_shape()
        _, recurrent_state_dtype = self.get_state_dtype()
        scatter_states.register_warmup(
            state_shape=recurrent_state_shape,
            state_dtype=recurrent_state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        projected = self.in_proj(hidden_states)[0]
        split_sizes = [
            3 * self.local_projection_size,
            self.local_projection_size,
            self.decay_rank,
            self.local_num_heads,
            self.local_num_heads,
        ]
        if self.in_proj_padding:
            split_sizes.append(self.in_proj_padding)
        mixed_qkv, gate, f_a, beta, w = projected.split(split_sizes, dim=-1)[:5]

        g1 = rearrange(self.f_b_proj(f_a)[0], "n (h d) -> 1 n h d", d=self.head_dim)
        v_scale = rda_value_scale(beta, w).unsqueeze(0)
        beta = beta.unsqueeze(0)

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            beta=beta,
            v_scale=v_scale,
            core_attn_out=core_attn_out,
        )
        normed = self.o_norm(
            core_attn_out.view(-1, self.head_dim),
            gate.reshape(-1, self.head_dim),
        )
        return self.o_proj(normed.view(num_tokens, -1))[0]

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        v_scale: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        attn_metadata_raw = get_forward_context().attn_metadata
        if attn_metadata_raw is None:
            return
        assert isinstance(attn_metadata_raw, dict)
        m = attn_metadata_raw.get(self.prefix)
        if m is None:
            # Profile / warmup dummy runs skip mamba-family metadata.
            return
        assert isinstance(m, GDNAttentionMetadata)
        has_initial_state = m.has_initial_state
        non_spec_query_start_loc = m.non_spec_query_start_loc
        non_spec_state_indices_tensor = m.non_spec_state_indices_tensor
        spec_sequence_masks = m.spec_sequence_masks
        spec_token_indx = m.spec_token_indx
        non_spec_token_indx = m.non_spec_token_indx
        spec_state_indices_tensor = m.spec_state_indices_tensor
        spec_query_start_loc = m.spec_query_start_loc
        num_accepted_tokens = m.num_accepted_tokens
        num_actual_tokens = m.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]
        v_scale = v_scale[:, :num_actual_tokens]
        P = self.local_projection_size
        D = self.head_dim

        conv_state, recurrent_state = self.kv_cache
        # The conv kernels want (..., dim, width - 1).
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        if spec_sequence_masks is not None:
            if m.num_prefills == 0 and m.num_decodes == 0:
                mixed_qkv_spec, g1_spec, beta_spec, vs_spec = (
                    mixed_qkv,
                    g1,
                    beta,
                    v_scale,
                )
                mixed_qkv_ns = g1_ns = beta_ns = vs_ns = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                vs_spec = v_scale.index_select(1, spec_token_indx)
                mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
                vs_ns = v_scale.index_select(1, non_spec_token_indx)
        else:
            mixed_qkv_spec = g1_spec = beta_spec = vs_spec = None
            mixed_qkv_ns, g1_ns, beta_ns, vs_ns = mixed_qkv, g1, beta, v_scale

        # ---------- spec-decode multi-query path ----------
        core_attn_out_spec = None
        if spec_sequence_masks is not None:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            spec_conv_indices = spec_state_indices_tensor[:, 0][: m.num_spec_decodes]
            spec_conv_out = torch.empty(
                mixed_qkv_spec.shape,
                dtype=mixed_qkv_spec.dtype,
                device=mixed_qkv_spec.device,
            )
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                activation="silu",
                conv_state_indices=spec_conv_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
                out=spec_conv_out,
            )
            spec_out = (
                core_attn_out[:, : mixed_qkv_spec.shape[0]]
                if m.num_prefills == 0 and m.num_decodes == 0
                else None
            )
            core_attn_out_spec = kda_verify(
                mixed_qkv_spec,
                vs_spec[0],
                g1_spec,
                beta_spec,
                self.A_log,
                self.dt_bias,
                self.gate_lower_bound,
                recurrent_state,
                spec_query_start_loc[: m.num_spec_decodes + 1],
                spec_state_indices_tensor,
                num_accepted_tokens,
                D,
                out=spec_out,
            )

        # ---------- non-spec path (prefill or plain decode) ----------
        core_attn_out_non_spec = None
        decode_out = None  # plain decode alone writes core_attn_out directly
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None and vs_ns is not None
            assert non_spec_state_indices_tensor is not None
            if m.num_prefills > 0:
                # One packed conv over [q | k | v] (Qwen GDN's call shape).
                conv_out = causal_conv1d_fn(
                    mixed_qkv_ns.transpose(0, 1),
                    conv_weights,
                    None,
                    activation="silu",
                    conv_states=conv_state,
                    has_initial_state=has_initial_state,
                    cache_indices=non_spec_state_indices_tensor,
                    query_start_loc=non_spec_query_start_loc,
                    metadata=m,
                ).transpose(0, 1)
                # v stays a view of the conv output: chunk_rda applies the
                # write gate's scale.
                q_ns, k_ns, v_ns = conv_out.split(P, dim=-1)
                q_ns, k_ns, v_ns = (
                    rearrange(x, "n (h d) -> 1 n h d", d=D) for x in (q_ns, k_ns, v_ns)
                )
                assert has_initial_state is not None
                initial_state = gather_initial_states(
                    recurrent_state, non_spec_state_indices_tensor, has_initial_state
                )
                checkpoint = m.checkpoint
                checkpoint_state, checkpoint_offsets = get_triton_kda_checkpoint_buffer(
                    checkpoint, self._triton_checkpoint_spec, initial_state.shape[0]
                )
                core_attn_out_non_spec, last_recurrent_state = (
                    chunk_rda(
                        q=q_ns,
                        k=k_ns,
                        v=v_ns,
                        v_scale=vs_ns[0],
                        raw_g=g1_ns,
                        raw_beta=beta_ns,
                        A_log=self.A_log,
                        g_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=initial_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=non_spec_query_start_loc,
                        checkpoint_state=checkpoint_state,
                        checkpoint_offsets=checkpoint_offsets,
                    )
                )
                if checkpoint is not None:
                    # The conv window holds raw (pre-conv) rows: the v scale
                    # does not enter it.
                    self._checkpoint_exporter.export(
                        checkpoint,
                        raw_qkv=mixed_qkv_ns,
                        conv_state=conv_state,
                        recurrent_checkpoint=checkpoint_state,
                        recurrent_state=recurrent_state,
                        cu_seqlens=non_spec_query_start_loc,
                    )
                scatter_states(
                    recurrent_state, last_recurrent_state, non_spec_state_indices_tensor
                )
            else:
                decode_conv_indices = non_spec_state_indices_tensor[
                    : mixed_qkv_ns.size(0)
                ]
                packed_conv_out = torch.empty(
                    mixed_qkv_ns.shape,
                    dtype=mixed_qkv_ns.dtype,
                    device=mixed_qkv_ns.device,
                )
                packed_conv_out = causal_conv1d_update(
                    mixed_qkv_ns,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=decode_conv_indices,
                    validate_data=True,
                    out=packed_conv_out,
                )
                if core_attn_out_spec is None:
                    decode_out = core_attn_out[:, : packed_conv_out.size(0)]
                core_attn_out_non_spec = kda_decode(
                    packed_conv_out,
                    vs_ns[0],
                    g1_ns,
                    beta_ns,
                    self.A_log,
                    self.dt_bias,
                    self.gate_lower_bound,
                    recurrent_state,
                    decode_conv_indices,
                    D,
                    out=decode_out,
                )

        # ---------- merge spec and non-spec outputs ----------
        if core_attn_out_spec is not None and core_attn_out_non_spec is not None:
            merged = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_spec.dtype,
                device=core_attn_out_spec.device,
            )
            merged.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            core_attn_out[0, :num_actual_tokens] = merged[0, :num_actual_tokens]
        elif core_attn_out_non_spec is not None:
            if decode_out is None:  # else kda_decode wrote core_attn_out
                core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                    0, :num_actual_tokens
                ]
        else:
            assert core_attn_out_spec is not None

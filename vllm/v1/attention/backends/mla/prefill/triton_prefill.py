# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton MLA prefill backend (varlen flash attention with LSE).

For ROCm devices without AITER or the flash-attn package (RDNA, e.g. gfx1151):
the MLA prefill attention of the new tokens (causal) and of each context chunk
(non-causal), per head with separate qk and v head dims (192 / 128 on the
DeepSeek / Kimi / Raon geometry), fp32 online softmax, returning the
log-sum-exp ([num_heads, num_tokens], natural log) for the context merge.
"""

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonPrefillMetadata,
    )


@triton.jit
def _mla_prefill_fwd_kernel(
    Q,
    K,
    V,
    Out,
    LSE,
    QStart,
    KStart,
    sm_scale,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    stride_lh,
    DK1: tl.constexpr,
    DK2: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.program_id(2)
    q_start = tl.load(QStart + seq)
    q_len = tl.load(QStart + seq + 1) - q_start
    k_start = tl.load(KStart + seq)
    k_len = tl.load(KStart + seq + 1) - k_start
    m_start = pid_m * BLOCK_M
    if m_start >= q_len:
        return
    offs_m = m_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < q_len
    q_rows = (q_start + offs_m).to(tl.int64)
    d1 = tl.arange(0, DK1)
    q_base = Q + q_rows[:, None] * stride_qt + head * stride_qh
    q1 = tl.load(q_base + d1[None, :], mask=m_mask[:, None], other=0.0)
    if DK2 > 0:
        d2 = DK1 + tl.arange(0, DK2)
        q2 = tl.load(q_base + d2[None, :], mask=m_mask[:, None], other=0.0)
    dv = tl.arange(0, DV)
    offs_n = tl.arange(0, BLOCK_N)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DV], tl.float32)
    # Bottom-right aligned causal mask: query i sees keys j <= i + offset.
    offset = k_len - q_len
    if CAUSAL:  # noqa: SIM108 (constexpr branch)
        hi = tl.minimum(k_len, m_start + BLOCK_M + offset)
    else:
        hi = k_len
    for start_n in range(0, hi, BLOCK_N):
        n_idx = start_n + offs_n
        n_mask = n_idx < k_len
        k_rows = (k_start + n_idx).to(tl.int64)
        k_base = K + k_rows[:, None] * stride_kt + head * stride_kh
        k1 = tl.load(k_base + d1[None, :], mask=n_mask[:, None], other=0.0)
        s = tl.dot(q1, tl.trans(k1))
        if DK2 > 0:
            k2 = tl.load(k_base + d2[None, :], mask=n_mask[:, None], other=0.0)
            s += tl.dot(q2, tl.trans(k2))
        s = s * sm_scale
        valid = n_mask[None, :]
        if CAUSAL:
            valid = valid & (n_idx[None, :] <= offs_m[:, None] + offset)
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + k_rows[:, None] * stride_vt + head * stride_vh + dv[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        Out + q_rows[:, None] * stride_ot + head * stride_oh + dv[None, :],
        out.to(Out.dtype.element_ty),
        mask=m_mask[:, None],
    )
    if STORE_LSE:
        lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.log(l_i))
        tl.store(LSE + head * stride_lh + q_rows, lse, mask=m_mask)


def _split_head_dim(d: int) -> tuple[int, int]:
    """`d` as a power-of-two main block plus a power-of-two tail (192 = 128
    + 64), or the next power of two (padded, masked loads) otherwise."""
    main = 1 << (d.bit_length() - 1)
    tail = d - main
    if tail == 0 or ((tail & (tail - 1)) == 0 and tail >= 16):
        return main, tail
    return triton.next_power_of_2(d), 0


def mla_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: torch.Tensor,
    k_cu_seqlens: torch.Tensor,
    max_q_len: int,
    scale: float,
    causal: bool,
    return_lse: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Attention of q [Tq, H, Dqk] over k [Tk, H, Dqk], v [Tk, H, Dv]
    (ragged by the cu seqlens): out [Tq, H, Dv] (and lse [H, Tq] fp32)."""
    tq, heads, dqk = q.shape
    dv = v.shape[-1]
    assert k.shape[-1] == dqk and k.shape[1] == heads and v.shape[1] == heads
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert dv & (dv - 1) == 0, "v head dim must be a power of two"
    if out is None:
        out = torch.empty((tq, heads, dv), dtype=q.dtype, device=q.device)
    lse = (
        torch.empty((heads, tq), dtype=torch.float32, device=q.device)
        if return_lse
        else out
    )
    dk1, dk2 = _split_head_dim(dqk)
    if dk1 > dqk:
        # Padded single block: masked loads are not used for the head dim,
        # so copy to the padded width.
        pad = dk1 - dqk
        q = torch.nn.functional.pad(q, (0, pad))
        k = torch.nn.functional.pad(k, (0, pad))
    num_seqs = q_cu_seqlens.numel() - 1
    block_m, block_n = 64, 32
    if tq == 0 or num_seqs == 0 or max_q_len == 0:
        return (out, lse) if return_lse else out
    grid = (triton.cdiv(max_q_len, block_m), heads, num_seqs)
    _mla_prefill_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        q_cu_seqlens,
        k_cu_seqlens,
        scale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        out.stride(0),
        out.stride(1),
        lse.stride(0) if return_lse else 0,
        DK1=dk1,
        DK2=dk2,
        DV=dv,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CAUSAL=causal,
        STORE_LSE=return_lse,
        num_warps=4,
        num_stages=1,
    )
    return (out, lse) if return_lse else out


class TritonMLAPrefillBackend(MLAPrefillBackend):
    """MLA prefill on a Triton varlen flash-attention kernel."""

    @staticmethod
    def get_name() -> str:
        return "TRITON"

    @classmethod
    def is_available(cls) -> bool:
        return True

    def supports_out(self) -> bool:
        return True

    def run_prefill_new_tokens(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_softmax_lse: bool,
        out: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert output_scale is None, "Triton MLA prefill has no fused FP8 output"
        meta: MLACommonPrefillMetadata = self._prefill_metadata
        return mla_prefill_attention(
            q,
            k,
            v,
            meta.query_start_loc,
            meta.query_start_loc,
            meta.max_query_len,
            self.scale,
            causal=True,
            return_lse=return_softmax_lse,
            out=out,
        )

    def run_prefill_context_chunk(
        self,
        chunk: "MLACommonPrefillMetadata.ContextChunk",
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = mla_prefill_attention(
            q,
            k,
            v,
            chunk.query_start_loc,
            chunk.cu_seq_lens,
            chunk.max_query_len,
            self.scale,
            causal=False,
            return_lse=True,
            out=out,
        )
        assert isinstance(result, tuple)
        return result

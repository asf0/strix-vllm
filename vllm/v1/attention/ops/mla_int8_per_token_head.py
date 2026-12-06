# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`int8_per_token_head` KV cache for MLA (one latent KV head).

A cache row is the layout `MLACommonBackend.customize_spec` sizes for the
per-token-head modes: the latent and the RoPE part as int8, then their fp32
scale pair:

    [kv_c (kv_lora_rank) int8 | k_pe (rope_dim) int8 | kv_c scale | k_pe scale]

576 + 8 = 584 bytes for a 512 + 64 latent. The two parts get their own scale
(absmax / 127, as the GQA per-token-head write): the RMS-normed latent and
the raw k_pe can differ in range by a lot, and one shared scale would leave
the smaller part with few levels.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVQuantMode

SCALE_BYTES = 2 * 4


def row_bytes(head_size: int) -> int:
    """Bytes of one cache row of a `head_size` (latent + RoPE) MLA head."""
    return head_size + SCALE_BYTES


def kv_views(
    kv_cache: torch.Tensor, kv_lora_rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(kv_c [B, N, 1, L] int8, k_pe [B, N, 1, R] int8, kv_c scale [B, N, 1]
    fp32, k_pe scale [B, N, 1] fp32) views of the packed cache [B, N, L + R +
    8] (the per-token-head writer's [blocks, slots, heads, dims] layout with
    one head)."""
    assert kv_cache.dtype == torch.int8 and kv_cache.dim() == 3
    head_size = kv_cache.shape[-1] - SCALE_BYTES
    assert head_size > kv_lora_rank
    rows = kv_cache.unsqueeze(2)
    scales = rows[..., head_size:].view(torch.float32)  # [B, N, 1, 2]
    return (
        rows[..., :kv_lora_rank],
        rows[..., kv_lora_rank:head_size],
        scales[..., 0],
        scales[..., 1],
    )


def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantizes kv_c [T, L] and k_pe [T, R] (or [T, 1, R]) per token, each
    with its own scale, into the packed int8 cache; slots < 0 are skipped."""
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )

    num_tokens = slot_mapping.shape[0]
    kv_c = kv_c[:num_tokens].unsqueeze(1)
    k_pe = k_pe[:num_tokens].reshape(num_tokens, 1, -1)
    c_cache, pe_cache, c_scale, pe_scale = kv_views(kv_cache, kv_c.shape[-1])
    assert pe_cache.shape[-1] == k_pe.shape[-1]
    # The GQA per-token-head write with kv_c as K and k_pe as V of one head.
    triton_reshape_and_cache_flash_per_token_head_quant(
        kv_c,
        k_pe,
        c_cache,
        pe_cache,
        c_scale,
        pe_scale,
        slot_mapping,
        KVQuantMode.INT8_PER_TOKEN_HEAD,
    )


@triton.jit
def _gather_dequant_kernel(
    src_ptr,  # int8 [blocks, block_size, ROW_BYTES]
    dst_ptr,  # [num_tokens, HEAD] model dtype
    block_table_ptr,  # int32 [num_reqs, max_blocks]
    cu_seq_lens_ptr,  # int32 [num_reqs + 1]
    token_to_seq_ptr,  # int32 [num_tokens]
    seq_starts_ptr,  # int32 [num_reqs] (HAS_STARTS)
    stride_src_blk: tl.int64,
    stride_src_slot: tl.int64,
    stride_dst: tl.int64,
    stride_bt: tl.int64,
    max_blocks,
    block_size,
    LATENT: tl.constexpr,
    HEAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_STARTS: tl.constexpr,
):
    tok = tl.program_id(0)
    req = tl.load(token_to_seq_ptr + tok)
    pos = tok - tl.load(cu_seq_lens_ptr + req)
    if HAS_STARTS:
        pos += tl.load(seq_starts_ptr + req)
    logical = pos // block_size
    if logical >= max_blocks:
        return
    blk = tl.load(block_table_ptr + req * stride_bt + logical).to(tl.int64)
    row = src_ptr + blk * stride_src_blk + (pos % block_size) * stride_src_slot
    scales = (row + HEAD).to(tl.pointer_type(tl.float32))
    s_c = tl.load(scales)
    s_pe = tl.load(scales + 1)
    d = tl.arange(0, BLOCK_D)
    mask = d < HEAD
    x = tl.load(row + d, mask=mask, other=0).to(tl.float32)
    x = x * tl.where(d < LATENT, s_c, s_pe)
    tl.store(dst_ptr + tok * stride_dst + d, x.to(dst_ptr.dtype.element_ty), mask=mask)


def gather_and_dequant_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_lora_rank: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """`ops.gather_and_maybe_dequant_cache` for the packed int8 cache: rows
    seq_starts[r] + (0 .. cu_seq_lens[r + 1] - cu_seq_lens[r]) of request r
    dequantized into dst[cu_seq_lens[r]:] (dst [>= num_tokens, L + R])."""
    if num_tokens == 0:
        return
    head = src_cache.shape[-1] - SCALE_BYTES
    assert src_cache.dtype == torch.int8 and src_cache.dim() == 3
    assert dst.shape[-1] == head and dst.stride(-1) == 1
    assert src_cache.stride(-1) == 1 and src_cache.stride(1) % 4 == 0
    _gather_dequant_kernel[(num_tokens,)](
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        seq_starts if seq_starts is not None else cu_seq_lens,
        src_cache.stride(0),
        src_cache.stride(1),
        dst.stride(0),
        block_table.stride(0),
        block_table.shape[1],
        src_cache.shape[1],
        LATENT=kv_lora_rank,
        HEAD=head,
        BLOCK_D=triton.next_power_of_2(head),
        HAS_STARTS=seq_starts is not None,
        num_warps=4,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini MoE ops: router, the expert row layout, a W8A16 MXFP8 grouped
GEMM and the reference SiTU / combine.

The layout is the Inkling2 port's (`inkling2.amd.ops.moe.route` outputs:
`src2dst`, `gammas`, `rows`, `tiles`), built with torch ops instead of the
port's routing kernels: those use `tl.arange(0, TOPK)` and need a power-of-two
top-k, and Raon routes to 6 experts. Everything here is CUDA-graph safe (no
host sync, fixed shapes per token count), so the libstrix plugin can reuse the
layout with its own expert kernels.

The grouped GEMM reads bf16 activation rows and decodes the e4m3 weights and
their e8m0 block scales from their bits (exact in bf16), so the experts match
the checkpoint's own `routed_linear` (W8A16) off sm_100.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from vllm.triton_utils import tl, triton


class RaonRouting(NamedTuple):
    """Expert layout of a batch (`inkling2.amd.ops.moe.route` conventions).

    `src2dst` [T * K] int32: layout row of each (token, slot), -1 if none;
    `gammas` [rows] fp32: routing weight per layout row (0 on padding rows);
    `rows` [T * K] int32: routed layout rows in expert order (the first
    `tiles[-1]` are valid); `tiles` [2 * max_ctas + 3] int32: expert and row
    end per tile, then the tile count, the padded row count and the routed
    row count; `row_token` [rows] int32: token of each layout row;
    `weights` [T, K] fp32: routing weight per (token, slot).
    """

    src2dst: torch.Tensor
    gammas: torch.Tensor
    rows: torch.Tensor
    tiles: torch.Tensor
    row_token: torch.Tensor
    weights: torch.Tensor


def select_experts(
    x: torch.Tensor,
    gate_weight_f32: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raon1MiniRouter: fp32 logits, sigmoid, top-k of sigmoid + bias (bias
    selects only), renormalized sigmoid weights. Returns int64 ids and fp32
    weights, both [T, topk]."""
    scores = torch.mm(x.float(), gate_weight_f32.t()).sigmoid_()
    top = torch.topk(scores + bias, topk, dim=-1, sorted=True).indices
    weights = scores.gather(1, top)
    if renormalize:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    if scale != 1.0:
        weights = weights * scale
    return top, weights


def expert_layout(
    top: torch.Tensor,
    weights: torch.Tensor,
    num_local: int,
    local_start: int,
    tile: int,
    max_ctas: int,
    is_padding: torch.Tensor | None = None,
) -> RaonRouting:
    """Tile-padded expert layout of the (token, slot) pairs `top` [T, K]."""
    tokens, k = top.shape
    n = tokens * k
    device = top.device
    ids = top.reshape(-1).to(torch.int32) - local_start
    valid = (ids >= 0) & (ids < num_local)
    if is_padding is not None:
        valid &= ~is_padding[:tokens, None].expand(tokens, k).reshape(-1)
    # Non-local / padding pairs go to a sentinel bucket sorted last.
    ids = torch.where(valid, ids, num_local)
    counts_all = torch.zeros(num_local + 1, dtype=torch.int32, device=device)
    counts_all.scatter_add_(0, ids.long(), torch.ones_like(ids))
    counts = counts_all[:num_local]
    order = torch.argsort(ids, stable=True)
    sorted_ids = ids[order].long()
    first = torch.cumsum(counts_all, 0, dtype=torch.int32) - counts_all
    rank = torch.arange(n, dtype=torch.int32, device=device) - first[sorted_ids]
    tiles_per = (counts + (tile - 1)) // tile
    tile_ends = torch.cumsum(tiles_per, 0, dtype=torch.int32)
    starts = (tile_ends - tiles_per) * tile
    starts_ext = torch.cat([starts, starts.new_zeros(1)])
    dst_sorted = torch.where(
        sorted_ids < num_local, starts_ext[sorted_ids] + rank, -1
    ).to(torch.int32)
    src2dst = torch.empty(n, dtype=torch.int32, device=device)
    src2dst.scatter_(0, order, dst_sorted)

    num_rows = tile * max_ctas
    # Invalid pairs write to a dummy row past the end.
    gidx = torch.where(dst_sorted >= 0, dst_sorted, num_rows).long()
    gammas = torch.zeros(num_rows + 1, dtype=torch.float32, device=device)
    gammas.scatter_(0, gidx, weights.reshape(-1).float()[order])
    row_token = torch.zeros(num_rows + 1, dtype=torch.int32, device=device)
    row_token.scatter_(0, gidx, (order // k).to(torch.int32))

    t = torch.arange(max_ctas, dtype=torch.int32, device=device)
    expert_of_tile = torch.searchsorted(tile_ends, t, right=True)
    expert_of_tile = expert_of_tile.clamp_(max=num_local - 1).to(torch.int32)
    row_end = torch.minimum(
        (t + 1) * tile, starts[expert_of_tile] + counts[expert_of_tile]
    )
    num_tiles = tile_ends[-1:]
    tiles = torch.cat(
        [
            expert_of_tile,
            row_end.to(torch.int32),
            num_tiles,
            num_tiles * tile,
            counts.sum().view(1).to(torch.int32),
        ]
    ).to(torch.int32)
    return RaonRouting(
        src2dst, gammas[:num_rows], dst_sorted, tiles, row_token[:num_rows], weights
    )


@triton.jit
def _e4m3_f32(code):
    """fp32 value of e4m3fn bytes `code` (int32) from their bits (no FP8
    conversion instructions on RDNA)."""
    exp = (code >> 3) & 15
    man = code & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exp > 0, normal, man.to(tl.float32) * 0.001953125)
    return tl.where((code & 128) != 0, -value, value)


@triton.jit
def _w8a16_bmm_kernel(
    A,
    RowToken,
    W,
    WScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GATHER: tl.constexpr,
):
    # bf16 rows (layout rows, or with GATHER the token rows of A picked by
    # RowToken) against MXFP8 weights, K in steps of one 32-column scale block.
    SUB: tl.constexpr = TILE // BM if TILE >= BM else 1
    pid_m = tl.program_id(1)
    tile = pid_m // SUB
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    row_end = tl.load(Tiles + max_ctas + tile)
    row0 = tile * TILE + (pid_m % SUB) * BM
    if row0 >= row_end:
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    row_mask = rows < row_end
    if GATHER:
        a_rows = tl.load(RowToken + rows, row_mask, other=0).to(tl.int64)
    else:
        a_rows = rows.to(tl.int64)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.arange(0, 32)
    weight_rows = (expert * N + cols).to(tl.int64)
    a_ptrs = A + a_rows[:, None] * K + ks[None, :]
    w_ptrs = (W + weight_rows[:, None] * K + ks[None, :]).to(tl.pointer_type(tl.uint8))
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, 32):
        a = tl.load(a_ptrs + k, row_mask[:, None], other=0.0)
        scale = tl.exp2(
            tl.load(WScale + weight_rows * (K // 32) + k // 32).to(tl.float32) - 127.0
        )
        w = _e4m3_f32(tl.load(w_ptrs + k).to(tl.int32)) * scale[:, None]
        acc = tl.dot(a, tl.trans(w.to(tl.bfloat16)), acc)
    out_ptrs = Out + rows[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), row_mask[:, None])


def w8a16_grouped_gemm(
    act: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tiles: torch.Tensor,
    tile: int,
    max_ctas: int,
    row_token: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 [tile * max_ctas, N] = layout rows of `act` (or, with `row_token`,
    token rows of `act` [T, K]) x MXFP8 expert weights [E, N, K] (e8m0 scales
    [E, N, K / 32], uint8). Rows past each tile's routed rows are left
    uninitialized."""
    _, n, k = weight.shape
    assert act.dtype == torch.bfloat16 and act.is_contiguous()
    assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous()
    assert weight_scale.shape == (weight.shape[0], n, k // 32)
    assert k % 32 == 0 and n % 64 == 0
    out = torch.empty((tile * max_ctas, n), dtype=torch.bfloat16, device=act.device)
    bm = min(max(tile, 16), 64)
    sub = tile // bm if tile >= bm else 1
    _w8a16_bmm_kernel[(n // 64, max_ctas * sub)](
        act,
        row_token if row_token is not None else tiles,
        weight,
        weight_scale.view(torch.uint8),
        out,
        tiles,
        max_ctas,
        N=n,
        K=k,
        TILE=tile,
        BM=bm,
        BN=64,
        GATHER=row_token is not None,
        num_warps=4,
        num_stages=2,
    )
    return out


def situ_glu_interleaved(
    gate_up: torch.Tensor, gate_beta: float, value_beta: float
) -> torch.Tensor:
    """SiTU-GLU of interleaved (gate, up) columns [M, 2I] in fp32, rounded once
    to bf16 (`modeling_raon1_mini.situ_glu`)."""
    pairs = gate_up.view(gate_up.shape[0], -1, 2).float()
    g, u = pairs[..., 0], pairs[..., 1]
    act = (gate_beta * torch.tanh(g / gate_beta) * torch.sigmoid(g)) * (
        value_beta * torch.tanh(u / value_beta)
    )
    return act.to(gate_up.dtype)


def weighted_combine(
    down: torch.Tensor, src2dst: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Each token's routed rows of `down` times their routing weights, summed
    over the slots in fp32 in slot order and rounded once (the checkpoint's
    `_native_routed` combine). Rows -1 count 0."""
    tokens, k = weights.shape
    num_rows, hidden = down.shape
    padded = torch.cat([down, down.new_zeros(1, hidden)])
    idx = torch.where(src2dst >= 0, src2dst, num_rows).long()
    rows = padded.index_select(0, idx).view(tokens, k, hidden).float()
    return (rows * weights.unsqueeze(-1)).sum(1).to(down.dtype)

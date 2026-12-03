# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini ops against the checkpoint's own math.

CPU: the expert layout, router, SiTU, combine, mHC route / aggregate / mix
and the RDA value scale. GPU (skipped without one): the W8A16 MXFP8 grouped
GEMM and the Triton MLA prefill attention.
"""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.models.raon1_mini.amd.mhc import RaonMHC, mhc_aggregate, mhc_mix
from vllm.models.raon1_mini.amd.ops.moe import (
    expert_layout,
    select_experts,
    situ_glu_interleaved,
    weighted_combine,
)
from vllm.models.raon1_mini.amd.rda import rda_value_scale

GPU = torch.cuda.is_available()


def _plan(tokens: int, topk: int, experts: int, tile: int):
    rows = tokens * topk
    max_ctas = min(experts, rows) + (rows - min(experts, rows)) // tile
    return tile, max_ctas


@pytest.mark.parametrize(
    "tokens,topk,experts,tile",
    [(1, 6, 128, 16), (37, 6, 128, 16), (300, 6, 16, 64), (5, 6, 8, 16)],
)
def test_expert_layout(tokens, topk, experts, tile):
    torch.manual_seed(0)
    top = torch.stack([torch.randperm(experts)[:topk] for _ in range(tokens)])
    weights = torch.rand(tokens, topk)
    tile, max_ctas = _plan(tokens, topk, experts, tile)
    padding = torch.zeros(tokens, dtype=torch.bool)
    if tokens > 2:
        padding[-1] = True
    r = expert_layout(top, weights, experts, 0, tile, max_ctas, padding)
    tiles = r.tiles
    num_tiles = int(tiles[2 * max_ctas])
    assert int(tiles[2 * max_ctas + 1]) == num_tiles * tile
    assert num_tiles <= max_ctas
    routed = int(tiles[2 * max_ctas + 2])
    want_routed = (tokens - int(padding.sum())) * topk
    assert routed == want_routed
    src2dst = r.src2dst.view(tokens, topk)
    assert (src2dst[padding] == -1).all()
    seen = set()
    for t in range(tokens):
        for s in range(topk):
            dst = int(src2dst[t, s])
            if padding[t]:
                continue
            assert dst >= 0 and dst not in seen
            seen.add(dst)
            tile_idx = dst // tile
            assert tile_idx < num_tiles
            assert int(tiles[tile_idx]) == int(top[t, s])  # the tile's expert
            assert dst < int(tiles[max_ctas + tile_idx])  # below the tile's row end
            assert int(r.row_token[dst]) == t
            assert float(r.gammas[dst]) == float(weights[t, s])
    # `rows` lists exactly the routed rows, first, in expert order.
    rows = r.rows[:routed].tolist()
    assert sorted(rows) == sorted(seen)
    experts_of_rows = [int(tiles[d // tile]) for d in rows]
    assert experts_of_rows == sorted(experts_of_rows)
    # Each expert's tiles are contiguous and only as many as needed.
    counts = torch.zeros(experts, dtype=torch.int64)
    for t in range(tokens):
        if not padding[t]:
            counts[top[t]] += 1
    assert num_tiles == int(((counts + tile - 1) // tile).sum())


def test_select_experts_matches_reference():
    torch.manual_seed(1)
    x = torch.randn(9, 64, dtype=torch.bfloat16)
    w = torch.randn(16, 64, dtype=torch.bfloat16)
    bias = torch.randn(16) * 0.1
    top, weights = select_experts(x, w.float(), bias, 6, True, 1.0)
    # modeling_raon1_mini.Raon1MiniRouter
    scores = torch.sigmoid(F.linear(x.float(), w.float()))
    _, ref_top = torch.topk(scores + bias, 6, dim=-1, sorted=True)
    chosen = torch.gather(scores, 1, ref_top)
    chosen = chosen / (chosen.sum(-1, keepdim=True) + 1e-20)
    assert torch.equal(top, ref_top)
    torch.testing.assert_close(weights, chosen, rtol=0, atol=0)


def test_situ_and_combine():
    torch.manual_seed(2)
    g = torch.randn(7, 32, dtype=torch.bfloat16) * 6
    u = torch.randn(7, 32, dtype=torch.bfloat16) * 40
    inter = torch.stack([g, u], -1).flatten(1)
    got = situ_glu_interleaved(inter, 4.0, 25.0)
    gf, uf = g.float(), u.float()
    ref = (
        (4 * torch.tanh(gf / 4) * torch.sigmoid(gf)) * (25 * torch.tanh(uf / 25))
    ).to(torch.bfloat16)
    assert torch.equal(got, ref)

    down = torch.randn(10, 8, dtype=torch.bfloat16)
    src2dst = torch.tensor([3, -1, 0, 9, 2, 5], dtype=torch.int32)
    weights = torch.rand(3, 2)
    got = weighted_combine(down, src2dst, weights)
    rows = torch.cat([down, torch.zeros(1, 8, dtype=down.dtype)])
    idx = torch.where(src2dst >= 0, src2dst, 10).long().view(3, 2)
    ref = (rows[idx].float() * weights[..., None]).sum(1).to(torch.bfloat16)
    assert torch.equal(got, ref)


def _hf_route(
    stream,
    phi_pre,
    phi_post,
    phi_z,
    a_pre,
    a_post,
    a_z,
    b_pre,
    b_post,
    b_z,
    eta,
    eps,
    post,
):
    """modeling_raon1_mini.RaonMHC.route, verbatim math."""
    n = 4
    rows = stream.shape[0]
    flat = stream.reshape(rows, -1)
    weight = torch.cat([phi_pre, phi_post, phi_z], 0)
    inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + eps)
    z = F.linear(flat, weight.to(flat.dtype)).float() * inv
    t_pre = a_pre.float() * z[:, :n] + b_pre.float()
    t_post = a_post.float() * z[:, n : 2 * n] + b_post.float()
    t_z = a_z.float() * z[:, 2 * n :] + b_z.float()
    h_pre = torch.sigmoid(t_pre)
    h_post = post * torch.sigmoid(t_post)
    q = torch.zeros(n, n - 1)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    eye = torch.eye(n)
    chart_b = 0.5 * (eye + torch.full_like(eye, 1.0 / n))
    e = torch.einsum("im,bmk,jk->bij", q, t_z.reshape(rows, n - 1, n - 1), q)
    rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
    phi = chart_b + e / (1.0 + rho)[:, None, None]
    gamma = torch.sigmoid(eta.float())
    return h_pre, h_post, (1.0 - gamma) * eye + gamma * phi


def test_mhc_route_matches_checkpoint_math():
    torch.manual_seed(3)
    c = 64
    config = SimpleNamespace(
        raon_mhc_streams=4,
        hidden_size=c,
        raon_mhc_selector_eps=1e-5,
        raon_mhc_post_factor=2.0,
    )
    site = RaonMHC(config)
    fields = {
        "phi_pre": torch.randn(4, 4 * c, dtype=torch.bfloat16) * 0.05,
        "phi_post": torch.randn(4, 4 * c, dtype=torch.bfloat16) * 0.05,
        "res.phi_z": torch.randn(9, 4 * c, dtype=torch.bfloat16) * 0.05,
        "alpha_pre": torch.tensor(0.7, dtype=torch.bfloat16),
        "alpha_post": torch.tensor(1.3, dtype=torch.bfloat16),
        "res.alpha_z": torch.tensor(0.9, dtype=torch.bfloat16),
        "b_pre": torch.randn(4, dtype=torch.bfloat16),
        "b_post": torch.randn(4, dtype=torch.bfloat16),
        "res.b_z": torch.randn(9, dtype=torch.bfloat16),
        "res.eta": torch.tensor(0.4),
    }
    for k, v in fields.items():
        site.load_field(k, v)
    site.process_weights_after_loading()
    stream = torch.randn(11, 4, c, dtype=torch.bfloat16)
    got = site.route(stream.view(11, -1))
    ref = _hf_route(
        stream,
        fields["phi_pre"],
        fields["phi_post"],
        fields["res.phi_z"],
        fields["alpha_pre"],
        fields["alpha_post"],
        fields["res.alpha_z"],
        fields["b_pre"],
        fields["b_post"],
        fields["res.b_z"],
        fields["res.eta"],
        1e-5,
        2.0,
    )
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)

    h_pre, h_post, h_res = got
    sf = stream.float()
    agg = mhc_aggregate(sf, h_pre, torch.bfloat16)
    assert torch.equal(agg, torch.einsum("bn,bnc->bc", h_pre, sf).to(torch.bfloat16))
    out = torch.randn(11, c, dtype=torch.bfloat16)
    mixed = mhc_mix(sf, out, h_post, h_res, torch.bfloat16)
    ref_mixed = (
        torch.einsum("bij,bjc->bic", h_res, sf)
        + h_post.unsqueeze(-1) * out.float().unsqueeze(1)
    ).to(torch.bfloat16)
    assert torch.equal(mixed, ref_mixed)


def test_rda_value_scale():
    b = torch.randn(5, 40, dtype=torch.bfloat16) * 4
    w = torch.randn(5, 40, dtype=torch.bfloat16) * 4
    got = rda_value_scale(b, w)
    ref = torch.exp(F.logsigmoid(b.float() + w.float()) - F.logsigmoid(b.float()))
    assert torch.equal(got, ref)
    torch.testing.assert_close(
        got, torch.sigmoid(b.float() + w.float()) / torch.sigmoid(b.float())
    )


def test_steering_alpha(monkeypatch):
    from vllm.models.raon1_mini.amd.model import steering_alpha

    config = SimpleNamespace(
        reasoning_effort_steering={
            "alpha": {
                "none": 0,
                "low": 0.3,
                "medium": 0.1,
                "high": 0.05,
                "xhigh": 0.02,
                "max": 0,
            },
            "default": "high",
            "layers": [12, 14, 16, 18, 20],
        }
    )
    monkeypatch.delenv("RAON_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("RAON_REASONING_EFFORT_ALPHA", raising=False)
    assert steering_alpha(config) == 0.05
    monkeypatch.setenv("RAON_REASONING_EFFORT", "none")
    assert steering_alpha(config) == 0.1
    monkeypatch.setenv("RAON_REASONING_EFFORT", "max")
    assert steering_alpha(config) == 0.0
    monkeypatch.setenv("RAON_REASONING_EFFORT", "bogus")
    with pytest.raises(ValueError):
        steering_alpha(config)
    monkeypatch.setenv("RAON_REASONING_EFFORT_ALPHA", "0.25")
    assert steering_alpha(config) == 0.25


def _dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    e, n, k = w.shape
    f = torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)
    return (w.float() * f).view(e, n, k)


@pytest.mark.skipif(not GPU, reason="needs a GPU")
@pytest.mark.parametrize("tokens", [1, 3, 70, 900])
@pytest.mark.parametrize("n,k", [(2176, 2560), (2560, 1088)])
def test_w8a16_grouped_gemm(tokens, n, k):
    from vllm.models.inkling2.amd.ops import triton_bmm
    from vllm.models.raon1_mini.amd.ops.moe import w8a16_grouped_gemm

    torch.manual_seed(4)
    experts, topk = 16, 6
    dev = "cuda"
    w = (torch.randn(experts, n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(113, 121, (experts, n, k // 32), dtype=torch.uint8, device=dev)
    x = torch.randn(tokens, k, device=dev, dtype=torch.bfloat16)
    top = torch.stack(
        [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
    )
    plan = triton_bmm.expert_plan(tokens, topk, experts)
    r = expert_layout(
        top, torch.rand(tokens, topk, device=dev), experts, 0, plan.tile, plan.max_ctas
    )
    out = w8a16_grouped_gemm(
        x, w, s, r.tiles, plan.tile, plan.max_ctas, row_token=r.row_token
    )
    ref_w = _dequant(w, s)
    src2dst = r.src2dst.view(tokens, topk)
    for t in range(0, tokens, max(1, tokens // 7)):
        for slot in range(topk):
            got = out[src2dst[t, slot]].float()
            ref = x[t].float() @ ref_w[top[t, slot]].t()
            torch.testing.assert_close(
                got, ref.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2
            )


@pytest.mark.skipif(not GPU, reason="needs a GPU")
@pytest.mark.parametrize("causal", [True, False])
def test_triton_mla_prefill(causal):
    from vllm.v1.attention.backends.mla.prefill.triton_prefill import (
        mla_prefill_attention,
    )

    torch.manual_seed(5)
    dev = "cuda"
    heads, dqk, dv = 8, 192, 128
    q_lens, k_lens = [5, 70, 1], ([5, 70, 1] if causal else [9, 0, 130])
    q_cu = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=dev
    )
    k_cu = torch.tensor(
        [0, *torch.tensor(k_lens).cumsum(0).tolist()], dtype=torch.int32, device=dev
    )
    q = torch.randn(sum(q_lens), heads, dqk, device=dev, dtype=torch.bfloat16)
    k = torch.randn(sum(k_lens), heads, dqk, device=dev, dtype=torch.bfloat16)
    v = torch.randn(sum(k_lens), heads, dv, device=dev, dtype=torch.bfloat16)
    scale = dqk**-0.5
    out, lse = mla_prefill_attention(
        q, k, v, q_cu, k_cu, max(q_lens), scale, causal, True
    )
    for i in range(len(q_lens)):
        qs, qe = q_cu[i].item(), q_cu[i + 1].item()
        ks, ke = k_cu[i].item(), k_cu[i + 1].item()
        if ke == ks:
            assert torch.all(out[qs:qe] == 0) and torch.all(torch.isinf(lse[:, qs:qe]))
            continue
        s = torch.einsum("qhd,khd->hqk", q[qs:qe].float(), k[ks:ke].float()) * scale
        if causal:
            off = (ke - ks) - (qe - qs)
            mask = torch.ones(qe - qs, ke - ks, dtype=torch.bool, device=dev).tril(off)
            s = s.masked_fill(~mask, float("-inf"))
        ref = torch.einsum("hqk,khd->qhd", s.softmax(-1), v[ks:ke].float())
        torch.testing.assert_close(out[qs:qe].float(), ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            lse[:, qs:qe], torch.logsumexp(s, -1), rtol=1e-3, atol=1e-3
        )

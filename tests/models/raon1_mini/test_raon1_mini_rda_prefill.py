# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini RDA prefill call (`rda.chunk_rda`), CPU only: v reaches the
chunk KDA scaled by the write gate exactly as `_scale_v` scales it (fp32
product rounded once to bf16), every other argument passed through.

    HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
        pytest tests/models/raon1_mini/test_raon1_mini_rda_prefill.py -q
"""

import torch


def test_chunk_rda_scales_v(monkeypatch):
    from vllm.models.raon1_mini.amd import rda as rda_mod

    t, heads, d = 70, 3, 16
    g = torch.Generator().manual_seed(0)
    # v as the prefill path hands it over: a column slice of the conv output.
    conv = torch.randn(t, 3 * heads * d, generator=g).to(torch.bfloat16)
    p = heads * d
    q, k, v = (conv[:, i * p : (i + 1) * p].view(1, t, heads, d) for i in range(3))
    beta_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    w_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    v_scale = rda_mod.rda_value_scale(beta_raw, w_raw)
    seen = {}

    def chunk(q, k, v, **kwargs):
        seen.update(q=q, k=k, v=v, **kwargs)
        return "out", "state"

    monkeypatch.setattr(rda_mod, "chunk_kda_with_fused_gate", chunk)
    res = rda_mod.chunk_rda(q=q, k=k, v=v, v_scale=v_scale, raw_g="g", lower_bound=-5.0)
    assert res == ("out", "state")
    want = rda_mod._scale_v(conv[:, 2 * p :], v_scale, d).view(1, t, heads, d)
    assert torch.equal(seen["v"], want)
    assert seen["q"] is q and seen["k"] is k
    assert seen["raw_g"] == "g" and seen["lower_bound"] == -5.0

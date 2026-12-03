# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon-1-mini RDA plain decode (`Raon1MiniRDA._forward` without spec rows),
CPU only, kernels stubbed: the step goes through the module-global
`kda_decode` seam (the libstrix plugin rebinds it), v reaches the recurrence
scaled once, and the output lands in the layer's buffer whether the seam
writes it in place (`out`) or returns a new tensor."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn


def _stub_rda(heads: int, head_dim: int, width: int):
    from vllm.models.raon1_mini.amd.rda import Raon1MiniRDA

    rda = Raon1MiniRDA.__new__(Raon1MiniRDA)
    nn.Module.__init__(rda)
    rda.prefix = "model.layers.0.self_attn"
    rda.head_dim = head_dim
    rda.local_num_heads = heads
    rda.local_projection_size = heads * head_dim
    rda.conv1d = SimpleNamespace(
        weight=torch.zeros(3 * heads * head_dim, 1, width), bias=None
    )
    rda.A_log = torch.zeros(heads)
    rda.dt_bias = torch.zeros(heads * head_dim)
    rda.gate_lower_bound = -5.0
    return rda


@pytest.mark.parametrize("in_place", [False, True])
def test_rda_decode_through_seam(monkeypatch, in_place):
    from vllm.models.raon1_mini.amd import rda as rda_mod
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    heads, d, width, t = 2, 16, 4, 3
    p = heads * d
    rda = _stub_rda(heads, d, width)
    rda.kv_cache = (torch.zeros(8, width - 1, 3 * p), torch.zeros(8, heads, d, d))
    seen = {}

    def conv_update(x, conv_state, weight, bias, activation, out, **kw):
        out.copy_(x)
        return out

    def packed_decode(mixed_qkv, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                      initial_state, state_indices):
        seen["v"] = mixed_qkv[:, 2 * p :].clone()
        return mixed_qkv[:, 2 * p :].reshape(1, t, heads, d).clone(), initial_state

    monkeypatch.setattr(rda_mod, "causal_conv1d_update", conv_update)
    monkeypatch.setattr(rda_mod, "fused_recurrent_kda_packed_decode", packed_decode)
    if in_place:
        # A seam that writes `out` itself (as the plugin's does) and returns it.
        fork_decode = rda_mod.kda_decode

        def seam(*args, out=None):
            assert out is not None, "plain decode alone must pass the layer buffer"
            o = fork_decode(*args, out=None)
            out.copy_(o)
            seen["out_ptr"] = out.data_ptr()
            return out

        monkeypatch.setattr(rda_mod, "kda_decode", seam)
    m = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=t,
        num_decode_tokens=t,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=t,
        non_spec_state_indices_tensor=torch.arange(1, t + 1, dtype=torch.int32),
    )
    monkeypatch.setattr(
        rda_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={rda.prefix: m}),
    )
    g = torch.Generator().manual_seed(7)
    mixed_qkv = torch.randn(t, 3 * p, generator=g).to(torch.bfloat16)
    beta_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    w_raw = torch.randn(t, heads, generator=g).to(torch.bfloat16)
    v_scale = rda_mod.rda_value_scale(beta_raw, w_raw).unsqueeze(0)
    g1 = torch.randn(1, t, heads, d, generator=g).to(torch.bfloat16)
    out = torch.zeros(1, t, heads, d, dtype=torch.bfloat16)
    rda._forward(
        mixed_qkv=mixed_qkv,
        g1=g1,
        beta=beta_raw.unsqueeze(0),
        v_scale=v_scale,
        core_attn_out=out,
    )
    want = rda_mod._scale_v(mixed_qkv[:, 2 * p :], v_scale[0], d)
    assert torch.equal(seen["v"], want)
    assert torch.equal(out[0].reshape(t, -1), want)
    if in_place:
        assert seen["out_ptr"] == out.data_ptr()

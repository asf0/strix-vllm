# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash 2 drafts on an Inkling 2 target (incoai/Inkling-2-Mini-DFlash2):
capture ids, the selector softcap order and the normalized input embedding."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.distributed import parallel_state
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Model,
    _rms_norm_round_once,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    CandidateSelector,
    _score_edges_reference,
    dflash2_softcaps,
)
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.v1.worker.gpu.spec_decode.dflash.config import (
    resolve_target_capture_layers,
)
from vllm.v1.worker.gpu.spec_decode.dflash.utils import share_target_embed_norm
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

# Inkling-2-Mini: 24 layers, core [6, 18) run 3 times -> 48 layer visits.
MINI_LOOP = {
    "core_start": 6,
    "core_end": 18,
    "num_passes": 3,
    "gate_rank": 64,
    "is_varloop": False,
}
MINI_DRAFT_IDS = [5, 23, 41, 48]


def _mini_text_config(**kwargs) -> Inkling2ModelConfig:
    return Inkling2ModelConfig(
        hidden_size=2304,
        num_hidden_layers=24,
        vocab_size=201024,
        unpadded_vocab_size=200058,
        loop_config=dict(MINI_LOOP),
        **kwargs,
    )


def _spec(target_text_config, dflash_config: dict) -> SimpleNamespace:
    return SimpleNamespace(
        target_model_config=SimpleNamespace(hf_text_config=target_text_config),
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config=dflash_config)
        ),
    )


def test_mini_capture_ids_are_layer_visits():
    config = _mini_text_config()
    assert config.num_layer_visits == 48
    assert config.resolve_dflash_capture_layers(MINI_DRAFT_IDS) == MINI_DRAFT_IDS
    # The ids read the last core layer of a block in each pass after the prelude:
    # visit 5 = layer 5, 23 = layer 11 in pass 1, 41 = layer 17 in pass 2.
    visits = {v: (i, 0) for i in range(6) for v in config.layer_visit_ids(i)}
    for layer in range(6, 18):
        for p, v in enumerate(config.layer_visit_ids(layer)):
            visits[v] = (layer, p)
    assert [visits[v] for v in MINI_DRAFT_IDS[:-1]] == [(5, 0), (11, 1), (17, 2)]


@pytest.mark.parametrize(
    "ids",
    [
        [6, 24, 42, 49],  # the generic DFlash +1 shift
        [5, 23, 41],  # no final-norm id
        [23, 5, 41, 48],  # unsorted
        [5, 5, 41, 48],  # repeated
        [-1, 23, 41, 48],
        [],
        None,
    ],
)
def test_mini_capture_ids_rejected(ids):
    with pytest.raises(ValueError, match="target_layer_ids"):
        _mini_text_config().resolve_dflash_capture_layers(ids)


def test_capture_ids_need_the_checkpoint_loop_passes():
    loop = {**MINI_LOOP, "is_varloop": True}
    config = Inkling2ModelConfig(
        hidden_size=2304, num_hidden_layers=24, loop_config=loop, loop_num_passes=2
    )
    with pytest.raises(ValueError, match="loop passes"):
        config.resolve_dflash_capture_layers([5, 17, config.num_layer_visits])


def test_inkling_target_maps_dflash_ids_unshifted():
    spec = _spec(_mini_text_config(), {"target_layer_ids": list(MINI_DRAFT_IDS)})
    resolve_target_capture_layers(spec)
    assert spec.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids == (
        MINI_DRAFT_IDS
    )
    assert get_eagle3_aux_layers_from_config(spec) == tuple(MINI_DRAFT_IDS)


def test_other_targets_keep_the_dflash_shift():
    """A target without its own resolver (Qwen3.8) keeps `id + 1`."""
    spec = _spec(SimpleNamespace(), {"target_layer_ids": [5, 15, 25]})
    resolve_target_capture_layers(spec)
    assert not hasattr(
        spec.draft_model_config.hf_config, "eagle_aux_hidden_state_layer_ids"
    )
    assert get_eagle3_aux_layers_from_config(spec) == (6, 16, 26)


def test_inkling_target_rejects_a_mismatched_draft():
    spec = _spec(_mini_text_config(), {"target_layer_ids": [5, 15, 25, 35, 45]})
    with pytest.raises(ValueError, match="target_layer_ids"):
        resolve_target_capture_layers(spec)


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"final_logit_softcapping": 30.0}, (30.0, None)),
        (
            {
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "before_correction",
            },
            (30.0, None),
        ),
        (
            {
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction",
            },
            (None, 30.0),
        ),
        ({"selector_softcap_mode": "after_correction"}, (None, None)),
        ({}, (None, None)),
    ],
)
def test_softcap_placement(config, expected):
    assert dflash2_softcaps(config) == expected


def test_softcap_mode_is_checked():
    with pytest.raises(ValueError, match="selector_softcap_mode"):
        dflash2_softcaps(
            {"final_logit_softcapping": 30.0, "selector_softcap_mode": "after"}
        )


def _selector_inputs(top_k: int, rank: int, vocab: int):
    g = torch.Generator().manual_seed(7)
    candidate_ids = torch.randint(0, vocab, (2, 7, top_k), generator=g)
    # Large logits, so where the cap applies changes the scores.
    unary = torch.randn(2, 7, top_k, generator=g) * 40
    hidden = torch.randn(2, 7, 32, generator=g)
    anchors = torch.randint(0, vocab, (2,), generator=g)
    return candidate_ids, unary, hidden, anchors


@pytest.mark.parametrize("mode", ["before_correction", "after_correction"])
def test_selector_caps_in_the_configured_order(default_vllm_config, monkeypatch, mode):
    """after_correction: cap(unary + edges); before_correction: the unary
    logits come capped from the candidate head and the edges are added raw."""
    top_k, rank, vocab, cap = 4, 8, 50, 30.0
    unary_cap, score_cap = dflash2_softcaps(
        {"final_logit_softcapping": cap, "selector_softcap_mode": mode}
    )
    # One shard, so the linear layer needs no process group.
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    selector = CandidateSelector(
        hidden_size=32,
        vocab_size=vocab,
        rank=rank,
        top_k=top_k,
        params_dtype=torch.float32,
        prefix="candidate_selector",
        score_softcap=score_cap,
    )
    g = torch.Generator().manual_seed(8)
    with torch.no_grad():
        selector.predecessor_codebook.copy_(torch.randn(vocab, rank, generator=g))
        selector.successor_codebook.copy_(torch.randn(vocab, rank, generator=g) * 4)
        selector.hidden_projection.weight.copy_(torch.randn(rank, 32, generator=g))
    candidate_ids, raw_unary, hidden, anchors = _selector_inputs(top_k, rank, vocab)

    def capped(x):
        return torch.tanh(x / cap) * cap

    unary = capped(raw_unary) if unary_cap is not None else raw_unary
    # forward, not __call__: the torch.compile wrapper would pick a device.
    scores = selector.forward(candidate_ids, unary, hidden, anchors)

    projected = hidden @ selector.hidden_projection.weight.t()
    edges = _score_edges_reference(
        selector.predecessor_codebook,
        selector.successor_codebook,
        candidate_ids,
        torch.zeros_like(raw_unary),
        projected,
        anchors,
        top_k,
    )
    if mode == "after_correction":
        expected = capped(raw_unary[:, :, None] + edges)
        assert scores.abs().max() <= cap
    else:
        expected = capped(raw_unary)[:, :, None] + edges
        assert scores.abs().max() > cap
    torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-4)


def test_rms_norm_rounds_once():
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(5, 64, generator=g) * 3).bfloat16()
    w = (0.5 + torch.rand(64, generator=g)).bfloat16()
    xf = x.float()
    ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w.float()
    out = _rms_norm_round_once(x, w, 1e-6)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref.bfloat16(), atol=0, rtol=0)


def _draft_embedding(vocab: int, hidden: int) -> SimpleNamespace:
    g = torch.Generator().manual_seed(10)
    embed = nn.Embedding(vocab, hidden)
    with torch.no_grad():
        embed.weight.copy_(torch.randn(vocab, hidden, generator=g) * 5)
    return SimpleNamespace(
        embed_tokens=embed,
        # embed_input_ids casts to the mask embedding's dtype.
        mask_embedding=torch.zeros(hidden),
        has_separate_mask_embedding=False,
        mask_token_id=7,
        input_embed_norm_weight=None,
        input_embed_norm_eps=0.0,
        config=SimpleNamespace(hidden_size=hidden),
    )


def test_draft_embeds_through_the_target_embed_norm():
    """Anchor and mask tokens alike: `embed_norm(embed_tokens(ids))`."""
    vocab, hidden = 11, 16
    draft = _draft_embedding(vocab, hidden)
    ids = torch.tensor([3, 7, 7, 7])
    raw = DFlashQwen3Model.embed_input_ids(draft, ids)
    torch.testing.assert_close(raw, draft.embed_tokens(ids))

    embed_norm = SimpleNamespace(
        weight=nn.Parameter(torch.rand(1, hidden) + 0.5, requires_grad=False),
        eps=1e-6,
    )
    target = SimpleNamespace(
        get_dflash_input_embed_norm=lambda: (embed_norm.weight[0], embed_norm.eps)
    )
    draft.set_input_embed_norm = lambda w, eps: DFlashQwen3Model.set_input_embed_norm(
        draft, w, eps
    )
    share_target_embed_norm(draft, target)
    assert draft.input_embed_norm_weight.data_ptr() == embed_norm.weight.data_ptr()
    normed = DFlashQwen3Model.embed_input_ids(draft, ids)
    expected = _rms_norm_round_once(
        draft.embed_tokens(ids), embed_norm.weight[0], embed_norm.eps
    )
    torch.testing.assert_close(normed, expected)


def test_embed_norm_is_only_for_targets_that_ask():
    draft = _draft_embedding(11, 16)
    share_target_embed_norm(draft, SimpleNamespace())
    assert draft.input_embed_norm_weight is None

    target = SimpleNamespace(get_dflash_input_embed_norm=lambda: (torch.ones(16), 1e-6))
    with pytest.raises(ValueError, match="normalizes its input embedding"):
        share_target_embed_norm(SimpleNamespace(), target)


def test_embed_norm_width_is_checked():
    draft = _draft_embedding(11, 16)
    with pytest.raises(ValueError, match="hidden size"):
        DFlashQwen3Model.set_input_embed_norm(draft, torch.ones(8), 1e-6)

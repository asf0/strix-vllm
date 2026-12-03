# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning for an MLA + Mamba target with a GQA sliding-window draft.

Raon-1-mini (7 NoPE MLA layers, 576-wide bf16 latent; 18 KDA layers whose
state pages are padded to the MLA page) with its DFlash 2 draft (5 sliding-
window layers, 5 KV heads x 128). The platform sets the attention block to
2560 tokens (MLA page 2,949,120 bytes = the padded KDA page); the draft's
page at that block (6,553,600) is no multiple of the MLA page and MLA pages
cannot be padded, so `unify_kv_cache_spec_page_size` refuses, and with Mamba
present there is no full-allocation fallback. `_fit_windowed_draft_pages`
gives the draft the largest 16-aligned divisor of 2560 whose page fits (640)
and pads it to the common page.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, MLAAttentionSpec

pytestmark = pytest.mark.cpu_test

MLA_LAYERS = (3, 7, 11, 15, 19, 23, 24)
MAX_MODEL_LEN = 262144
# The no-draft recipe's startup (raon-1-mini.yaml, GPU_UTIL 0.85).
BASE_KV_BYTES = int(69.83 * 2**30)


def _config():
    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "LBHNC"
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        cache_config=cache_config,
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
        max_in_flight_tokens=8192 + 64,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )


def _raon_layers(num_spec: int, block_size: int, draft: bool):
    """Layer configs as the runner builds them: KDA conv state (q|k|v, width
    3 + num_spec, bf16) and fp32 recurrent state, padded to the MLA page."""
    mla = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=576,
        dtype=torch.bfloat16,
    )
    kda = MambaSpec(
        block_size=block_size,
        shapes=((3 * 5120, 3 + num_spec), (40, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=mla.page_size_bytes,
    )
    layers = {}
    for i in range(25):
        if i in MLA_LAYERS:
            layers[f"model.layers.{i}.self_attn.mla_attn.mla_attn"] = (
                FullAttentionManager.layer_config(mla)
            )
        else:
            layers[f"model.layers.{i}.self_attn"] = MambaManager.layer_config(
                kda,
                enable_prefix_caching=True,
                num_speculative_blocks=num_spec,
                num_prefill_checkpoint_blocks=1,
            )
    if draft:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=5,
            head_size=128,
            dtype=torch.bfloat16,
            block_stride_alignment=MultipleOf(16),
        )
        for i in range(5):
            layers[f"draft.layers.{i}.self_attn.attn"] = replace(
                DFlashSlidingWindowManager.layer_config(
                    spec,
                    sliding_window=2048,
                    num_speculative_tokens=num_spec,
                    num_lookahead_tokens=num_spec + 1,
                ),
                is_draft=True,
            )
    return layers


def _plan(layers):
    config = _config()
    groups = planning.get_kv_cache_groups(config, layers)
    layout = config.cache_config.get_resolved_kv_cache_layout()
    bytes_per_block = planning._get_kv_cache_bytes_per_block(groups, layout)
    num_blocks = BASE_KV_BYTES // bytes_per_block
    per_request = [g.max_allocated_blocks_per_request(config) for g in groups]
    concurrency = num_blocks / sum(per_request)
    # The tensors the worker allocates (checks the padded draft strides).
    planning.get_kv_cache_config_from_groups(config, groups, num_blocks)
    return groups, per_request, int(concurrency * MAX_MODEL_LEN), concurrency


def _summary(groups):
    return [
        (
            g.manager_cls.__name__,
            len(g.layer_names),
            g.block_size,
            {s.page_size_bytes for s in g.kv_cache_specs.values()},
        )
        for g in groups
    ]


def test_without_draft_matches_the_measured_capacity():
    """raon-1-mini.yaml: block 2432 (no spec states), 8,565,611 tokens and
    32.68 x 262,144 at 69.83 GiB, as its startup log reported."""
    groups, per_request, tokens, concurrency = _plan(_raon_layers(0, 2432, False))
    page = 2432 * 576 * 2
    assert _summary(groups) == [
        ("MambaManager", 6, 2432, {page}),
        ("MambaManager", 6, 2432, {page}),
        ("MambaManager", 6, 2432, {page}),
        ("FullAttentionManager", 7, 2432, {page}),
    ]
    assert per_request == [3, 3, 3, 108]
    assert tokens == 8_565_611
    assert round(concurrency, 2) == 32.68


def test_unify_alone_refuses_the_draft():
    layers = _raon_layers(7, 2560, True)
    with pytest.raises(NotImplementedError, match="cannot be padded"):
        planning.unify_kv_cache_spec_page_size(layers)
    assert planning._try_get_full_allocation_fallback_groups(layers) is None


def test_draft_fits_the_target_page():
    page = 2560 * 576 * 2
    assert page == 2_949_120
    target_groups, _, _, _ = _plan(_raon_layers(7, 2560, False))
    groups, per_request, tokens, _ = _plan(_raon_layers(7, 2560, True))

    # The target's groups are unchanged; the draft gets one 640-token group.
    assert _summary(groups[:4]) == _summary(target_groups)
    assert _summary(groups[4:]) == [("DFlashSlidingWindowManager", 5, 640, {page})]
    draft = next(iter(groups[4].kv_cache_specs.values()))
    assert draft.unpadded_page_size_bytes == 640 * 5 * 256 * 2
    assert draft.page_size_bytes == page
    # 640 divides 2560: the scheduler block stays 2560, hashes every 640.
    sizes = [g.block_size for g in groups]
    assert math.lcm(*sizes) == 2560 and math.gcd(*sizes) == 640

    # Per request at 262,144 tokens: KDA 1 + 7 spec + 1 + 1 checkpoint blocks
    # per group, MLA 103, the draft's tail (window 2048 + drafts) 10.
    assert per_request == [10, 10, 10, 103, 10]
    # At the no-draft recipe's 69.83 GiB (the draft's weights come on top).
    assert tokens == 6_658_090


def test_target_only_planning_is_untouched(monkeypatch):
    """The fit runs only where planning used to fail."""
    calls = []
    real = planning._fit_windowed_draft_pages

    def spy(layers):
        calls.append(layers)
        return real(layers)

    monkeypatch.setattr(planning, "_fit_windowed_draft_pages", spy)
    _plan(_raon_layers(0, 2432, False))
    _plan(_raon_layers(7, 2560, False))
    assert calls == []
    _plan(_raon_layers(7, 2560, True))
    assert len(calls) == 1


def test_non_draft_sliding_window_is_not_resized():
    """A target's own sliding-window layers keep their block size: the
    original error stands."""
    layers = _raon_layers(7, 2560, False)
    spec = AttentionSpec(
        block_size=2560, num_kv_heads=5, head_size=128, dtype=torch.bfloat16
    )
    layers["model.swa.0"] = SlidingWindowManager.layer_config(spec, sliding_window=2048)
    with pytest.raises(NotImplementedError, match="cannot be padded"):
        planning.get_kv_cache_groups(_config(), layers)

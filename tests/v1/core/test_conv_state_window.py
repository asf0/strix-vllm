# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache accounting of a short-conv state window (Inkling 2's conv states).

The numbers follow Inkling 2 Mini with the DFlash 2 draft at
`--kv-cache-dtype int8_per_token_head`: conv states of width 4 whose page
unifies to 8-token blocks, 1024-token sliding-window attention and full
attention in 64-token blocks, 7 drafts with 8 lookahead slots, and two steps in
flight (async scheduling)."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_max_concurrency_for_kv_cache_config,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ConvStateWindowManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.cpu_test

WINDOW = 4
NUM_SPEC = 7
LOOKAHEAD = 8
STEPS = 2
MAX_MODEL_LEN = 131072
CHUNKS = (2048, 8192, 16384)

# int8_per_token_head attention: 8 heads x (128 + 128 int8 + 2 fp32 scales).
ATTN_SPEC = AttentionSpec(
    block_size=64,
    num_kv_heads=8,
    head_size=128,
    dtype=torch.int8,
    kv_quant_mode=get_kv_quant_mode("int8_per_token_head"),
    state_content_bytes=264,
)
# The conv state: 4 streams packed into a 1024-wide head, 4-token blocks
# before page unification.
CONV_SPEC = AttentionSpec(
    block_size=4, num_kv_heads=8, head_size=1024, head_size_v=0, dtype=torch.bfloat16
)


def conv_layer(tail: bool, num_spec=NUM_SPEC, lookahead=LOOKAHEAD, spec=CONV_SPEC):
    if not tail:
        return SlidingWindowManager.layer_config(spec, sliding_window=WINDOW)
    return ConvStateWindowManager.layer_config(
        spec,
        sliding_window=WINDOW,
        num_speculative_tokens=num_spec,
        max_in_flight_steps=STEPS,
        num_lookahead_tokens=lookahead,
    )


def mock_vllm_config(chunk: int) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=chunk
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC
        ),
        model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=STEPS * chunk,
        max_concurrent_batches=STEPS,
    )


def inkling2_layer_configs(tail: bool):
    """24 layers, the 12 loop-core ones run 3 passes with their own caches;
    every visit has a conv state, local layers 1024-token windows. Plus the
    DFlash 2 draft's five 2048-token windows."""
    local = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}
    layers = {}
    for layer in range(24):
        for p in range(3 if 6 <= layer < 18 else 1):
            name = f"layers.{layer}" + (f".pass{p}" if p else "")
            layers[f"{name}.conv_state"] = conv_layer(tail)
            layers[f"{name}.attn"] = (
                SlidingWindowManager.layer_config(ATTN_SPEC, sliding_window=1024)
                if layer in local
                else FullAttentionManager.layer_config(ATTN_SPEC)
            )
    for i in range(5):
        draft = DFlashSlidingWindowManager.layer_config(
            ATTN_SPEC,
            sliding_window=2048,
            num_speculative_tokens=NUM_SPEC,
            max_in_flight_steps=STEPS,
            num_lookahead_tokens=LOOKAHEAD,
        )
        layers[f"draft.{i}"] = type(draft)(
            draft.manager_config, draft.spec, is_draft=True
        )
    return layers


def blocks_per_request(groups, vllm_config) -> dict[tuple[str, int], int]:
    totals: dict[tuple[str, int], int] = {}
    for group in groups:
        key = (group.manager_cls.__name__, group.block_size)
        totals[key] = totals.get(key, 0) + group.max_allocated_blocks_per_request(
            vllm_config
        )
    return totals


@pytest.mark.parametrize(
    ("chunk", "conv_before", "swa", "draft"),
    [(2048, 514, 81, 98), (8192, 2050, 273, 102), (16384, 4098, 529, 102)],
)
def test_inkling2_blocks_per_request_by_group(chunk, conv_before, swa, draft):
    """Per group and request at 131k: a conv state charged as a plain sliding
    window grows with the chunk; the tail-backed one holds three tails of
    `cdiv(4 + 7 * 2 + 8 + 1, 8) + 1 = 5` blocks whatever the chunk. The
    attention windows are unchanged."""
    vllm_config = mock_vllm_config(chunk)
    for tail, conv in ((False, conv_before), (True, 15)):
        groups = get_kv_cache_groups(vllm_config, inkling2_layer_configs(tail))
        conv_manager = ConvStateWindowManager if tail else SlidingWindowManager
        # Page unification pads the 64 KiB conv page to the attention page
        # with 8-token blocks; the 96 layers split into groups of 8.
        assert blocks_per_request(groups, vllm_config) == {
            (conv_manager.__name__, 8): 6 * conv,
            ("SlidingWindowManager", 64): 5 * swa,
            ("FullAttentionManager", 64): MAX_MODEL_LEN // 64,
            ("DFlashSlidingWindowManager", 64): draft,
        }


@pytest.mark.parametrize(
    ("chunk", "concurrency_before", "concurrency_after"),
    [(2048, 13.55, 28.91), (8192, 4.83, 21.18), (16384, 2.60, 15.63)],
)
def test_inkling2_max_concurrency(chunk, concurrency_before, concurrency_after):
    """Maximum concurrency at 131k for a 76.9 GiB pool (76,359 blocks of
    1,081,344 B: eight int8 attention pages)."""
    vllm_config = mock_vllm_config(chunk)
    for tail, expected in ((False, concurrency_before), (True, concurrency_after)):
        groups = get_kv_cache_groups(vllm_config, inkling2_layer_configs(tail))
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=groups, num_blocks=76359, hisparse_host_num_blocks=None
        )
        concurrency = get_max_concurrency_for_kv_cache_config(
            vllm_config, kv_cache_config
        )
        assert concurrency == pytest.approx(expected, abs=0.005)


def new_manager(layer, num_gpu_blocks=4096, enable_caching=False):
    block_size = layer.spec.block_size
    return layer.manager_cls(
        new_kv_cache_group(["conv_state"], layer),
        block_pool=BlockPool(
            num_gpu_blocks=num_gpu_blocks,
            enable_caching=enable_caching,
            hash_block_size=block_size,
        ),
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
        max_admission_blocks_per_request=layer.manager_cls.max_admission_blocks(
            layer.manager_config, block_size, STEPS * max(CHUNKS), MAX_MODEL_LEN
        ),
    )


def run_prefill(manager, prompt_len: int, chunk: int, lookahead: int):
    """Chunked prefill with two steps in flight, as the async scheduler
    allocates: each step frees on the processed basis (the start of the step
    still in flight) and is counted before it is allocated. Yields each step's
    first token, target end and the blocks the request then holds."""
    block_pool = manager.block_pool
    in_flight: list[int] = []
    q = 0
    while q < prompt_len:
        t = min(q + chunk, prompt_len)
        processed = in_flight[0] if len(in_flight) == STEPS - 1 else q
        manager.remove_skipped_blocks("r", processed)
        num_free = block_pool.get_num_free_blocks()
        num_tokens = t + lookahead
        counted = manager.get_num_blocks_to_allocate("r", num_tokens, [], q, q, t)
        manager.allocate_new_blocks("r", num_tokens, t)
        assert num_free - block_pool.get_num_free_blocks() == counted
        yield q, t, manager.req_to_blocks["r"]
        in_flight = (in_flight + [q])[-(STEPS - 1) :]
        q = t


@pytest.mark.parametrize("chunk", CHUNKS)
def test_chunk_backs_reads_writes_and_slot_past_target(chunk):
    """Every step finds the window below its first token backed, its tail
    backed (what later steps read, after rejected drafts too) and the slot at
    its target end backed (the remapped writes' target); it holds at most the
    admission cap however long the chunk, where a plain window holds the
    whole chunk."""
    block_size = 8
    spec = CONV_SPEC.copy_with_new_block_size(block_size)
    layer = conv_layer(True, spec=spec)
    manager = new_manager(layer)
    cap = manager.max_admission_blocks_per_request
    assert cap == 15
    tail = WINDOW + NUM_SPEC * STEPS
    max_held = 0
    for q, t, blocks in run_prefill(manager, 40_000, chunk, LOOKAHEAD):
        backed = [not b.is_null for b in blocks]
        assert all(backed[max(q - (WINDOW - 1), 0) // block_size : q // block_size])
        assert all(backed[(t - tail) // block_size : (t + LOOKAHEAD) // block_size + 1])
        assert len(blocks) >= t // block_size + 1
        max_held = max(max_held, sum(backed))
    assert max_held <= cap

    plain = new_manager(conv_layer(False, spec=spec), num_gpu_blocks=16384)
    plain_held = max(
        sum(not b.is_null for b in blocks)
        for _, _, blocks in run_prefill(plain, 40_000, chunk, LOOKAHEAD)
    )
    assert plain_held >= cdiv(STEPS * chunk, block_size)


def test_without_drafts_the_slot_past_target_is_still_backed():
    """No lookahead slots without speculation: the manager still backs the
    slot at the target end, and the block table has a column for it at
    max_model_len."""
    spec = CONV_SPEC.copy_with_new_block_size(8)
    layer = conv_layer(True, num_spec=0, lookahead=0, spec=spec)
    manager = new_manager(layer)
    for _, t, blocks in run_prefill(manager, 1000, 256, 0):
        assert len(blocks) == t // 8 + 1
        assert not blocks[t // 8].is_null
    width = ConvStateWindowManager.max_num_blocks_per_req(
        layer.manager_config, 8, False, mock_vllm_config(2048), MAX_MODEL_LEN
    )
    assert width == MAX_MODEL_LEN // 8 + 1


@pytest.mark.parametrize("num_external_tokens", [40, 41, 45])
def test_chunk_after_load_keeps_the_window_below_it(num_external_tokens):
    """A KV-connector load ends where the next chunk starts, which reads the
    loaded window: the load keeps it backed below the chunk's tail, and the
    count covers what is allocated."""
    spec = CONV_SPEC.copy_with_new_block_size(4)
    manager = new_manager(conv_layer(True, num_spec=0, lookahead=0, spec=spec))
    num_target_tokens = num_external_tokens + 200
    num_free = manager.block_pool.get_num_free_blocks()
    counted = manager.get_num_blocks_to_allocate(
        "r", num_target_tokens, [], num_external_tokens, 0, num_target_tokens
    )
    manager.add_local_computed_blocks("r", [], 0, num_external_tokens)
    manager.allocate_external_computed_blocks(
        "r", 0, num_external_tokens, num_tokens_main_model=num_target_tokens
    )
    manager.allocate_new_blocks("r", num_target_tokens, num_target_tokens)
    blocks = manager.req_to_blocks["r"]
    first_read = num_external_tokens - (WINDOW - 1)
    assert all(
        not b.is_null for b in blocks[first_read // 4 : cdiv(num_external_tokens, 4)]
    )
    assert blocks[cdiv(num_external_tokens, 4)].is_null
    assert counted >= num_free - manager.block_pool.get_num_free_blocks()


def test_prefix_hit_needs_the_window_before_the_hit():
    """The step after a hit reads the 3 inputs below it, so a hit needs the
    blocks holding them (plain sliding window), not the drafter's window
    before the request end."""
    block_size = 4
    block_pool = BlockPool(
        num_gpu_blocks=32, enable_caching=True, hash_block_size=block_size
    )
    block_hashes = [BlockHash(str(i).encode()) for i in range(10)]
    for i in (5, 6, 9):
        block_pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hashes[i], 0), block_pool.blocks[i + 10]
        )
    (blocks,), hit_length = ConvStateWindowManager.find_longest_cache_hit(
        block_hashes=block_hashes,
        max_length=40,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        block_size=block_size,
        manager_config=conv_layer(True).manager_config,
        alignment_tokens=block_size,
        num_request_tokens=41,
    )
    # Block 9 alone holds the 3 tokens below a hit at 40.
    assert hit_length == 40
    assert blocks[9].block_id == 19 and all(b.is_null for b in blocks[:5])


def test_redirect_null_block_writes():
    """Writes into the null block move to the slot of the request's position
    `seq_len`; backed slots and padding keep theirs."""
    from vllm.models.inkling2.amd.sconv import redirect_null_block_writes

    block_size = 8
    # Request 0: tokens at 0..19 of a 20-token step, blocks [0, 0, 7] (its
    # first two blocks unbacked); request 1: 3 decode tokens at 30..32,
    # blocks [.., 4, 5]. Then one padding token.
    block_table = torch.tensor([[0, 0, 7, 0, 0], [0, 0, 0, 4, 5]], dtype=torch.int32)
    seq_lens = torch.tensor([20, 33])
    positions = list(range(20)) + [30, 31, 32]
    seq_idx = torch.tensor([0] * 20 + [1] * 3 + [0], dtype=torch.int32)
    slots = []
    for req, pos in zip(seq_idx.tolist(), positions):
        slots.append(int(block_table[req, pos // block_size]) * block_size + pos % 8)
    slot_mapping = torch.tensor(slots + [-1], dtype=torch.int64)
    expected = slot_mapping.clone()
    expected[:16] = 7 * block_size + 20 % block_size
    redirect_null_block_writes(
        slot_mapping, seq_idx, block_table, seq_lens, 2, block_size
    )
    assert slot_mapping.tolist() == expected.tolist()

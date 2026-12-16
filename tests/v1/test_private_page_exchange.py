# SPDX-License-Identifier: Apache-2.0
"""Worker acknowledgements own the point at which reserved pages may be freed."""

# Third Party
from vllm.v1.core.block_pool import BlockPool
import pytest

# First Party
from lmcache.integration.vllm.experimental.private_page_exchange import PageExchange


@pytest.mark.parametrize("commit", [True, False])
def test_copy_acknowledged_before_release(commit):
    pool = BlockPool(6, enable_caching=False, hash_block_size=16)
    original_free = pool.get_num_free_blocks()
    active = pool.get_new_blocks(3)
    original = list(active)
    exchange = PageExchange(pool)
    ids = exchange.reserve("a", 1, active, 2)
    assert pool.get_num_free_blocks() == 0
    assert all(b.ref_cnt == 2 for b in original)
    if not commit:
        # Native scheduler drops its own ownership when cancelling a request.
        pool.free_blocks(active)
        active = None
        assert pool.get_num_free_blocks() == 0
    exchange.finish("a", 1, active)
    if commit:
        assert [b.block_id for b in active] == ids
        assert all(b.ref_cnt == 0 for b in original)
        pool.free_blocks(active)
    assert pool.get_num_free_blocks() == original_free


def test_reallocation_and_late_completion():
    pool = BlockPool(12, enable_caching=False, hash_block_size=16)
    free = pool.get_num_free_blocks()
    exchange = PageExchange(pool)
    old = pool.get_new_blocks(3)
    exchange.reserve("same", 1, old, 2)
    pool.free_blocks(old)
    new = pool.get_new_blocks(3)
    new_pages = [b.block_id for b in new]
    published = exchange.reserve("same", 2, new, 2)
    assert not exchange.finish("same", 1, new)
    assert [b.block_id for b in new] == new_pages
    assert exchange.finish("same", 2, new)
    assert [b.block_id for b in new] == published
    assert not exchange.finish("same", 2, new)
    pool.free_blocks(new)
    assert pool.get_num_free_blocks() == free


def test_failed_reservation_preserves_references():
    pool = BlockPool(4, enable_caching=False, hash_block_size=16)
    active = pool.get_new_blocks(2)
    exchange = PageExchange(pool)
    assert exchange.reserve("tight", 1, active, 2) is None
    assert pool.get_num_free_blocks() == 1
    assert all(b.ref_cnt == 1 for b in active)
    assert not exchange.pending

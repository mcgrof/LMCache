# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned pages retained until a synchronous worker acknowledges its copy."""

# Standard
from dataclasses import dataclass

# Third Party
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass
class _Reservation:
    source: list[KVCacheBlock]
    destination: list[KVCacheBlock]


class PageExchange:
    def __init__(self, pool: BlockPool):
        self.pool = pool
        self.pending: dict[tuple[str, int], _Reservation] = {}

    def reserve(
        self, request_id: str, generation: int, active: list[KVCacheBlock], count: int
    ) -> list[int] | None:
        """Pin exclusively owned source pages and allocate unpublished destinations."""
        key = (request_id, generation)
        if key in self.pending or count < 1 or not active:
            raise ValueError("Invalid or duplicate private reservation")
        if any(b.ref_cnt != 1 or b.block_hash is not None or b.is_null for b in active):
            raise ValueError("Selection requires exclusive, unhashed source pages")
        if len({b.block_id for b in active}) != len(active) or count > len(active):
            raise ValueError("Invalid source pages or destination size")
        if self.pool.get_num_free_blocks() < count:
            return None
        source = list(active)
        dest = self.pool.get_new_blocks(count)
        self.pool.touch(source)
        self.pending[key] = _Reservation(source, dest)
        return [b.block_id for b in dest]

    def finish(
        self, request_id: str, generation: int, active: list[KVCacheBlock] | None
    ) -> bool:
        """Commit to the same live allocation or discard after the worker fence."""
        reservation = self.pending.pop((request_id, generation), None)
        if reservation is None:
            return False
        source, dest = reservation.source, reservation.destination
        publish = (
            active is not None
            and len(active) == len(source)
            and all(
                a is b and b.ref_cnt == 2 for a, b in zip(active, source, strict=True)
            )
        )
        if publish:
            assert active is not None
            active[:] = dest
            self.pool.free_blocks(reversed(source))
        else:
            self.pool.free_blocks(reversed(dest))
        self.pool.free_blocks(reversed(source))
        return publish

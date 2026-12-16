# SPDX-License-Identifier: Apache-2.0
"""Replay private selection at the original prompt boundary on vLLM 0.25.1."""

# Third Party
from vllm.v1.core.sched.scheduler import Scheduler


class PrivateReplayScheduler(Scheduler):
    """Match prefill and decode boundaries only for the isolated trial."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.need_mamba_block_aligned_split:
            raise ValueError("Fixture scheduler requires a full-attention model")
        # vLLM 0.25.1 invokes this split hook before allocation on both
        # the waiting and running queues, even for a recomputed request.
        self.need_mamba_block_aligned_split = True

    def _mamba_block_aligned_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
        num_uncached_common_prefix_tokens=0,
    ):
        trackers = getattr(self.connector, "request_trackers", {})
        tracker = trackers.get(request.request_id)
        if not getattr(tracker, "private_copy_budget", None):
            return num_new_tokens
        before = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        if before < request.num_prompt_tokens:
            # Keep the fresh and restored suffix in the same attention shape.
            chunk = self.connector.scheduler_adapter.lmcache_tokens_per_chunk
            end = min(((before // chunk) + 1) * chunk, request.num_prompt_tokens)
            return end - before if num_new_tokens >= end - before else 0
        # Recompute already-generated tokens using their original decode shape.
        return min(1, num_new_tokens)

"""Evicts the chunk whose next use is furthest away. Needs the future, so only a bound to compare with.

Uses that the GPU cache will serve do not count: in the replay they are the same under every policy.
It is not a strict bound, because a chunk is worth nothing without the chunks before it.
"""
import heapq
import math

from vllm.v1.kv_offload.cpu.policies.base import CachePolicy


class OraclePolicy(CachePolicy):
    prompts = []    # the whole run: a list of key lists
    gpu_blocks = []    # how many leading blocks of each the GPU serves

    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        self.later, seen = [None] * len(self.prompts), {}
        for i in range(len(self.prompts) - 1, -1, -1):
            self.later[i] = [seen.get(k, math.inf) for k in self.prompts[i]]
            seen.update(dict.fromkeys(self.prompts[i][self.gpu_blocks[i]:], i))
        self.chunks, self.evictable = {}, set()
        self.rank, self.heap = {}, []
        self.current = set()

    def clear(self):
        raise NotImplementedError

    def advance(self, i):
        """Request i is about to run."""
        self.current = set(self.prompts[i])
        for p, (key, later) in enumerate(zip(self.prompts[i], self.later[i])):
            self.rank[key] = (-later, -p)
            if key in self.chunks:
                heapq.heappush(self.heap, (self.rank[key], key))

    def get(self, key):
        return self.chunks.get(key)

    def insert(self, key, chunk, req_context):
        self.chunks[key] = chunk
        heapq.heappush(self.heap, (self.rank[key], key))

    def remove(self, key):
        del self.chunks[key]
        self.evictable.discard(key)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context):
        pass

    def mark_evictable(self, key):
        self.evictable.add(key)

    def mark_non_evictable(self, key):
        self.evictable.discard(key)

    def evict(self, n, protected):
        if len(self.evictable - protected) < n:
            return None
        # Evicting below the chunks that are being stored would make them unreachable.
        if len(self.evictable - protected - self.current) >= n:
            protected = protected | self.current
        victims, skipped = [], []
        while len(victims) < n:
            entry = heapq.heappop(self.heap)
            key = entry[1]
            if key not in self.chunks or self.rank[key] != entry[0]:
                continue
            if key not in self.evictable or key in protected:
                skipped.append(entry)
                continue
            victims.append((key, self.chunks[key]))
            self.remove(key)
        for entry in skipped:
            heapq.heappush(self.heap, entry)
        return victims

"""RR-Evict for vLLM's CPU KV offload tier.

Implements the round-robin tail eviction of "RR-Evict: Fine-Grained Prefix Cache
Eviction beyond LRU for Agentic LLM Serving" (Pan et al., arXiv:2609.32278) as an
out-of-tree vLLM CachePolicy. The paper evaluates it for the GPU prefix cache in
SGLang and leaves CPU offloading to future work.

LRU drops whole conversations: every turn refreshes all chunks of its history, so
the chunks of one conversation reach the cold end together. RR-Evict instead takes
a few chunks from the tail of one conversation, then moves on to the next, so that
each keeps a usable prefix.

No session id is needed. A chunk's key identifies its whole prefix, so resident
chunks form a forest, and each leaf is the tail of one conversation. A shared
system prompt is an inner node: it can only go after every conversation on it.

Finished conversations that nobody signals as finished lose chunks as slowly as
live ones. The paper suggests, but does not test, recency tiers against that.
RREvictTierCachePolicy is that idea with two tiers and a learned boundary: a
conversation idle for clearly longer than almost all observed returns is presumed
finished, and goes first, oldest first. RREvictCachePolicy is the plain algorithm.
"""
import os
from collections import OrderedDict, deque

from vllm.v1.kv_offload.cpu.policies.base import CachePolicy

from kv_eviction.prefix import PrefixLinks


class RREvictCachePolicy(CachePolicy):
    # Consecutive chunks taken from one tail before moving on. The paper uses
    # 1,024 tokens; how many chunks that is depends on vLLM's block size.
    tail_chunks = int(os.environ.get("RR_EVICT_TAIL_CHUNKS", "16"))

    # Presumed finished after `idle_factor` times the 95th percentile of the
    # return gaps seen so far, in requests. 0 turns this off.
    idle_factor = 0
    min_gaps = 20    # plain round-robin until this many returns were seen

    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        self.clear()

    def clear(self):
        self.chunks = {}    # key -> ChunkStatus
        self.parent = {}    # resident key -> key of the preceding chunk, or None
        self.num_children = {}    # key -> number of resident children (key itself may be absent)
        self.tails = OrderedDict()    # resident keys without resident children, next victim first
        self.evictable = OrderedDict()    # ref_cnt == 0
        self.clock = 0    # finished requests
        self.last_use = {}    # resident key -> clock
        self.ends = OrderedDict()    # last key of a request -> clock, also for evicted ones
        self.gaps = deque(maxlen=512)
        self.idle_limit = None
        self.links = PrefixLinks()

    # --- forest ---

    def _add(self, key, parent):
        self.parent[key] = parent
        if parent is not None:
            self.num_children[parent] = self.num_children.get(parent, 0) + 1
            self.tails.pop(parent, None)
        if not self.num_children.get(key):
            self.tails[key] = None

    def _drop(self, key):
        """Forget a chunk. Returns its parent if that is now a tail."""
        chunk = self.chunks.pop(key)
        self.evictable.pop(key, None)
        self.tails.pop(key, None)
        self.last_use.pop(key, None)
        parent = self.parent.pop(key)
        if parent is None:
            return chunk, None
        self.num_children[parent] -= 1
        if self.num_children[parent]:
            return chunk, None
        del self.num_children[parent]
        if parent not in self.chunks:
            return chunk, None
        self.tails[parent] = None    # joins at the back of the queue
        return chunk, parent

    # --- CachePolicy ---

    def get(self, key):
        return self.chunks.get(key)

    def insert(self, key, chunk, req_context):
        self.chunks[key] = chunk
        self.last_use[key] = self.clock
        self._add(key, self.links.get(key, req_context))
        if chunk.ref_cnt == 0:
            self.evictable[key] = None

    def remove(self, key):
        self._drop(key)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context):
        # The conversation just ran: its tail goes to the back of the queue.
        for keys in key_groups:
            for key in keys:
                if key in self.tails:
                    self.tails.move_to_end(key)
        self.clock += 1
        for key in req_context.get_prefix_keys(None):
            if key in self.last_use:
                self.last_use[key] = self.clock
        # The next prompt need not contain the answer token for token, so learn from prompts only.
        prompt = req_context.get_prefix_keys(req_context.num_prompt_tokens)
        if self.idle_factor and prompt:
            self._learn_gap(prompt)

    def _learn_gap(self, prefix):
        # The latest earlier request whose whole prompt is a prefix of this one
        # is the previous turn, whether or not its chunks are still resident.
        for key in reversed(prefix):
            clock = self.ends.pop(key, None)
            if clock is not None:
                self.gaps.append(self.clock - clock)
                if len(self.gaps) >= self.min_gaps:
                    self.idle_limit = self.idle_factor * sorted(self.gaps)[int(len(self.gaps) * 0.95)]
                break
        self.ends[prefix[-1]] = self.clock
        if len(self.ends) > 4096:
            self.ends.popitem(last=False)

    def mark_evictable(self, key):
        self.evictable[key] = None

    def mark_non_evictable(self, key):
        self.evictable.pop(key, None)

    def evict(self, n, protected):
        if n <= 0:
            return []
        if len(self.evictable) - sum(key in self.evictable for key in protected) < n:
            return None
        victims = []
        for keep_retained in (True, False):
            def allowed(key):
                return key in self.evictable and key not in protected and not (keep_retained and self.chunks[key].retained)

            if self.idle_limit is not None:
                limit = self.clock - self.idle_limit
                stale = [k for k in self.tails if self.last_use[k] < limit]
                for key in sorted(stale, key=self.last_use.__getitem__):
                    while key is not None and len(victims) < n and allowed(key) and self.last_use[key] < limit:
                        chunk, parent = self._drop(key)
                        victims.append((key, chunk))
                        key = parent

            progress = True
            while progress and len(victims) < n:
                progress = False
                for key in list(self.tails):    # one round over the conversations
                    if key not in self.tails:
                        continue
                    for _ in range(self.tail_chunks):
                        if key is None or len(victims) == n or not allowed(key):
                            break
                        chunk, parent = self._drop(key)
                        victims.append((key, chunk))
                        progress = True
                        key = parent
                    if len(victims) == n:
                        break
            # Only chunks under a pinned or protected descendant are left.
            for key in [k for k in self.evictable if allowed(k)] if len(victims) < n else ():
                if len(victims) == n:
                    break
                victims.append((key, self._drop(key)[0]))
        assert len(victims) == n
        return victims


class RREvictTierCachePolicy(RREvictCachePolicy):
    idle_factor = float(os.environ.get("RR_EVICT_IDLE_FACTOR", "1.5"))

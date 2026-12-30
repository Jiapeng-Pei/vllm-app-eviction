"""Hit-density eviction for vLLM's CPU KV offload tier.

Brings LHD ("LHD: Improving Cache Hit Rate by Maximizing Hit Density", Beckmann,
Chen and Cidon, NSDI 2018) to KV prefix caching, as an out-of-tree vLLM CachePolicy.

A conversation occupies its chunks until its next turn. The policy learns, online,
after how many other requests conversations come back, and values a conversation that
has been idle for `a` requests by the best achievable rate of

    P(it returns within the next H requests) / E[requests until it returns or H]

It evicts the lowest value first. LRU assumes the longest idle is the least useful.
Here that follows from the data or it does not: if turns are cyclic, the longest idle
conversation is the next to return, and one that was just served is the better victim,
while one idle for much longer than any observed return is presumed finished.

What is specific to KV caches:
- Chunks of one prefix live and die together, so statistics are kept per conversation,
  not per chunk. No session id is needed: chunk keys identify their whole prefix.
- Only tails are evicted, so a cached prefix never has a hole. A shared system prompt
  goes last, once no conversation on it is resident.
- Returns are recorded for evicted conversations too. Learning only from hits would
  hide exactly the returns that the cache failed to serve.
"""
from collections import OrderedDict, deque

import numpy as np

from vllm.v1.kv_offload.cpu.policies.base import CachePolicy

from kv_eviction.prefix import PrefixLinks


class ReturnModel:
    """Return-time statistics of idle conversations, in finished requests."""

    MIN_RETURNS = 16    # behave as LRU until this many were seen
    MAX_AGE = 1024
    REFRESH = 8

    def __init__(self):
        self.clock = 0
        self.open = OrderedDict()    # last key of a prompt -> clock, oldest first
        self.gaps = deque(maxlen=1024)
        self.values = None    # age -> value

    def observe(self, prefix):
        """A request with these keys finished."""
        self.clock += 1
        # Its previous turn is the latest request whose keys are a prefix of these.
        for key in reversed(prefix):
            clock = self.open.pop(key, None)
            if clock is not None:
                self.gaps.append(min(self.clock - clock, self.MAX_AGE))
                break
        self.open[prefix[-1]] = self.clock
        while len(self.open) > self.gaps.maxlen:
            self.open.popitem(last=False)
        if len(self.gaps) >= self.MIN_RETURNS and (self.values is None or self.clock % self.REFRESH == 0):
            self.fit()

    def fit(self):
        n = max(self.gaps)    # no return was seen later, so later ages are worth 0
        returned = np.bincount(np.fromiter(self.gaps, int), minlength=n + 1).astype(float)
        # Conversations that have not returned count as at risk up to their age.
        waiting = np.bincount([min(self.clock - c, n) for c in self.open.values()], minlength=n + 1)
        at_risk = np.cumsum((returned + waiting)[::-1])[::-1]
        hazard = returned / np.maximum(at_risk, 1)    # P(returns at age a | not before)
        survival = np.concatenate(([1.0], np.cumprod(1 - hazard)))    # P(not returned before age a)
        values = np.zeros(self.MAX_AGE + 1)
        for age in range(n):
            # Idle for `age` requests; can return at age + 1, ..., n.
            alive = survival[age + 1]
            if alive < 1e-9:
                continue
            gain = alive - survival[age + 2:]
            cost = np.concatenate(([alive], alive + np.cumsum(survival[age + 2:n + 1])))[:len(gain)]
            values[age] = (gain / cost).max()
        self.values = values

    def value(self, idle):
        return self.values[min(idle, self.MAX_AGE)] if self.values is not None else 0.0


class LHDCachePolicy(CachePolicy):

    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        self.clear()

    def clear(self):
        self.model = ReturnModel()
        self.links = PrefixLinks()
        self.chunks = {}    # key -> ChunkStatus
        self.parent = {}    # resident key -> key of the preceding chunk, or None
        self.num_children = {}    # key -> number of resident children (key itself may be absent)
        self.tails = {}    # resident keys without resident children
        self.last_use = {}    # resident key -> clock
        self.evictable = {}    # ref_cnt == 0

    def _add(self, key, parent):
        self.parent[key] = parent
        if parent is not None:
            self.num_children[parent] = self.num_children.get(parent, 0) + 1
            self.tails.pop(parent, None)
        if not self.num_children.get(key):
            self.tails[key] = None

    def _drop(self, key):
        """Forget a chunk. Returns it, and its parent if that is now a tail."""
        chunk = self.chunks.pop(key)
        self.evictable.pop(key, None)
        self.tails.pop(key, None)
        del self.last_use[key]
        parent = self.parent.pop(key)
        if parent is not None:
            self.num_children[parent] -= 1
            if self.num_children[parent] == 0:
                del self.num_children[parent]
                if parent in self.chunks:
                    self.tails[parent] = None
                    return chunk, parent
        return chunk, None

    def get(self, key):
        return self.chunks.get(key)

    def insert(self, key, chunk, req_context):
        self.chunks[key] = chunk
        self.last_use[key] = self.model.clock
        self._add(key, self.links.get(key, req_context))
        if chunk.ref_cnt == 0:
            self.evictable[key] = None

    def remove(self, key):
        self._drop(key)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context):
        # The next prompt need not contain the answer token for token, so learn from prompts only.
        prompt = req_context.get_prefix_keys(req_context.num_prompt_tokens)
        if not prompt:
            return
        self.model.observe(prompt)
        for key in req_context.get_prefix_keys(None):    # also chunks served from the GPU, which the manager does not report
            if key in self.last_use:
                self.last_use[key] = self.model.clock

    def mark_evictable(self, key):
        self.evictable[key] = None

    def mark_non_evictable(self, key):
        self.evictable.pop(key, None)

    def evict(self, n, protected):
        if n <= 0:
            return []
        if len(self.evictable) - sum(key in self.evictable for key in protected) < n:
            return None
        clock, value = self.model.clock, self.model.value

        def rank(key):    # lowest value first, then least recently used
            return value(clock - self.last_use[key]), self.last_use[key]

        victims = []
        for spare_retained in (True, False):
            def allowed(key):
                return key in self.evictable and key not in protected and not (spare_retained and self.chunks[key].retained)

            tails = {key: None for key in self.tails if allowed(key)}    # not a set, whose order varies between runs
            while tails and len(victims) < n:
                worst = min(tails, key=rank)
                del tails[worst]
                key, bound = worst, min(map(rank, tails), default=None)
                while key is not None and len(victims) < n and allowed(key):
                    if bound is not None and rank(key) > bound:    # a shared, more recently used chunk
                        tails[key] = None
                        break
                    chunk, key_above = self._drop(key)
                    victims.append((key, chunk))
                    key = key_above
            # What is left sits above a pinned or protected chunk.
            for key in sorted((k for k in self.evictable if allowed(k)), key=rank) if len(victims) < n else ():
                if len(victims) == n:
                    break
                victims.append((key, self._drop(key)[0]))
        assert len(victims) == n
        return victims

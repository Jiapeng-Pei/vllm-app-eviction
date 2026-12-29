"""APP (Adaptive Prefix Portfolio) for vLLM's CPU KV offload tier.

Unofficial implementation of Section 4 of "Coordinated KV Cache Residency and
Adaptive Prefix Eviction for Agentic LLM Serving" (Ling et al., arXiv:2612.16206).
Equation numbers refer to that paper; docs/paper-mapping.md lists the differences.

Every cached block is in one group: private to a session, shared by several, or
obsolete (cut off when its session rewrote its history). Obsolete blocks go first.
After them, the private tail with the highest expected cost of waiting for its
session competes with the least recently used shared block. Three models estimate
that cost. Each also runs a shadow allocation, one integer per session, and the
model whose shadow would have served the most blocks picks the next victims.
"""
import heapq
import math
import time
from collections import OrderedDict

import numpy as np

from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy

E0, E1, E2 = range(3)    # predicted return in requests, recency, predicted return in seconds
REQUESTS, SECONDS = range(2)
AXIS = (REQUESTS, REQUESTS, SECONDS)
EPS = (1.0, 1.0, 1e-3)
BINS = 8

SHARED, OBSOLETE = "shared", "obsolete"


class Moments:
    """Running mean and variance of return gaps, one row per session, one column per axis (Eq. 8)."""

    def __init__(self, rows):
        self.n = np.zeros(rows, int)
        self.mean = np.zeros((rows, 2))
        self.var = np.zeros((rows, 2))

    def add(self, row, gap):
        self.n[row] += 1
        step = 1 / math.sqrt(self.n[row])
        d = gap - self.mean[row]
        self.mean[row] += step * d
        self.var[row] = (1 - step) * (self.var[row] + step * d * d)


def return_cost(mean, var, age, eps):
    """Eq. 9: near the predicted return if gaps are regular, the age if they are not."""
    regularity = mean**2 / (mean**2 + var + eps**2)
    return eps + regularity * np.abs(mean - age) + (1 - regularity) * age


def retained_fractions(lcp, length):
    """Eq. 6: the part of each of the BINS equal slices of a prompt that lies before `lcp`."""
    edges = np.arange(BINS + 1) * length / BINS
    return np.clip(np.minimum(edges[1:], lcp) - edges[:-1], 0, None) / (length / BINS)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Session:
    __slots__ = ("id", "row", "keys", "private")

    def __init__(self, sid, row):
        self.id, self.row = sid, row
        self.keys = []    # latest prompt
        self.private = {}    # position -> resident key


class Request:
    __slots__ = ("session", "hits", "chunk_tokens")

    def __init__(self, session, hits, chunk_tokens):
        self.session, self.hits, self.chunk_tokens = session, hits, chunk_tokens


class APPCachePolicy(CachePolicy):
    models = (E0, E1, E2)
    max_sessions = 4096
    clock = staticmethod(time.monotonic)

    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        self.clear()

    def clear(self):
        self.chunks = {}
        self.evictable = set()
        self.group = {}    # resident key -> Session, SHARED or OBSOLETE
        self.position = {}    # resident key -> position in its prompt, from 1
        self.shared = OrderedDict()    # key -> (request index, time) of last use, oldest first
        self.obsolete = []    # heap of (-position, key); entries can be stale

        self.sessions = OrderedDict()    # id -> Session, least recent arrival first
        self.requests = {}    # unfinished, by req_id
        self.owner = {}    # key -> the last session with it in its latest prompt, resident or not

        rows = self.max_sessions
        self.free_rows = list(range(rows))[::-1]
        self.num_rows = 0    # rows in use are below this
        self.length = np.zeros(rows, int)    # L: blocks in the latest prompt
        self.count = np.zeros(rows, int)    # N: requests
        self.at = np.zeros((rows, 2))    # last arrival
        self.kept = np.ones((rows, BINS))    # q
        self.tail = np.zeros(rows, int)    # highest private position, 0 if none
        self.gaps = Moments(rows)
        self.all_gaps = Moments(1)

        self.now = np.zeros(2)    # request index and time of the latest arrival
        self.costs = {}    # model -> return cost of every row, valid until the next arrival
        self.shadow = np.zeros((rows, 3), int)    # k: blocks each model would keep
        self.feedback = np.zeros(3)    # J
        self.finished = 0
        self.model = self.models[0]

    # --- sessions ---

    def _find_session(self, req_context, keys):
        """The session this request continues, or None."""
        if req_context.session_id is not None:
            return self.sessions.get(req_context.session_id)
        for shared_len in range(len(keys), 0, -1):
            s = self.owner.get(keys[shared_len - 1])
            if s is not None:
                # Less than half in common is a shared system prompt, not a next turn.
                return s if 2 * shared_len >= len(s.keys) else None
        return None

    def _new_session(self, sid):
        if not self.free_rows:
            self._forget(next(iter(self.sessions.values())))
        s = self.sessions[sid] = Session(sid, self.free_rows.pop())
        self.num_rows = max(self.num_rows, s.row + 1)
        return s

    def _forget(self, s):
        for p in list(s.private):
            self._make_obsolete(s, p)
        for key in s.keys:
            if self.owner.get(key) is s:
                del self.owner[key]
        del self.sessions[s.id]
        row = s.row
        self.length[row] = self.count[row] = self.gaps.n[row] = 0
        self.gaps.mean[row] = self.gaps.var[row] = self.at[row] = 0
        self.kept[row] = 1
        self.shadow[row] = 0
        self.free_rows.append(row)

    def _arrive(self, req_context):
        """Procedure Arrive of Algorithm 1, when a request first reaches the policy."""
        request = self.requests.get(req_context.req_id)
        if request is not None:
            return request
        keys = req_context.get_prefix_keys(req_context.num_prompt_tokens)
        s = self._find_session(req_context, keys)
        if s is None:
            s = self._new_session(req_context.req_id if req_context.session_id is None else req_context.session_id)
        row, lcp = s.row, common_prefix(s.keys, keys)
        hits = np.minimum(self.shadow[row], lcp)

        self.now = np.array([self.now[REQUESTS] + 1, self.clock()])
        self.costs.clear()
        if self.count[row]:
            gap = self.now - self.at[row]
            self.gaps.add(row, gap)
            self.all_gaps.add(0, gap)
            if s.keys:
                step = 1 / math.sqrt(self.count[row])
                self.kept[row] += step * (retained_fractions(lcp, len(s.keys)) - self.kept[row])
        self.at[row] = self.now
        self.count[row] += 1
        self.length[row] = len(keys)

        for p in [p for p in s.private if p > lcp]:
            # Blocks of the last answer are above the old prompt, but can be in the new one.
            if p > len(keys) or keys[p - 1] != s.private[p]:
                self._make_obsolete(s, p)
        for key in s.keys[lcp:]:
            if self.owner.get(key) is s:
                del self.owner[key]
        s.keys = keys
        self.sessions.move_to_end(s.id)
        for p in range(len(keys), 0, -1):    # so that the tail of a shared prefix is older than its head
            key = keys[p - 1]
            self.owner[key] = s
            group = self.group.get(key)
            if group is None or group is s:
                continue
            if group is OBSOLETE:    # the old branch is back
                self._make_private(s, p, key)
                continue
            if group is not SHARED:
                self._leave(group, p)
                self.group[key] = SHARED
            self.shared[key] = tuple(self.now)
            self.shared.move_to_end(key)

        # All chunks span the same number of tokens, so the first one's end is the chunk size.
        chunk_tokens = req_context.get_offload_key_position(keys[0]) if keys else None
        request = self.requests[req_context.req_id] = Request(s, hits, chunk_tokens)
        return request

    def _complete(self, request):
        """Procedure Complete of Algorithm 1. Chooses the model for the next request."""
        if len(self.models) == 1:
            return
        s = request.session
        for e in self.models:
            if self.sessions.get(s.id) is s:
                self._shadow_allocate(e, s.row, request.hits[e])
        decay = 1 / math.sqrt(self.finished + 1)
        self.finished += 1
        self.feedback = (1 - decay) * self.feedback + request.hits / self.cache_capacity    # Eq. 10
        self.model = max(self.models, key=lambda e: (self.feedback[e], -e))

    # --- scores ---

    def _return_costs(self, e):
        if e not in self.costs:
            rows, axis = slice(self.num_rows), AXIS[e]
            age = self.now[axis] - self.at[rows, axis]
            if e == E1:
                self.costs[e] = 1 + age
            else:
                if self.all_gaps.n[0]:
                    mean, var = self.all_gaps.mean[0, axis], self.all_gaps.var[0, axis]
                else:
                    mean, var = (self.now[REQUESTS] / max(1, len(self.sessions)) if e == E0 else 1.0), 0.0
                known = self.gaps.n[rows] > 0
                mean = np.where(known, self.gaps.mean[rows, axis], mean)
                var = np.where(known, self.gaps.var[rows, axis], var)
                self.costs[e] = return_cost(mean, var, age, EPS[e])
        return self.costs[e]

    def _scores(self, e, rows, positions):
        """Eq. 5. The highest score is evicted first."""
        bins = np.minimum(BINS - 1, BINS * (np.maximum(positions, 1) - 1) // np.maximum(self.length[rows], 1))
        kept = np.maximum(self.kept[rows, bins], 1 / (self.count[rows] + 1))
        return self._return_costs(e)[rows] / kept

    def _tail_scores(self, e, tails):
        scores = self._scores(e, np.arange(self.num_rows), tails)
        scores[tails == 0] = -np.inf
        return scores

    def _worst(self, scores):
        """The row to evict from. Ties go to the least recent arrival."""
        ties = np.flatnonzero(scores == scores.max())
        return int(ties[self.at[ties, REQUESTS].argmin()])

    def _bin_of(self, row, p):
        """The first position before and the last position in the slice of the prompt that p is in."""
        length = max(1, int(self.length[row]))
        j = min(BINS - 1, BINS * (p - 1) // length)
        return -(-j * length // BINS), length if j == BINS - 1 else -(-(j + 1) * length // BINS)

    def _shadow_allocate(self, e, row, hit):
        """Give the session what model e would keep of it, at the expense of the worst tails."""
        shadow = self.shadow[:self.num_rows, e]
        length = int(self.length[row])
        shadow[row] = min(shadow[row], hit)
        shadow[row] += min(length - shadow[row], self.cache_capacity - 1 - shadow.sum())
        if shadow[row] >= length:
            return
        scores = self._tail_scores(e, shadow)
        scores[row] = -np.inf
        while shadow[row] < length:
            victim, p = self._worst(scores), int(shadow[row]) + 1
            mine = self._scores(e, row, p)
            if scores[victim] < mine or (scores[victim] == mine and self.at[victim, REQUESTS] > self.at[row, REQUESTS]):
                break
            # Scores are constant within a slice, so move as much as both slices allow.
            tail = int(shadow[victim])
            n = min(tail - self._bin_of(victim, tail)[0], self._bin_of(row, p)[1] - p + 1)
            shadow[victim] -= n
            shadow[row] += n
            scores[victim] = self._scores(e, victim, tail - n) if tail > n else -np.inf

    # --- groups ---

    def _make_private(self, s, p, key):
        self.group[key] = s
        s.private[p] = key
        self.tail[s.row] = max(self.tail[s.row], p)

    def _leave(self, s, p):
        key = s.private.pop(p)
        if p == self.tail[s.row]:
            while p and p not in s.private:
                p = p - 1 if s.private else 0
            self.tail[s.row] = p
        return key

    def _make_obsolete(self, s, p):
        key = self._leave(s, p)
        self._add_obsolete(key, p)

    def _add_obsolete(self, key, p):
        self.group[key] = OBSOLETE
        heapq.heappush(self.obsolete, (-p, key))
        if len(self.obsolete) > 2 * self.cache_capacity:    # mostly stale entries
            self.obsolete = [(-self.position[k], k) for k, group in self.group.items() if group is OBSOLETE]
            heapq.heapify(self.obsolete)

    def _drop(self, key):
        self.evictable.discard(key)
        group, p = self.group.pop(key), self.position.pop(key)
        if group is SHARED:
            del self.shared[key]
        elif group is not OBSOLETE:
            self._leave(group, p)
        return self.chunks.pop(key)

    # --- CachePolicy ---

    def get(self, key):
        return self.chunks.get(key)

    def insert(self, key, chunk, req_context):
        if get_offload_group_idx(key):
            raise NotImplementedError("APPCachePolicy supports models with one KV cache group only")
        request = self._arrive(req_context)
        s, end = request.session, req_context.get_offload_key_position(key)
        if request.chunk_tokens is None:    # the prompt was shorter than one chunk
            request.chunk_tokens = end
        p = end // request.chunk_tokens
        self.chunks[key], self.position[key] = chunk, p
        if chunk.ref_cnt == 0:
            self.evictable.add(key)
        if self.sessions.get(s.id) is not s or (p <= len(s.keys) and s.keys[p - 1] != key):
            # The session was forgotten, or has moved on to another branch.
            self._add_obsolete(key, p)
            return
        if p in s.private:
            self._make_obsolete(s, p)
        self._make_private(s, p, key)

    def remove(self, key):
        self._drop(key)

    def on_request_access(self, keys, req_context):
        self._arrive(req_context)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context):
        self._complete(self._arrive(req_context))
        del self.requests[req_context.req_id]

    def mark_evictable(self, key):
        self.evictable.add(key)

    def mark_non_evictable(self, key):
        self.evictable.discard(key)

    def evict(self, n, protected):
        """Procedure Victim of Algorithm 1, n times."""
        if n <= 0:
            return []
        if len(self.evictable) - sum(key in self.evictable for key in protected) < n:
            return None
        victims = []
        for spare_retained in (True, False):
            for key in self._candidates(lambda key: key in self.evictable and key not in protected
                                        and not (spare_retained and self.chunks[key].retained)):
                victims.append((key, self._drop(key)))
                if len(victims) == n:
                    return victims
        raise AssertionError("fewer evictable chunks than counted")

    def _candidates(self, allowed):
        """Yields allowed keys, worst first. The caller drops each before it asks for the next."""
        skipped = []
        try:
            while self.obsolete:
                entry = heapq.heappop(self.obsolete)
                if self.group.get(entry[1]) is OBSOLETE and self.position[entry[1]] == -entry[0]:
                    if allowed(entry[1]):
                        yield entry[1]
                    else:
                        skipped.append(entry)
        finally:
            for entry in skipped:
                heapq.heappush(self.obsolete, entry)

        e, rows = self.model, {s.row: s for s in self.sessions.values() if s.private}
        axis = AXIS[e]
        scores = self._tail_scores(e, self.tail[:self.num_rows])
        while True:
            oldest = next((key for key in self.shared if allowed(key)), None)
            row = self._worst(scores) if rows else None
            if row is not None and scores[row] == -np.inf:
                row = None
            if oldest is not None:
                used = self.shared[oldest]
                idle = self.now[axis] - used[axis]
                idle = EPS[E2] + idle if e == E2 else max(1, idle)    # Eq. 7
                if row is None or (idle, -used[REQUESTS]) > (scores[row], -self.at[row, REQUESTS]):
                    yield oldest
                    continue
            if row is None:
                break
            s = rows[row]
            start = self._bin_of(row, int(self.tail[row]))[0]
            while self.tail[row] > start and allowed(s.private[int(self.tail[row])]):
                yield s.private[int(self.tail[row])]
            blocked = self.tail[row] > start
            scores[row] = -np.inf if blocked or not self.tail[row] else self._scores(e, row, int(self.tail[row]))

        # What is left sits below a pinned or protected block.
        yield from sorted(filter(allowed, self.evictable), key=self.position.__getitem__, reverse=True)


class APPE0CachePolicy(APPCachePolicy):
    models = (E0,)


class APPE1CachePolicy(APPCachePolicy):
    models = (E1,)


class APPE2CachePolicy(APPCachePolicy):
    models = (E2,)

import hashlib
import random

import numpy as np

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger, make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

CHUNK = 64
STORE = StoreTrigger.ON_COMPUTE
POLICIES = {
    "app": ("APPCachePolicy", "kv_eviction.app"),
    "lhd": ("LHDCachePolicy", "kv_eviction.lhd"),
    "rr": ("RREvictCachePolicy", "kv_eviction.rr_evict"),
    "rr_tier": ("RREvictTierCachePolicy", "kv_eviction.rr_evict"),
    "lru": ("lru", None),
    "arc": ("arc", None),
}


def manager(chunks, policy="app"):
    return CPUOffloadingManager(num_chunks=chunks, cache_policy=POLICIES[policy][0], cache_policy_module_path=POLICIES[policy][1])


def keys_of(blocks):
    """Chained keys, like vLLM's: each identifies the whole prefix up to its block."""
    keys, h = [], b""
    for block in blocks:
        h = hashlib.sha256(h + repr(block).encode()).digest()
        keys.append(make_offload_key(h, 0))
    return keys


def context(req_id, keys, session=None, prompt_chunks=None):
    n = len(keys) if prompt_chunks is None else prompt_chunks
    return ReqContext(req_id=str(req_id), num_prompt_tokens=n * CHUNK + 3, session_id=session,
                      _offload_key_positions={k: (i + 1) * CHUNK for i, k in enumerate(keys)})


def begin(m, ctx, keys):
    """Look up, load and store like the connector. Returns (loaded, stored) keys, still in flight."""
    m.on_new_request(ctx)
    n = 0
    while n < len(keys) and m.lookup(keys[n], ctx) is LookupResult.HIT:
        n += 1
    if n:
        m.prepare_load(keys[:n], ctx)
    out = m.prepare_store(keys[n:], ctx, trigger=STORE) if n < len(keys) else None
    return keys[:n], out.keys_to_store if out else []


def end(m, ctx, loaded, stored, success=True):
    if loaded:
        m.complete_load(loaded, ctx)
    if stored:
        m.complete_store(stored, ctx, trigger=STORE, success=success)
    m.on_request_finished(ctx)


def serve(m, req_id, blocks, session=None):
    keys = keys_of(blocks)
    ctx = context(req_id, keys, session)
    end(m, ctx, *begin(m, ctx, keys))
    return keys


def check_app(p, unfinished=0):
    """Every invariant of APP's state."""
    sessions = list(p.sessions.values())
    assert set(p.chunks) == set(p.group) == set(p.position)
    assert len(p.chunks) <= p.cache_capacity
    obsolete = {k for k, g in p.group.items() if g == "obsolete"}
    private = [k for s in sessions for k in s.private.values()]
    assert len(private) == len(set(private))
    assert len(private) + len(p.shared) + len(obsolete) == len(p.chunks)
    assert set(private) | set(p.shared) | obsolete == set(p.chunks)
    assert obsolete <= {k for _, k in p.obsolete}
    assert p.evictable <= set(p.chunks)
    for s in sessions:
        assert p.tail[s.row] == max(s.private, default=0)
        assert p.length[s.row] == len(s.keys)
        assert all(p.group[k] is s and p.position[k] == pos for pos, k in s.private.items())
    assert len(sessions) <= p.max_sessions
    assert len(sessions) + len(p.free_rows) == p.max_sessions
    assert len({s.row for s in sessions} | set(p.free_rows)) == p.max_sessions
    assert len(p.owner) <= sum(len(s.keys) for s in sessions)
    assert len(p.obsolete) <= 2 * p.cache_capacity + 1
    assert len(p.requests) == unfinished
    assert (p.shadow >= 0).all()
    assert (p.shadow.sum(axis=0) <= max(0, p.cache_capacity - 1)).all()
    assert not p.shadow[p.free_rows].any()
    assert (np.diff(p.kept, axis=1) <= 1e-12).all()    # so the tail is always a session's worst block


def random_run(policy, seed, capacity=40, steps=300, sessions=12, rewrite=False, ids=False, fail=0.05, check=None, clock=None):
    r = random.Random(seed)
    m = manager(capacity, policy)
    talks, live = {}, []

    def finish_one():
        ctx, loaded, stored = live.pop(r.randrange(len(live)))
        end(m, ctx, loaded, stored, success=r.random() >= fail)

    for i in range(steps):
        if clock is not None:
            clock[0] += r.expovariate(1)
        c = r.randrange(sessions)
        talk = talks.setdefault(c, ["sys0", "sys1"])
        if rewrite and r.random() < .1 and len(talk) > 4:
            del talk[r.randrange(2, len(talk)):]
        talk += [(c, r.random()) for _ in range(r.randrange(1, 4))]
        if len(talk) > 25:
            talks[c] = talk = ["sys0", "sys1", (c, r.random())]
        answer = [("answer", c, r.random()) for _ in range(r.randrange(3))]
        keys = keys_of(talk + answer)
        ctx = context(i, keys, str(c) if ids else None, prompt_chunks=len(talk))
        live.append((ctx, *begin(m, ctx, keys)))
        while live and (len(live) > 4 or r.random() < .5):
            finish_one()
        if check:
            check(m._policy, len(live))
        if r.random() < .5:    # the next prompt often contains the answer
            talk += answer
    while live:
        finish_one()
    if check:
        check(m._policy, 0)
    return m

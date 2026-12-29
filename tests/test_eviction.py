import copy

import numpy as np
import pytest
from helpers import CHUNK, STORE, begin, check_app, context, end, keys_of, manager, serve

from vllm.v1.kv_offload.base import LookupResult


def evict(m, n, protected=()):
    out = m._policy.evict(n, set(protected))
    return None if out is None else [k for k, _ in out]


def test_obsolete_first_and_deepest_first():
    m = manager(100)
    old = serve(m, 0, ["a1", "a2", "a3", "a4"], "a")
    serve(m, 1, ["b1", "b2"], "b")
    serve(m, 2, ["a1", "a2", "x"], "a")
    assert evict(m, 2) == [old[3], old[2]]
    check_app(m._policy)


def test_old_branch_comes_back():
    m = manager(100)
    old = serve(m, 0, ["a1", "a2", "a3", "a4"], "a")
    new = serve(m, 1, ["a1", "a2", "x"], "a")
    serve(m, 2, ["a1", "a2", "a3", "a4"], "a")
    assert evict(m, 1) == [new[2]]
    assert all(m._policy.group[k] is m._policy.sessions["a"] for k in old)


def test_tail_before_head():
    m = manager(100)
    keys = serve(m, 0, list(range(10)), "a")
    assert evict(m, 10) == keys[::-1]


def test_recency_model_takes_the_longest_idle_session():
    m = manager(100)
    a, b = serve(m, 0, ["a1", "a2"], "a"), serve(m, 1, ["b1", "b2"], "b")
    m._policy.model = 1
    assert evict(m, 3) == [a[1], a[0], b[1]]


def test_regular_returns_keep_the_session_that_is_due():
    """Round robin over three sessions: the one just served is needed last. LRU gets this wrong."""
    m = manager(100)
    talks = {s: [f"{s}0"] for s in "abc"}
    for i in range(12):
        s = "abc"[i % 3]
        talks[s].append((s, i))
        serve(m, i, talks[s], s)
    m._policy.model = 0
    assert evict(m, 1) == [keys_of(talks["c"])[-1]]
    m._policy.model = 1
    assert evict(m, 1) == [keys_of(talks["a"])[-1]]


def test_shared_system_prompt_goes_last():
    m = manager(100)
    system = ["s1", "s2", "s3"]
    a = serve(m, 0, system + ["a1", "a2", "a3", "a4"], "a")
    b = serve(m, 1, system + ["b1", "b2", "b3", "b4"], "b")
    out = evict(m, 11)
    assert set(out[:8]) == set(a[3:] + b[3:])
    assert out[8:] == a[2::-1]    # deepest first, so the shared prefix never has a hole


def test_answer_blocks_survive_when_the_next_prompt_has_them():
    m = manager(100)
    keys = keys_of(["a1", "a2", "answer1", "answer2"])
    ctx = context(0, keys, "a", prompt_chunks=2)
    end(m, ctx, *begin(m, ctx, keys))
    p = m._policy
    assert p.length[p.sessions["a"].row] == 2
    serve(m, 1, ["a1", "a2", "answer1", "other"], "a")
    assert p.group[keys[2]] is p.sessions["a"]
    assert p.group[keys[3]] == "obsolete"
    check_app(p)


@pytest.mark.parametrize("policy", ["app", "lhd", "rr", "rr_tier"])
def test_protected_and_busy_chunks_stay(policy):
    m = manager(100, policy)
    a = serve(m, 0, ["a1", "a2", "a3", "a4"], "a")
    keys = keys_of(["b1", "b2", "b3"])
    ctx = context(1, keys, "b")
    m.on_new_request(ctx)
    m.prepare_store(keys, ctx, trigger=STORE)    # still being written
    ctx2 = context(2, a, "a")
    m.on_new_request(ctx2)
    m.prepare_load(a[:1], ctx2)    # being read
    assert evict(m, 3, a[3:]) is None
    assert set(evict(m, 2, a[3:])) == {a[1], a[2]}
    assert m.lookup(a[0], ctx2) is LookupResult.HIT and m.lookup(a[3], ctx2) is LookupResult.HIT


@pytest.mark.parametrize("policy", ["app", "lhd", "rr", "rr_tier"])
def test_impossible_eviction_changes_nothing(policy):
    m = manager(100, policy)
    a = serve(m, 0, ["a1", "a2", "a3"], "a")
    serve(m, 1, ["b1", "b2"], "b")

    def state():
        return {k: v if not isinstance(v, np.ndarray) else v.tolist()
                for k, v in vars(m._policy).items() if isinstance(v, (int, float, np.ndarray, set)) or
                (isinstance(v, dict) and k in ("chunks", "position", "parent", "tails", "last_use", "shared"))}

    before = {k: copy.copy(v) for k, v in state().items()}
    assert evict(m, 4, a[:2]) is None
    assert evict(m, 0) == []
    assert state() == before


def test_retained_chunks_go_last():
    m = manager(100)
    a = serve(m, 0, ["a1", "a2"], "a")
    b = serve(m, 1, ["b1", "b2"], "b")
    for k in b:
        m._policy.chunks[k].lease_cnt = 1
    assert evict(m, 3) == [a[1], a[0], b[1]]


def test_forgotten_sessions(monkeypatch):
    from kv_eviction.app import APPCachePolicy
    monkeypatch.setattr(APPCachePolicy, "max_sessions", 3)
    m = manager(100)
    first = serve(m, 0, ["a1", "a2"], "a")
    late = keys_of(["b1", "b2"])
    ctx = context(1, late, "b")
    m.on_new_request(ctx)
    m.prepare_store(late[:1], ctx, trigger=STORE)
    for i in range(2, 6):
        serve(m, i, [("c", i)], f"c{i}")
    m.prepare_store(late[1:], ctx, trigger=STORE)    # its session is gone already
    m.complete_store(late, ctx, trigger=STORE)
    m.on_request_finished(ctx)
    check_app(m._policy)
    assert set(evict(m, 5)) == set(first + late + keys_of([("c", 2)]))


def test_reset():
    m = manager(4)
    serve(m, 0, list(range(4)), "a")
    m.reset_cache()
    check_app(m._policy)
    serve(m, 1, list(range(4)), "a")
    check_app(m._policy)


def test_prompt_shorter_than_a_chunk():
    m = manager(10)
    keys = keys_of(["answer1", "answer2"])
    ctx = context(0, keys, None, prompt_chunks=0)
    end(m, ctx, *begin(m, ctx, keys))
    assert m._policy.position == {keys[0]: 1, keys[1]: 2}
    assert CHUNK == 64
    check_app(m._policy)

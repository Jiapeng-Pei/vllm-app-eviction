import math

import numpy as np
import pytest
from helpers import begin, context, end, keys_of, manager, serve

from kv_eviction.app import E0, E1, E2, REQUESTS, SECONDS, Moments, common_prefix, retained_fractions, return_cost


@pytest.fixture
def timed(monkeypatch):
    from kv_eviction.app import APPCachePolicy
    now = [100.0]
    monkeypatch.setattr(APPCachePolicy, "clock", staticmethod(lambda: now[0]))
    return now


def row(m, sid):
    return m._policy.sessions[sid].row


def test_moments_eq8():
    m = Moments(2)
    m.add(1, np.array([10., 1.]))
    assert m.mean[1].tolist() == [10, 1] and m.var[1].tolist() == [0, 0]    # first sample
    m.add(1, np.array([20., 1.]))
    step = 1 / math.sqrt(2)
    assert m.mean[1, 0] == pytest.approx(10 + step * 10)
    assert m.var[1, 0] == pytest.approx((1 - step) * step * 100)    # uses the old mean
    assert m.mean[1, 1] == 1 and m.var[1, 1] == 0
    assert m.n.tolist() == [0, 2]


def test_retention_eq6():
    assert retained_fractions(16, 16).tolist() == [1] * 8
    assert retained_fractions(0, 16).tolist() == [0] * 8
    assert retained_fractions(7, 16).tolist() == [1, 1, 1, .5, 0, 0, 0, 0]
    # A length that is not a multiple of 8 has fractional edges: slices of 1.25, cut at 3.
    assert retained_fractions(3, 10) == pytest.approx([1, 1, .4, 0, 0, 0, 0, 0])
    # Shorter than 8: position 1 of 2 covers the first four slices.
    assert retained_fractions(1, 2).tolist() == [1] * 4 + [0] * 4


def test_return_cost_eq9():
    # Regular: cheap near the expected return, expensive just after a request.
    k = 100 / 101
    assert return_cost(10., 0., 10., 1.) == pytest.approx(1 + (1 - k) * 10)
    assert return_cost(10., 0., 0., 1.) == pytest.approx(1 + k * 10)
    assert return_cost(10., 0., 0., 1.) > return_cost(10., 0., 9., 1.)
    # Erratic: close to 1 + age.
    assert return_cost(10., 1e9, 7., 1.) == pytest.approx(8, abs=1e-3)
    assert return_cost(2., 0., 1., 1e-3) == pytest.approx(1.001, abs=1e-5)


def test_common_prefix():
    assert common_prefix([], [1]) == 0
    assert common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert common_prefix([1, 2], [1, 2, 3]) == 2


def test_statistics_follow_requests_and_clock(timed):
    m = manager(100)
    p = m._policy
    serve(m, 0, ["a1", "a2"], "a")
    assert p.gaps.n[row(m, "a")] == 0 and p.all_gaps.n[0] == 0
    timed[0] += 1
    serve(m, 1, ["b1"], "b")
    timed[0] += 2
    serve(m, 2, ["a1", "a2", "a3"], "a")
    a, b = row(m, "a"), row(m, "b")
    assert p.gaps.mean[a].tolist() == [2, 3] and p.gaps.n[a] == 1
    assert p.all_gaps.mean[0].tolist() == [2, 3]
    assert p.count[a] == 2 and p.count[b] == 1
    assert p.kept[a].tolist() == [1] * 8
    timed[0] += 5
    serve(m, 3, ["b1", "b2"], "b")
    step = 1 / math.sqrt(2)
    assert p.gaps.mean[b].tolist() == [2, 7]
    assert p.all_gaps.mean[0] == pytest.approx([2, 3 + step * 4])


def test_costs_without_samples(timed):
    m = manager(100)
    p = m._policy
    serve(m, 0, ["a1"], "a")
    timed[0] += 3
    serve(m, 1, ["b1"], "b")
    a, b = row(m, "a"), row(m, "b")
    # No gap at all yet: E0 expects requests / sessions = 1, E2 expects 1 s, both with variance 0.
    assert p._return_costs(E0)[[a, b]] == pytest.approx([return_cost(1., 0., 1., 1.), return_cost(1., 0., 0., 1.)])
    assert p._return_costs(E1)[[a, b]].tolist() == [2, 1]
    assert p._return_costs(E2)[[a, b]] == pytest.approx([return_cost(1., 0., 3., 1e-3), return_cost(1., 0., 0., 1e-3)])
    timed[0] += 1
    serve(m, 2, ["a1", "a2"], "a")    # b falls back to the gap of a: 2 requests, 4 s
    assert p._return_costs(E0)[b] == pytest.approx(return_cost(2., 0., 1., 1.))
    assert p._return_costs(E2)[b] == pytest.approx(return_cost(4., 0., 1., 1e-3))


def test_score_eq5_after_a_rewrite(timed):
    m = manager(100)
    p = m._policy
    serve(m, 0, [f"a{i}" for i in range(8)], "a")
    serve(m, 1, ["a0", "a1", "a2", "a3", "x", "y", "z", "w"], "a")    # first return: step 1
    a = row(m, "a")
    assert p.kept[a].tolist() == [1] * 4 + [0] * 4
    cost = p._return_costs(E1)[a]
    assert p._scores(E1, a, 4) == cost
    assert p._scores(E1, a, 5) == pytest.approx(3 * cost)    # floor 1 / (N + 1), N = 2
    serve(m, 2, ["a0", "a1", "a2", "a3", "x", "y", "z", "w", "v"], "a")    # append only: step 1 / sqrt(2)
    assert p.kept[a] == pytest.approx([1] * 4 + [1 / math.sqrt(2)] * 4)


def test_model_changes_after_completion_only():
    m = manager(20)
    p = m._policy
    assert p.model == E0
    p.shadow[:] = 0
    serve(m, 0, ["a1", "a2", "a3", "a4"], "a")
    a = row(m, "a")
    assert p.shadow[a].tolist() == [4, 4, 4]
    p.shadow[a] = [1, 2, 4]
    keys = keys_of(["a1", "a2", "a3", "b"])
    ctx = context(1, keys, "a")
    flight = begin(m, ctx, keys)
    assert p.requests["1"].hits.tolist() == [1, 2, 3]    # min(k, lcp), before the update
    assert p.model == E0
    end(m, ctx, *flight)
    assert p.feedback == pytest.approx(np.array([1, 2, 3]) / 20)    # (1 - 1/sqrt(2)) * 0 + h / K
    assert p.model == E2
    serve(m, 2, ["a1", "a2", "a3", "b"], "a")
    decay = 1 / math.sqrt(3)
    assert p.feedback == pytest.approx((1 - decay) * np.array([1, 2, 3]) / 20 + 4 / 20)


def test_ties_between_models_go_to_the_first():
    m = manager(20)
    for i in range(3):
        serve(m, i, ["a", "b", "c"][:i + 1], "s")
    assert m._policy.model == E0
    assert m._policy.now[REQUESTS] == 3 and m._policy.now[SECONDS] > 0

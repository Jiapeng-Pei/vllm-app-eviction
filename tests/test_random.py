"""Random workloads: rewrites, failed stores, interleaved requests, with and without session ids."""
import pytest
from helpers import check_app, random_run

from kv_eviction.app import APPCachePolicy


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("seeds", [range(i, i + 20) for i in range(0, 200, 20)], ids=str)
def test_app(seeds, ids, rewrite):
    for seed in seeds:
        random_run("app", seed, rewrite=rewrite, ids=ids, check=check_app)


@pytest.mark.parametrize("ids", [False, True])
def test_app_with_few_session_slots(monkeypatch, ids):
    monkeypatch.setattr(APPCachePolicy, "max_sessions", 5)
    for seed in range(50):
        random_run("app", seed, rewrite=True, ids=ids, check=check_app)


@pytest.mark.parametrize("policy", ["lhd", "rr", "rr_tier"])
@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("seeds", [range(i, i + 50) for i in range(0, 200, 50)], ids=str)
def test_baselines(policy, seeds, rewrite):
    def check(p, unfinished):
        assert len(p.chunks) <= p.cache_capacity
        assert set(p.parent) == set(p.last_use) == set(p.chunks)
        assert set(p.tails) == {k for k in p.chunks if not p.num_children.get(k)}

    for seed in seeds:
        random_run(policy, seed, rewrite=rewrite, check=check)

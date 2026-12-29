"""The shadow allocation against a slow version that follows the text, one block at a time."""
import pytest
from helpers import check_app, random_run

from kv_eviction import app


def slow_allocate(p, e, row, hit):
    cost, now = p._return_costs(e), p.at[:, 0]
    k = {s.row: int(p.shadow[s.row, e]) for s in p.sessions.values()}

    def score(r, pos):
        length = max(1, len(next(s for s in p.sessions.values() if s.row == r).keys))
        j = min(7, 8 * (pos - 1) // length)
        return cost[r] / max(p.kept[r, j], 1 / (p.count[r] + 1))

    k[row] = min(k[row], hit, int(p.length[row]))    # an older request can finish after a shorter prompt arrived
    while k[row] < p.length[row]:
        if sum(k.values()) == p.cache_capacity - 1:
            others = [r for r in k if r != row and k[r]]
            if not others:
                break
            worst = max(others, key=lambda r: (score(r, k[r]), -now[r]))
            if (score(worst, k[worst]), -now[worst]) < (score(row, k[row] + 1), -now[row]):
                break
            k[worst] -= 1
        k[row] += 1
    return k


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("ids", [False, True])
def test_matches_slow_version(monkeypatch, ids, rewrite):
    fast, compared, clock = app.APPCachePolicy._shadow_allocate, [0, 0], [0.0]

    def both(self, e, row, hit):
        expected = slow_allocate(self, e, row, hit)
        fast(self, e, row, hit)
        assert {r: int(self.shadow[r, e]) for r in expected} == expected
        compared[0] += 1
        compared[1] += self.shadow[:, e].sum() == self.cache_capacity - 1

    monkeypatch.setattr(app.APPCachePolicy, "_shadow_allocate", both)
    monkeypatch.setattr(app.APPCachePolicy, "clock", staticmethod(lambda: clock[0]))
    for seed in range(15):
        random_run("app", seed, steps=200, rewrite=rewrite, ids=ids, check=check_app, clock=clock)
    assert compared[0] >= 9000 and compared[1] > compared[0] / 2    # mostly with an exhausted budget

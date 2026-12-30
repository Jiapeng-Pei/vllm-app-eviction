"""Time spent inside the policy per request: python sim/overhead.py (writes results/replay/overhead.csv)

Conversations of 10 to 160 chunks return at random; together they need twice the pool.
"""
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger, make_offload_key    # noqa: E402
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager    # noqa: E402

from sim.replay import POLICIES    # noqa: E402

HOOKS = ["get", "insert", "remove", "on_store_miss", "on_request_access", "on_request_finished", "evict", "mark_evictable", "mark_non_evictable"]


def measure(policy, capacity, requests=1500):
    name, module = POLICIES[policy]
    m = CPUOffloadingManager(num_chunks=capacity, cache_policy=name, cache_policy_module_path=module)
    spent = [0.0]
    for hook in HOOKS:
        def timed(*args, _inner=getattr(m._policy, hook), **kwargs):
            start = time.perf_counter()
            out = _inner(*args, **kwargs)
            spent[0] += time.perf_counter() - start
            return out
        setattr(m._policy, hook, timed)
    rng, serial = random.Random(0), iter(range(10**9))
    talks = [[next(serial) for _ in range(rng.randrange(10, 100))] for _ in range(max(4, 2 * capacity // 80))]
    samples = []
    warmup = 3 * len(talks)
    for i in range(warmup + requests):
        c = rng.randrange(len(talks))
        talks[c] += [next(serial) for _ in range(rng.randrange(2, 6))]
        if len(talks[c]) > 160:
            talks[c] = [next(serial) for _ in range(10)]
        keys = [make_offload_key(b.to_bytes(32, "big"), 0) for b in talks[c]]
        ctx = ReqContext(req_id=str(i), num_prompt_tokens=len(keys) * 64, _offload_key_positions={k: (j + 1) * 64 for j, k in enumerate(keys)})
        spent[0] = 0.0
        m.on_new_request(ctx)
        n = 0
        while n < len(keys) and m.lookup(keys[n], ctx) is LookupResult.HIT:
            n += 1
        if n:
            m.prepare_load(keys[:n], ctx)
            m.complete_load(keys[:n], ctx)
        if n < len(keys):
            out = m.prepare_store(keys[n:], ctx, trigger=StoreTrigger.ON_COMPUTE)
            if out and out.keys_to_store:
                m.complete_store(out.keys_to_store, ctx, trigger=StoreTrigger.ON_COMPUTE)
        m.on_request_finished(ctx)
        if i >= warmup:
            samples.append(spent[0] * 1e3)
    samples.sort()
    return dict(policy=policy, capacity=capacity, conversations=len(talks), p50_ms=round(samples[len(samples) // 2], 3), p99_ms=round(samples[int(len(samples) * .99)], 3))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "results/replay/overhead.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, ["policy", "capacity", "conversations", "p50_ms", "p99_ms"], lineterminator="\n")
        writer.writeheader()
        for capacity in (256, 2048, 16384):
            for policy in ("lru", "arc", "rr", "lhd", "app"):
                row = measure(policy, capacity)
                writer.writerow(row)
                print(row, flush=True)


if __name__ == "__main__":
    main()

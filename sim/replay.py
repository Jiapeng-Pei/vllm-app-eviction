"""Replay recorded requests through vLLM's real CPUOffloadingManager. No GPU needed.

    python sim/replay.py                         # the recorded benchmark runs in results/replay/requests
    python sim/replay.py --mooncake DIR          # conversation_trace.jsonl and toolagent_trace.jsonl

Counts tokens, not time: how much of each prompt is on the GPU, comes back from the
CPU pool, or is computed again. Requests run one after another. The recorded runs have
no meaningful clock, so there one request takes one second for APP's wall-clock model.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import statistics
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm.v1.kv_offload.base import LookupResult, ReqContext, StoreTrigger, make_offload_key    # noqa: E402
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager    # noqa: E402

from kv_eviction.app import APPCachePolicy    # noqa: E402
from sim.oracle import OraclePolicy    # noqa: E402

POLICIES = {
    "none": None,
    "lru": ("lru", None),
    "arc": ("arc", None),
    "rr": ("RREvictCachePolicy", "kv_eviction.rr_evict"),
    "rr_tier": ("RREvictTierCachePolicy", "kv_eviction.rr_evict"),
    "lhd": ("LHDCachePolicy", "kv_eviction.lhd"),
    "app": ("APPCachePolicy", "kv_eviction.app"),
    "app_e0": ("APPE0CachePolicy", "kv_eviction.app"),
    "app_e1": ("APPE1CachePolicy", "kv_eviction.app"),
    "app_e2": ("APPE2CachePolicy", "kv_eviction.app"),
    "app_ids": ("APPCachePolicy", "kv_eviction.app"),    # with the client's session ids
    "oracle": ("OraclePolicy", "sim.oracle"),
}
FIELDS = ["trace", "cpu_tokens", "policy", "requests", "prompt_tokens", "gpu_hit", "cpu_hit", "computed_mean", "computed_p50", "computed_p90", "computed_p99"]
CLOCK = [0.0]


def load(path, limit=None):
    """[(keys, prompt tokens, session, time)], tokens per block"""
    mooncake = path.endswith("_trace.jsonl")
    requests = []
    with (open if mooncake else gzip.open)(path, "rt") as f:
        for i, line in enumerate(f):
            if i == limit:
                break
            r = json.loads(line)
            if mooncake:
                blocks, tokens, session, at = r["hash_ids"][:r["input_length"] // 512], r["input_length"], None, r["timestamp"] / 1e3
            else:
                blocks, tokens, session, at = r["blocks"], r["tokens"], r["session"], float(i)
            requests.append(([make_offload_key(b.to_bytes(32, "big"), 0) for b in blocks], tokens, session, at))
    return requests, 512 if mooncake else 64


def replay(requests, block, gpu_blocks, cpu_blocks, policy):
    """Per request: prompt tokens, tokens from the GPU, tokens from the CPU, tokens computed."""
    APPCachePolicy.clock = staticmethod(lambda: CLOCK[0])
    if policy == "oracle":
        OraclePolicy.prompts = [r[0] for r in requests]
        OraclePolicy.gpu_blocks = [row[1] // block for row in replay(requests, block, gpu_blocks, 0, "none")]
    m = None
    if POLICIES[policy]:
        name, module = POLICIES[policy]
        m = CPUOffloadingManager(num_chunks=cpu_blocks, cache_policy=name, cache_policy_module_path=module)
    gpu = OrderedDict()    # LRU, tails before heads, as vLLM frees them
    rows = []
    for i, (keys, tokens, session, at) in enumerate(requests):
        CLOCK[0] = at
        usable = keys[:(tokens - 1) // block]    # the last token is always computed
        g = 0
        while g < len(usable) and usable[g] in gpu:
            g += 1
        c = g
        if m:
            if policy == "oracle":
                m._policy.advance(i)
            ctx = ReqContext(req_id=str(i), num_prompt_tokens=tokens, session_id=session if policy == "app_ids" else None,
                             _offload_key_positions={k: (j + 1) * block for j, k in enumerate(keys)})
            m.on_new_request(ctx)
            while c < len(usable) and m.lookup(usable[c], ctx) is LookupResult.HIT:
                c += 1
            if c > g:
                m.prepare_load(usable[g:c], ctx)
                m.complete_load(usable[g:c], ctx)
            if c < len(keys):
                out = m.prepare_store(keys[c:], ctx, trigger=StoreTrigger.ON_COMPUTE)
                if out and out.keys_to_store:
                    m.complete_store(out.keys_to_store, ctx, trigger=StoreTrigger.ON_COMPUTE)
            m.on_request_finished(ctx)
        for k in reversed(keys):
            gpu[k] = None
            gpu.move_to_end(k)
        while len(gpu) > gpu_blocks:
            gpu.popitem(last=False)
        rows.append((tokens, g * block, (c - g) * block, tokens - c * block))
    return rows


def run(path, limit, gpu_tokens, cpu_tokens, policy):
    requests, block = load(path, limit)
    rows = replay(requests, block, gpu_tokens // block, cpu_tokens // block, policy)
    total, computed = sum(r[0] for r in rows), sorted(r[3] for r in rows)
    pick = lambda q: computed[int(len(computed) * q)]    # noqa: E731
    return dict(trace=os.path.basename(path).split(".")[0], cpu_tokens=cpu_tokens, policy=policy, requests=len(rows), prompt_tokens=total,
                gpu_hit=round(sum(r[1] for r in rows) / total, 5), cpu_hit=round(sum(r[2] for r in rows) / total, 5),
                computed_mean=round(statistics.mean(computed), 1), computed_p50=pick(.5), computed_p90=pick(.9), computed_p99=pick(.99))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mooncake", metavar="DIR")
    p.add_argument("--limit", type=int, default=4000, help="requests per Mooncake trace")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    p.add_argument("--out")
    args = p.parse_args()
    if args.mooncake:
        paths = [os.path.join(args.mooncake, f"{name}_trace.jsonl") for name in ("conversation", "toolagent")]
        gpu, sizes, limit = 1_000_000, [1_000_000, 2_000_000, 4_000_000, 8_000_000], args.limit
        policies = [x for x in args.policies if x != "app_ids"]    # these traces have no session ids
    else:
        paths = sorted(glob.glob(os.path.join(root, "results/replay/requests/*.jsonl.gz")))
        gpu, sizes, limit, policies = 24576, [32768, 49152, 65536, 98304], None, args.policies
    out = args.out or os.path.join(root, "results/replay", "mooncake.csv" if args.mooncake else "benchmark.csv")
    jobs = [(path, limit, gpu, size, policy) for policy in reversed(policies) for path in paths for size in sizes]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(run, *job) for job in jobs]):
            results.append(f.result())
    order = list(POLICIES)
    results.sort(key=lambda r: (r["trace"], r["cpu_tokens"], order.index(r["policy"])))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} runs, written to {out}")


if __name__ == "__main__":
    main()

"""Recompute the numbers in README.md from results/. Fails if one differs or is not covered.

    python bench/check_readme.py           # check
    python bench/check_readme.py --show    # print what the README should say
"""
import csv
import math
import os
import re
import statistics
import sys

import summarize

ROOT = summarize.ROOT
# Settings and names, not results
CONSTANTS = {"0.36.0", "4070", "12", "2", "24,576", "64", "4", "24", "72", "3", "3.10", "4,096", "32,768", "49,152", "65,536", "98,304", "16,384", "1.7B", "0.6B",
             "2018", "50422", "99th", "1M", "2M", "4M", "8M", "2612.16206", "2609.32278", "2609.28870", "2.0"}
SCENARIOS = [("Qwen3-1.7B", "default24", 32768), ("Qwen3-1.7B", "conv72", 32768), ("Qwen3-1.7B", "conv72", 49152), ("Qwen3-0.6B", "conv72", 32768),
             ("Qwen3-1.7B", "random72", 32768), ("Qwen3-1.7B", "random72", 49152)]


def table(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return list(csv.DictReader(f))


def span(values, form):
    low, high = form.format(min(values)), form.format(max(values))
    return low if low == high else f"{low} to {high}"


def expected():
    """name -> text that must be in the README"""
    gpu = {(r["model"], r["workload"], int(r["cpu_tokens"]), r["policy"]): r for r in table("gpu_summary.csv")}
    runs, replay, mooncake = table("gpu_runs.csv"), table("replay/benchmark.csv"), table("replay/mooncake.csv")

    def value(scenario, policy, column):
        return float(gpu[(*scenario, policy)][column])

    def cell(scenario, policy):
        if (*scenario, policy) not in gpu:
            return "not run"
        mid, low, high = (value(scenario, policy, "ttft_mean_vs_lru" + x) for x in ("", "_min", "_max"))
        return f"{mid:.2f} [{low:.2f}, {high:.2f}]"

    def replayed(workload, tokens, policy):
        return statistics.median(float(r["computed_mean"]) for r in replay
                                 if r["trace"].rsplit("-", 1)[0] == workload and int(r["cpu_tokens"]) == tokens and r["policy"] == policy)

    out = {}
    lines = ["| Model, load, CPU pool | Tokens computed per request, LRU → APP | APP | ARC | RR-Evict | LHD | No offload |", "|---|---|---|---|---|---|---|"]
    for s in SCENARIOS:
        tokens = " → ".join(f"{value(s, p, 'computed_per_request'):,.0f}" for p in ("lru", "app"))
        cells = " | ".join(cell(s, p) for p in ("app", "arc", "rr", "lhd", "none"))
        lines.append(f"| {s[0].split('-')[1]}, `{s[1]}`, {s[2]:,} | {tokens} | {cells} |")
    out["TABLE"] = "\n".join(lines)

    turns = [s for s in SCENARIOS if s[1] != "random72"]
    fewer = [100 * (1 - value(s, "app", "computed_per_request_vs_lru")) for s in turns]
    faster = [100 * (1 - value(s, "app", "ttft_mean_vs_lru")) for s in turns]
    out["fewer"] = f"APP recomputes {span(fewer, '{:.0f}%')} fewer prompt tokens than LRU, and mean time to first token is {span(faster, '{:.0f}%')} lower"
    assert not sum(int(r["failed"]) for r in runs)
    out["runs"] = f"All {len(runs)} runs finished"
    out["CLAIM_none"] = span([value(s, "none", "ttft_mean_vs_lru") for s in SCENARIOS if (*s, "none") in gpu], "{:.2f}")
    speeds = [float(r["load_gb_per_s"]) for r in runs if r["load_gb_per_s"]] + [float(r["store_gb_per_s"]) for r in runs if r["store_gb_per_s"]]
    out["speed"] = f"copies ran at about {statistics.median(speeds):.0f} GB/s"
    conv = ("Qwen3-1.7B", "conv72", 32768)
    out["CLAIM_prefill"] = f"{value(conv, 'lru', 'prefill_ms'):.0f} to {value(conv, 'app', 'prefill_ms'):.0f} ms"
    out["CLAIM_queue"] = f"{value(conv, 'app', 'queue_ms'):.0f} ms instead of {value(conv, 'lru', 'queue_ms'):.0f} ms"
    out["CLAIM_random"] = " and ".join(f"{value(s, 'app', 'ttft_mean_vs_lru'):.2f}" for s in SCENARIOS if s[1] == "random72")
    out["CLAIM_large"] = f"{replayed('conv72', 65536, 'app'):.0f} tokens per request and LRU {replayed('conv72', 65536, 'lru'):.0f}"
    equal = [replayed("conv72", 98304, p) for p in ("lru", "lhd", "app")]
    assert max(equal) < 1.01 * min(equal), equal
    default = ("Qwen3-1.7B", "default24", 32768)
    out["CLAIM_p99"] = "{:.2f} [{:.2f}, {:.2f}]".format(*(value(default, "app", "ttft_p99_vs_lru" + x) for x in ("", "_min", "_max")))
    overhead = {r["policy"]: float(r["p99_ms"]) for r in table("replay/overhead.csv") if r["capacity"] == "16384"}
    out["CLAIM_overhead"] = f"{overhead['app']:.1f} ms (LRU {overhead['lru']:.1f} ms)"
    gaps = [abs(replayed(k[1], k[2], k[3]) / float(r["computed_per_request"]) - 1) for k, r in gpu.items()]
    out["CLAIM_replay"] = f"{math.ceil(100 * max(gaps))}% of the GPU runs"
    for s in SCENARIOS:    # "as well as APP or better wherever both ran"
        if (*s, "lhd") in gpu:
            assert all(value(s, "lhd", c) <= value(s, "app", c) for c in ("ttft_mean_vs_lru", "computed_per_request_vs_lru"))

    hits = {(r["trace"], int(r["cpu_tokens"]), r["policy"]): 100 * float(r["cpu_hit"]) for r in mooncake}
    for trace in ("conversation_trace", "toolagent_trace"):    # "more from 1M or 2M, about the same or less from larger ones"
        for n in (1, 2, 4, 8):
            gain = hits[trace, n * 10**6, "app"] - hits[trace, n * 10**6, "lru"]
            assert gain > .5 if n < 4 else gain < .2, (trace, n, gain)
    lines = ["| Trace, policy | 1M tokens | 2M | 4M | 8M |", "|---|---|---|---|---|"]
    for trace in ("conversation", "toolagent"):
        for policy in ("lru", "app"):
            lines.append(f"| {trace}, {policy.upper()} | " + " | ".join(f"{hits[trace + '_trace', n * 10**6, policy]:.1f}%" for n in (1, 2, 4, 8)) + " |")
    out["MOONCAKE"] = "\n".join(lines)
    return out


def main():
    names = ("gpu_runs.csv", "gpu_summary.csv")
    before = [table(name) for name in names]
    summarize.main()
    errors = [f"{name} did not match results/gpu" for name, old in zip(names, before) if table(name) != old]
    want = expected()
    if "--show" in sys.argv:
        for name, text in want.items():
            print(f"\n{name}\n{text}")
    with open(os.path.join(ROOT, "README.md")) as f:
        rest = f.read()
    for name, text in want.items():
        if text not in rest:
            errors.append(f"not in the README: {name}: {text}")
        rest = rest.replace(text, " ")
    rest = re.sub(r"```.*?```|\]\([^)]*\)|`[^`]*`|^\d+\. ", " ", rest, flags=re.S | re.M)
    for number in re.findall(r"(?<![\w.])\d[\w.,]*(?<![.,])%?", rest):
        if number not in CONSTANTS:
            errors.append(f"not covered: {number}")
    print("\n".join(errors) or f"README.md matches results/ ({len(want)} statements)")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()

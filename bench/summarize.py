"""Summarize results/gpu: one row per run, then medians over seeds, each run relative to LRU at the same seed.

    python bench/summarize.py

Writes results/gpu_runs.csv and results/gpu_summary.csv.
"""
import csv
import glob
import gzip
import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["none", "lru", "arc", "rr", "lhd", "app"]
# Quantities compared with LRU as "this run / LRU run"
RELATIVE = ["ttft_mean", "ttft_p50", "ttft_p90", "ttft_p99", "tpot_mean", "requests_per_s", "computed_per_request", "ttft_same_requests"]
ABSOLUTE = ["ttft_mean", "ttft_p50", "ttft_p90", "ttft_p99", "tpot_mean", "requests_per_s", "gpu_share", "cpu_share", "computed_share", "computed_per_request",
            "preemptions", "requests", "queue_ms", "prefill_ms", "load_gb_per_s", "store_gb_per_s"]


def percentile(values, q):
    """Linear interpolation, as numpy does."""
    values = sorted(values)
    x = (len(values) - 1) * q
    low = int(x)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (x - low)


def metric(text, name, label=""):
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(name + "{") and label in line)


def read(path, name):
    with gzip.open(os.path.join(path, name), "rt") as f:
        return f.read()


def load(path):
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    stats = json.loads(read(path, "stats.json.gz"))
    before, after, log = read(path, "metrics_before.txt.gz"), read(path, "metrics_after.txt.gz"), read(path, "client.log.gz")

    def delta(name, label=""):
        return metric(after, name, label) - metric(before, name, label)

    def per_request_ms(name):
        return 1000 * delta(f"vllm:{name}_seconds_sum") / delta(f"vllm:{name}_seconds_count")

    def speed(kind):
        seconds = delta(f"vllm:kv_offload_{kind}_time_total")
        return delta(f"vllm:kv_offload_{kind}_bytes_total") / seconds / 1e9 if seconds else ""

    source = "vllm:prompt_tokens_by_source_total"
    prompt, computed = delta("vllm:prompt_tokens_total"), delta(source, 'source="local_compute"')
    ttft = [r["ttft_ms"] for r in stats]
    row = dict(model=meta["model"].split("/")[-1], workload=meta["workload"], cpu_tokens=meta["cpu_tokens"], policy=meta["policy"], seed=meta["seed"],
               requests=len(stats), failed=sum(map(int, re.findall(r"num_failures=(\d+)", log))), ttft_mean=statistics.mean(ttft),
               ttft_p50=percentile(ttft, .5), ttft_p90=percentile(ttft, .9), ttft_p99=percentile(ttft, .99), tpot_mean=statistics.mean(r["tpot_ms"] for r in stats),
               requests_per_s=len(stats) / float(re.search(r"runtime_sec = ([\d.]+)", log)[1]),
               gpu_share=delta(source, 'source="local_cache_hit"') / prompt, cpu_share=delta(source, 'source="external_kv_transfer"') / prompt,
               computed_share=computed / prompt, computed_per_request=computed / len(stats), preemptions=delta("vllm:num_preemptions_total"),
               evictions=delta("vllm:kv_offload_cpu_chunk_evictions_total"), free_gpu_mib=meta["gpu_after"]["free_mib"],
               queue_ms=per_request_ms("request_queue_time"), prefill_ms=per_request_ms("request_prefill_time"), load_gb_per_s=speed("load"), store_gb_per_s=speed("store"))
    return row, {(r["conversation_id"], r["input_num_turns"]): r["ttft_ms"] for r in stats}


def number(x):
    return x if isinstance(x, (str, int)) else float(f"{x:.5g}")


def write(name, rows):
    with open(os.path.join(ROOT, "results", name), "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: number(v) for k, v in row.items()} for row in rows)


def main():
    runs = [load(os.path.dirname(p)) for p in glob.glob(os.path.join(ROOT, "results/gpu/*/*/*/*/meta.json"))]
    runs.sort(key=lambda r: (r[0]["model"] != "Qwen3-1.7B", r[0]["workload"], r[0]["cpu_tokens"], ORDER.index(r[0]["policy"]), r[0]["seed"]))
    rows = [row for row, _ in runs]
    lru = {(r["model"], r["workload"], r["cpu_tokens"], r["seed"]): (r, by_request) for r, by_request in runs if r["policy"] == "lru"}
    for row, by_request in runs:
        base = lru.get((row["model"], row["workload"], row["cpu_tokens"], row["seed"]))
        same = base[1].keys() & by_request.keys() if base else ()
        row["same_requests"] = len(same)
        for name in RELATIVE:
            if not base:
                row[name + "_vs_lru"] = ""
            elif name == "ttft_same_requests":
                row[name + "_vs_lru"] = sum(by_request[k] for k in same) / sum(base[1][k] for k in same)
            else:
                row[name + "_vs_lru"] = row[name] / base[0][name]
    write("gpu_runs.csv", rows)

    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["workload"], row["cpu_tokens"], row["policy"]), []).append(row)
    summary = []
    for (model, workload, cpu_tokens, policy), group in groups.items():
        out = dict(model=model, workload=workload, cpu_tokens=cpu_tokens, policy=policy, seeds=len(group))
        for name in ABSOLUTE + [name + "_vs_lru" for name in RELATIVE]:
            values = [row[name] for row in group if row[name] != ""]
            for suffix, f in (("", statistics.median), ("_min", min), ("_max", max)):
                out[name + suffix] = f(values) if values else ""
        summary.append(out)
    write("gpu_summary.csv", summary)

    print(f"{len(rows)} runs")
    for row in rows:
        if row["failed"] or row["free_gpu_mib"] < 300:
            print("FLAG", row["model"], row["workload"], row["cpu_tokens"], row["policy"], row["seed"], "failed", row["failed"], "free MiB", row["free_gpu_mib"])
    for s in summary:
        rel = lambda name: f"{s[name + '_vs_lru']:.2f} [{s[name + '_vs_lru_min']:.2f}, {s[name + '_vs_lru_max']:.2f}]" if s[name + "_vs_lru"] != "" else "-"    # noqa: E731
        print(f"{s['model']} {s['workload']:9} {s['cpu_tokens']} {s['policy']:4} n={s['seeds']} req {s['requests']:.0f} gpu {s['gpu_share']:.3f} cpu {s['cpu_share']:.3f} "
              f"computed {s['computed_per_request']:6.0f} | TTFT mean {s['ttft_mean']:5.0f} p50 {s['ttft_p50']:5.0f} p99 {s['ttft_p99']:5.0f} | vs lru: mean {rel('ttft_mean')} "
              f"p50 {rel('ttft_p50')} same {rel('ttft_same_requests')} req/s {rel('requests_per_s')}")


if __name__ == "__main__":
    main()

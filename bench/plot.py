"""Draw results/gpu.png from results/gpu_summary.csv: each policy relative to LRU, median and range over seeds."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, SOFT, GRID, AXIS, ACCENT, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#8a8a8a"
POLICIES = [("none", "no offload"), ("arc", "ARC"), ("rr", "RR-Evict"), ("lhd", "LHD"), ("app", "APP")]
COLUMNS = [("computed_per_request", "Prompt tokens computed"), ("ttft_mean", "Mean time to first token")]


def main():
    with open(os.path.join(ROOT, "results/gpu_summary.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["ttft_mean_vs_lru"]]
    scenarios = list(dict.fromkeys((r["model"], r["workload"], r["cpu_tokens"]) for r in rows))
    data = {(r["model"], r["workload"], r["cpu_tokens"], r["policy"]): r for r in rows}
    shown = [[p for p in POLICIES if (*s, p[0]) in data] for s in scenarios]
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(9, .75 * len(scenarios) + .23 * sum(map(len, shown)) + .6), sharex="col", squeeze=False,
                             gridspec_kw=dict(height_ratios=[len(p) + .6 for p in shown], hspace=.55, wspace=.08))
    plt.rcParams["font.family"] = "DejaVu Sans"
    for i, (scenario, policies) in enumerate(zip(scenarios, shown)):
        for j, (metric, title) in enumerate(COLUMNS):
            ax = axes[i][j]
            for y, (policy, _) in enumerate(reversed(policies)):
                r = data[(*scenario, policy)]
                mid, low, high = (float(r[f"{metric}_vs_lru{x}"]) for x in ("", "_min", "_max"))
                color = ACCENT if policy == "app" else GRAY
                ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round", alpha=.45)
                ax.plot(mid, y, "o", color=color, ms=8, mec="white", mew=1.5)
                ax.annotate(f"{mid:.2f}", (high, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
            ax.axvline(1, color=INK, lw=1, zorder=0)
            ax.set_ylim(-.6, len(policies) - .4)
            ax.set_yticks(range(len(policies)), [name for _, name in reversed(policies)] if j == 0 else [])
            ax.tick_params(length=0, labelsize=9, colors=SOFT)
            ax.grid(axis="x", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            if j == 0:
                model, workload, tokens = scenario
                ax.set_title(f"{model}, {workload}, CPU pool of {int(tokens):,} tokens", loc="left", fontsize=9, color=INK)
            if i == len(scenarios) - 1:
                ax.set_xlabel(f"{title}, relative to LRU (lower is better)", fontsize=9, color=SOFT)
    for j in (0, 1):
        low, high = axes[0][j].get_xlim()
        axes[0][j].set_xlim(low, high + .06 * (high - low))
    fig.savefig(os.path.join(ROOT, "results/gpu.png"), dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()

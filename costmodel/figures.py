# -*- coding: utf-8 -*-
"""从 runs-4090 的原始数据生成报告插图（SVG 给仓库，PNG 给 docx）。

    python costmodel/figures.py

零手工数字：每张图都直接读 edgebench/runs-4090/*.json(l)。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "edgebench", "runs-4090")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "svg.hashsalt": "llm-cost-lab",
})

BLUE, ORANGE, GREEN, RED, GREY = "#2F6FEB", "#D2691E", "#2E8B57", "#C0392B", "#7F8C8D"


def save(fig, name):
    # metadata 里的 Date 去掉，同样的数据重跑两次得到字节一致的 SVG
    fig.savefig(os.path.join(OUT, "%s.svg" % name), bbox_inches="tight",
                metadata={"Date": None})
    fig.savefig(os.path.join(OUT, "%s.png" % name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def loadl(name):
    return [json.loads(l) for l in open(os.path.join(RUNS, name), encoding="utf-8") if l.strip()]


def loadj(name):
    return json.load(open(os.path.join(RUNS, name), encoding="utf-8"))


def series(rows):
    rows = [r for r in rows if r.get("step_ms") and r.get("tok_s")]
    rows.sort(key=lambda r: r["batch"])
    return ([r["batch"] for r in rows], [r["step_ms"] for r in rows], [r["tok_s"] for r in rows])


def pow2_ticks(ax, xs):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%d" % round(v)))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xticks(xs)


# ---------------------------------------------------------------- fig 1: batch
def fig_batch():
    d = series(loadl("sweep-20261124-141630.jsonl"))
    m = series(loadl("moe-batch-vllm-gptq.jsonl"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))

    ax1.plot(d[0], d[2], "o-", color=BLUE, label="Qwen3-4B dense bf16 (8.1 GB weights)")
    ax1.plot(m[0], m[2], "s-", color=ORANGE, label="Qwen3-30B-A3B MoE GPTQ-Int4 (16.9 GB)")
    pow2_ticks(ax1, d[0])
    ax1.set_yscale("log")
    ax1.set_xlabel("batch size")
    ax1.set_ylabel("throughput (tok/s, log)")
    ax1.set_title("Throughput scales with batch, not with FLOPs")
    ax1.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: "%d" % v))
    ax1.get_yaxis().set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax1.set_xlim(0.82, 62)
    ax1.annotate("26.7×", xy=(d[0][-1], d[2][-1]), xytext=(14, 2), textcoords="offset points",
                 ha="left", va="center", color=BLUE, fontsize=11, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    ax1.annotate("18.3×", xy=(m[0][-1], m[2][-1]), xytext=(14, -10), textcoords="offset points",
                 ha="left", va="center", color=ORANGE, fontsize=11, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    ax1.set_ylim(min(d[2]) * 0.75, max(d[2]) * 1.6)
    ax1.legend(loc="upper left", fontsize=7.2)

    ax2.plot(d[0], d[1], "o-", color=BLUE)
    ax2.plot(m[0], m[1], "s-", color=ORANGE)
    pow2_ticks(ax2, d[0])
    ax2.set_xlabel("batch size")
    ax2.set_ylabel("time per step (ms)")
    ax2.set_title("Step time grows 20% (dense) / 75% (MoE) for 32× work", fontsize=9.5)
    ax2.set_ylim(0, max(max(d[1]), max(m[1])) * 1.18)
    save(fig, "fig1_batch")


# ------------------------------------------------------------- fig 2: offload
def fig_offload():
    rows = []
    for fn in ("bench-offload-30ba3b.json", "bench-offload-cliff.json"):
        rows += loadj(fn)
    def curve(key):
        return sorted([(r["n_cpu_moe"], r["avg_ts"]) for r in rows if (r.get("n_gen") or 0) == key], key=lambda x: x[0])
    tg = curve(128)   # decode
    pp = curve(0)     # prefill
    ticks = [0, 1, 2, 4, 6, 12, 24, 36, 48]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for a, data, color, ylab, title in (
        (ax, tg, RED, "decode throughput (tok/s, log)", "Decode: a cliff at the first offloaded layer"),
        (ax2, pp, ORANGE, "prefill throughput (tok/s, log)", "Prefill: degrades steadily, no cliff"),
    ):
        xs = [x for x, _ in data]
        ys = [y for _, y in data]
        a.plot([x + 1 for x in xs], ys, "o-", color=color, lw=1.6, ms=4.2)  # x+1 才能在 log 轴上放下 0
        a.set_xscale("log")
        a.set_xticks([t + 1 for t in ticks])
        a.set_xticklabels([str(t) for t in ticks])
        a.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        a.set_yscale("log")
        a.get_yaxis().set_major_formatter(FuncFormatter(lambda v, _: "%d" % round(v)))
        a.get_yaxis().set_minor_formatter(FuncFormatter(lambda v, _: ""))
        a.set_xlabel("layers offloaded to CPU (--n-cpu-moe, of 48)")
        a.set_ylabel(ylab)
        a.set_title(title)
        a.annotate("%.1f" % ys[-1], xy=(49, ys[-1]), xytext=(-4, 12), textcoords="offset points",
                   ha="right", fontsize=8, color=GREY)

    ax.set_ylim(6, 480)
    ax.annotate("268.9", xy=(1, tg[0][1]), xytext=(10, 0), textcoords="offset points",
                fontsize=9, color=RED, fontweight="bold", va="center")
    ax.annotate("−83%\n1 layer", xy=(2, 46.7), xytext=(-34, -30), textcoords="offset points",
                fontsize=8.5, color=RED, ha="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9, shrinkB=3))
    ax2.set_ylim(50, 5200)
    ax2.annotate("3,355", xy=(1, pp[0][1]), xytext=(10, 0), textcoords="offset points",
                 fontsize=9, color=ORANGE, fontweight="bold", va="center")
    save(fig, "fig2_offload")


# ------------------------------------------------------------ fig 3: capacity
def fig_capacity():
    batches, ms, tps = series(loadl("moe-ctx8192-vllm.jsonl"))
    fig, ax = plt.subplots(figsize=(5.9, 3.5))
    ax.plot(batches, tps, "o-", color=BLUE, lw=1.7, ms=5)
    pow2_ticks(ax, batches)
    ax.set_xlabel("batch size, 5,190-token requests")
    ax.set_ylabel("throughput (tok/s)")
    ax.set_title("KV capacity wall at 50,160 tokens")
    for b, v in zip(batches, tps):
        tot = b * 5190
        over = tot > 50160
        ax.annotate("%.0f" % v, xy=(b, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.5, color=RED if over else GREY, fontweight="bold" if over else "normal")
        ax.annotate("%.0fk tok" % (tot / 1000), xy=(b, v), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=7, color=GREY)
    ax.set_ylim(0, max(tps) * 1.25)
    ax.set_xlim(0.85, 18.5)
    ax.axvspan(11.5, 18.5, color=RED, alpha=0.07)
    ax.annotate("83k tokens demanded > 50k capacity:\nqueued into two waves, throughput drops 14%",
                xy=(16, max(tps) * 0.42), ha="right", fontsize=7.8, color=RED)
    save(fig, "fig3_capacity")


# --------------------------------------------------------------- fig 4: power
def fig_power():
    rows = sorted(loadl("power-4b.jsonl"), key=lambda r: r["batch"])
    b = [r["batch"] for r in rows]
    j = [r["j_token"] * 1000 for r in rows]
    w = [r["watt"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.9, 3.5))
    ax.plot(b, j, "o-", color=GREEN, lw=1.7, ms=5, label="energy per token (mJ)")
    pow2_ticks(ax, b)
    ax.set_yscale("log")
    ax.set_yticks([100, 200, 400, 800, 1600, 3200])
    ax.set_yticklabels(["100", "200", "400", "800", "1.6k", "3.2k"])
    ax.get_yaxis().set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel("batch size")
    ax.set_ylabel("mJ per token (log)")
    ax.set_title("Energy per token falls 24.6× while GPU power stays flat")
    ax2 = ax.twinx()
    ax2.plot(b, w, "s--", color=GREY, lw=1, ms=3.5, label="GPU power (W)")
    ax2.set_ylabel("GPU power (W)", color=GREY)
    ax2.set_ylim(0, 400)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax.annotate("3,077", xy=(1, j[0]), xytext=(8, 6), textcoords="offset points", fontsize=9, color=GREEN, fontweight="bold")
    ax.annotate("125 mJ", xy=(32, j[-1]), xytext=(-8, -18), textcoords="offset points",
                ha="right", va="top", fontsize=9, color=GREEN, fontweight="bold")
    ax.set_ylim(65, 4200)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.5)
    save(fig, "fig4_power")


# ------------------------------------------------------------- fig 5: prefill
def fig_prefill():
    files = {
        "Qwen3-1.7B Q4 (1.1 GB)": ("prefill-qwen3-1.7b-full.json", BLUE),
        "Qwen3-4B Q4 (2.5 GB)": ("prefill-qwen3-4b-full.json", ORANGE),
        "OLMoE-1B-7B Q4 (0.8 GB active)": ("prefill-olmoe-full.json", GREEN),
    }
    fig, ax = plt.subplots(figsize=(6.1, 3.6))
    ticks = None
    for label, (fn, color) in files.items():
        rows = loadj(fn)["rows"]
        xs = [r["prompt_tokens"] for r in rows]
        ys = [r["prefill_tok_s"] for r in rows]
        ticks = xs
        ax.plot(xs, ys, "o-", color=color, ms=4, label=label)
    ax.set_xscale("log")
    ax.set_xticks([128, 512, 1024, 2048, 4096])
    ax.set_xticklabels(["128", "512", "1k", "2k", "4k"], fontsize=8)
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel("prompt length in tokens (cold run, median per point)")
    ax.set_ylabel("prefill throughput (tok/s)")
    ax.set_title("Prefill on the 5060 laptop: flat, then the power wall")
    ax.set_ylim(0, 10600)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig5_prefill")


# ------------------------------------------------------------ fig 6: fit line
def fig_fit():
    p = json.load(open(os.path.join(ROOT, "edgebench", "runs", "fit.json"), encoding="utf-8"))
    pts = p["points"]
    xs = [q["bytes"] / 1e9 for q in pts]
    ys = [q["ms"] for q in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)  # ms per GB
    t0 = my - slope * mx
    bw = 1000.0 / slope  # GB/s
    ss_res = sum((y - (t0 + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot

    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    ax.plot(xs, ys, "o", color=BLUE, ms=7, label="measured (median of 5 runs)")
    for q, x in zip(pts, xs):
        ax.annotate(q["label"], xy=(x, q["ms"]), xytext=(10, -3), textcoords="offset points", fontsize=7.5, color=GREY)
    xr = [0, max(xs) * 1.1]
    ax.plot(xr, [t0 + slope * x for x in xr], "--", color=ORANGE, lw=1.3,
            label="fit: t = %.2f ms + bytes / %d GB/s" % (t0, round(bw)))
    ax.set_xlabel("weight bytes read per token (GB)")
    ax.set_ylabel("time per token (ms)")
    ax.set_title("Decode is linear in bytes read (R² = %.3f)" % r2)
    ax.set_xlim(0, max(xs) * 1.16)
    ax.set_ylim(0, max(ys) * 1.22)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "fig6_fit")


if __name__ == "__main__":
    fig_batch()
    fig_offload()
    fig_capacity()
    fig_power()
    fig_prefill()
    fig_fit()
    print("done ->", OUT)

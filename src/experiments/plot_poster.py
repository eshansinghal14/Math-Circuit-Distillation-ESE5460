"""Poster figures for the tool-calling graph-distillation results (RTX 5090 runs, Nov 30 - Dec 1 2026).

Reads the run histories pulled to the laptop (results/toolcall_5090/, results/toolcall_lowdata/) and writes PNG
(300 dpi) + PDF to "CIS 6200 Poster/figures/":

  fig_data_efficiency  held-out / seen accuracy vs number of training prompts: KD curve (3 seeds) and graph KD at
                       100 and 300 prompts, with the KD-equivalent data size of each graph point.
  fig_scramble         300-step full-data runs: KD, graph KD, graph KD with a scrambled teacher graph.
  fig_dynamics         full data: held-out accuracy vs step, KD vs graph KD (600-step schedule, 3 seeds).
  fig_mechanism        100 prompts: held-out accuracy vs step; KD's training loss reaching ~0; the graph loss.

Accuracy per run = mean of the evals in the second half of training (a late-training average, less noisy than one
500-example eval). Colors: validated categorical slots 1-3 of the dataviz reference palette (all-pairs PASS).

    python src/experiments/plot_poster.py
"""

from __future__ import annotations

import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FULL = os.path.join(ROOT, "results", "toolcall_5090")
LOW = os.path.join(ROOT, "results", "toolcall_lowdata")
OUT = os.path.join(ROOT, "CIS 6200 Poster", "figures")

KD_C, GR_C, SCR_C = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
UNSEEN, SEEN = "accuracy_toolcall_ctx2_unseen", "accuracy"
# Scrambled-teacher seed 3 ran on an instance that was lost before its history was pulled; its final eval
# (seen 0.862 / held-out 0.656) was read from the run log on 2026-11-30.
SCR_S3_FINAL = {SEEN: 0.862, UNSEEN: 0.656}

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "lines.linewidth": 2.0,
})


def load(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    return list(json.load(open(path))["runs"].values())[0]


def run(base: str, name: str) -> dict | None:
    return load(os.path.join(base, name, f"{name}.json"))


def late(h: dict, key: str) -> float:
    """Mean of the evals in the second half of training (steps >= half the final step)."""
    steps, vals = h["accuracy_step"], h[key]
    half = steps[-1] / 2
    v = [x for s, x in zip(steps, vals) if s >= half and s > 0]
    return st.mean(v)


def save(fig, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))


# ── data efficiency ────────────────────────────────────────────────────────────
def data_efficiency() -> None:
    ns = [50, 100, 200, 300, 500, 1000, 2000, 5000]
    kd = {}
    for n in ns:
        runs = []
        for s in (1, 2, 3):
            if n == 5000:
                h = load(os.path.join(FULL, "c_kd1200", f"toolcall_ctx2-kd-st1200-s{s}",
                                      f"toolcall_ctx2-kd-st1200-s{s}.json"))
            else:
                h = run(os.path.join(LOW, f"toolcall_5090_n{n}"), f"toolcall_ctx2-kd-st1200-s{s}")
            if h and h["accuracy_step"][-1] == 1200:
                runs.append(h)
        if runs:
            kd[n] = runs
    graph = {}
    for n in (100, 300, 1000):
        runs = [run(os.path.join(LOW, f"toolcall_5090_n{n}"), f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}")
                for s in (1, 2, 3)]
        runs = [h for h in runs if h and h["accuracy_step"][-1] == 600]
        if runs:
            graph[n] = runs

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, key, title in ((axes[0], UNSEEN, "Held-out tools"), (axes[1], SEEN, "Seen tools")):
        xs = sorted(kd)
        means = [st.mean(late(h, key) for h in kd[n]) for n in xs]
        lo = [min(late(h, key) for h in kd[n]) for n in xs]
        hi = [max(late(h, key) for h in kd[n]) for n in xs]
        ax.fill_between(xs, lo, hi, color=KD_C, alpha=0.15, linewidth=0)
        ax.plot(xs, means, color=KD_C, marker="o", markersize=8, label="KD (3 seeds)")
        for n in sorted(graph):
            vals = [late(h, key) for h in graph[n]]
            m = st.mean(vals)
            ax.errorbar([n], [m], yerr=[[m - min(vals)], [max(vals) - m]], color=GR_C, marker="D",
                        markersize=10, capsize=5, linewidth=2, label="GRAD" if n == min(graph) else None,
                        zorder=5)
            # KD-equivalent data size: log-linear interpolation of the KD mean curve
            eq = None
            for (x0, y0), (x1, y1) in zip(zip(xs, means), zip(xs[1:], means[1:])):
                if y0 <= m <= y1 and y1 > y0:
                    eq = math.exp(math.log(x0) + (m - y0) / (y1 - y0) * (math.log(x1) - math.log(x0)))
                    break
            if eq is not None and eq > n:
                ax.annotate("", xy=(eq, m), xytext=(n, m),
                            arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5, linestyle="--"))
                ax.text(math.sqrt(n * eq), m + 0.028, f"≈{eq / n:.1f}× data", ha="center", va="bottom",
                        color=INK, fontsize=13, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("Training prompts")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Accuracy")
    axes[0].legend(loc="lower right", frameon=False)
    save(fig, "fig_data_efficiency")


# ── scrambled-teacher control ──────────────────────────────────────────────────
def scramble() -> None:
    arms = [("KD", KD_C, [run(FULL, f"toolcall_ctx2-kd-st300-s{s}") for s in (1, 2, 3)]),
            ("GRAD", GR_C, [run(FULL, f"toolcall_ctx2-pinfull-n100r-l3-st300-s{s}") for s in (1, 2, 3)]),
            ("Scrambled\nteacher graph", SCR_C,
             [run(FULL, f"toolcall_ctx2-pinfull-n100r-scr-l3-st300-s{s}") for s in (1, 2)] + [None])]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for i, (name, color, runs) in enumerate(arms):
        vals = [h[UNSEEN][-1] for h in runs if h]
        if name.startswith("Scrambled"):
            vals.append(SCR_S3_FINAL[UNSEEN])
        m = st.mean(vals)
        ax.bar(i, m, width=0.6, color=color, edgecolor=SURF, linewidth=2)
        ax.scatter([i] * len(vals), vals, color=INK, s=28, zorder=5)
        ax.text(i, max(vals + [m]) + 0.012, f"{m:.3f}", ha="center", va="bottom", color=INK, fontweight="bold")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("Held-out tool accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("All 5,000 prompts, 300 steps (dots: seeds)", loc="left", fontsize=14, color=INK2)
    save(fig, "fig_scramble")


def scramble_low() -> None:
    """Scrambled-teacher control at 100 prompts (600 steps): late-training mean per seed, finished runs only."""
    base = os.path.join(LOW, "toolcall_5090_n100")
    arms = [("KD", KD_C, "kd-st600"), ("GRAD", GR_C, "pinfull-n100r-l3-st600"),
            ("Scrambled\nteacher graph", SCR_C, "pinfull-n100r-scr-l3-st600")]
    vals_by_arm = []
    for _, _, kind in arms:
        hs = [run(base, f"toolcall_ctx2-{kind}-s{s}") for s in (1, 2, 3)]
        vals_by_arm.append([late(h, UNSEEN) for h in hs if h and h["accuracy_step"][-1] == 600])
    if not vals_by_arm[2]:
        print("scramble_low: no finished scrambled runs yet")
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for i, ((name, color, _), vals) in enumerate(zip(arms, vals_by_arm)):
        m = st.mean(vals)
        ax.bar(i, m, width=0.6, color=color, edgecolor=SURF, linewidth=2)
        ax.scatter([i] * len(vals), vals, color=INK, s=28, zorder=5)
        ax.text(i, max(vals + [m]) + 0.015, f"{m:.3f}", ha="center", va="bottom", color=INK, fontweight="bold")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Held-out tool accuracy")
    ax.grid(axis="x", visible=False)
    n = len(vals_by_arm[2])
    ax.set_title(f"100 prompts, 600 steps ({n} seed{'s' if n > 1 else ''}; dots: seeds)", loc="left", fontsize=14,
                 color=INK2)
    save(fig, "fig_scramble_n100")


def mean_curve(runs: list[dict], key: str) -> tuple[list[int], list[float]]:
    steps = runs[0]["accuracy_step"][1:]
    return steps, [st.mean(h[key][1 + i] for h in runs) for i in range(len(steps))]


# ── full-data dynamics ─────────────────────────────────────────────────────────
def dynamics() -> None:
    kd = [run(FULL, f"toolcall_ctx2-kd-st600-s{s}") for s in (1, 2, 3)]
    gr = [run(FULL, f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}") for s in (1, 2, 3)]
    kd, gr = [h for h in kd if h], [h for h in gr if h]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    curves = {}
    for runs, color, name in ((kd, KD_C, "KD"), (gr, GR_C, "GRAD")):
        x, y = mean_curve(runs, UNSEEN)
        curves[name] = (x, y)
        ax.plot(x, y, color=color, label=name)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Held-out tool accuracy")
    ax.set_title("All 5,000 prompts (mean of 3 seeds)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    # paired difference per seed, then mean +- range
    steps = gr[0]["accuracy_step"][1:]
    diffs = [[g[UNSEEN][1 + i] - k[UNSEEN][1 + i] for i in range(len(steps))] for g, k in zip(gr, kd)]
    mean_d = [st.mean(d[i] for d in diffs) for i in range(len(steps))]
    lo = [min(d[i] for d in diffs) for i in range(len(steps))]
    hi = [max(d[i] for d in diffs) for i in range(len(steps))]
    ax2.axhline(0, color=INK2, linewidth=1.2)
    ax2.fill_between(steps, lo, hi, color=GR_C, alpha=0.15, linewidth=0)
    ax2.plot(steps, mean_d, color=GR_C, marker="o", markersize=6)
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("GRAD − KD (held-out)")
    ax2.set_title("Gap: large early, small at the end", loc="left", fontweight="bold")
    save(fig, "fig_dynamics")


# ── mechanism at 100 prompts ───────────────────────────────────────────────────
def smooth(v: list[float], k: int = 15) -> list[float]:
    return [st.mean(v[max(0, i - k + 1): i + 1]) for i in range(len(v))]


def mechanism() -> None:
    base = os.path.join(LOW, "toolcall_5090_n100")
    kd = [run(base, f"toolcall_ctx2-kd-st600-s{s}") for s in (1, 2, 3)]
    gr = [run(base, f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}") for s in (1, 2, 3)]
    kd = [h for h in kd if h]
    gr = [h for h in gr if h and h["accuracy_step"][-1] == 600]
    if not kd or not gr:
        print("mechanism: missing runs")
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for runs, color, name in ((kd, KD_C, "KD"), (gr, GR_C, "GRAD")):
        x, y = mean_curve(runs, UNSEEN)
        ax.plot(x, y, color=color, marker="o", markersize=6, label=name)
    ax.set_title("Held-out accuracy", loc="left", fontweight="bold")
    ax.set_xlabel("Training step")
    ax.legend(loc="lower right", frameon=False)
    ax = axes[1]
    for runs, color, name in ((kd, KD_C, "KD run"), (gr, GR_C, "GRAD run")):
        n = min(len(h["step_kl_loss"]) for h in runs)
        y = smooth([st.mean(h["step_kl_loss"][i] for h in runs) for i in range(n)])
        ax.plot(range(1, n + 1), y, color=color, label=name)
    ax.set_yscale("log")
    ax.set_title("KD loss on the 100 prompts", loc="left", fontweight="bold")
    ax.set_xlabel("Training step")
    ax.legend(loc="upper right", frameon=False)
    ax = axes[2]
    n = min(len(h["step_graph_loss"]) for h in gr)
    y = smooth([st.mean(h["step_graph_loss"][i] for h in gr) for i in range(n)])
    ax.plot(range(1, n + 1), y, color=GR_C)
    ax.set_title("Graph loss (GRAD run)", loc="left", fontweight="bold")
    ax.set_xlabel("Training step")
    save(fig, "fig_mechanism")


if __name__ == "__main__":
    data_efficiency()
    scramble()
    scramble_low()
    dynamics()
    mechanism()

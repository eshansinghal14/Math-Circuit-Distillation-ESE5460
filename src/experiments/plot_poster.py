"""Poster figures for the tool-calling graph-distillation results (RTX 5090 runs, Nov 30 - Dec 1 2026).

Reads the run histories pulled to the laptop (results/toolcall_5090/, results/toolcall_lowdata/) and writes PNG
(300 dpi) + PDF to "CIS 6200 Project/poster/figures/":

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
OUT = os.path.join(ROOT, "CIS 6200 Project", "poster", "figures")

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
    ns = [25, 50, 100, 200, 300, 500, 1000, 2000, 5000]
    kd = {}
    for n in ns:
        runs = []
        for s in (1, 2, 3):
            if n == 5000:
                h = load(os.path.join(FULL, "c_kd1200", f"toolcall_ctx2-kd-st1200-s{s}",
                                      f"toolcall_ctx2-kd-st1200-s{s}.json"))
            else:
                h = run(os.path.join(LOW, f"toolcall_5090_n{n}"), f"toolcall_ctx2-kd-st1200-s{s}")
            if not (h and h["accuracy_step"][-1] == 1200) and n <= 50:
                # at 25-50 prompts KD has converged by 600 steps (50: 0.580 / 0.442 at 1,200 vs 0.581 / 0.437)
                h = run(os.path.join(LOW, f"toolcall_5090_n{n}"), f"toolcall_ctx2-kd-st600-s{s}")
            if h and h["accuracy_step"][-1] in (600, 1200):
                runs.append(h)
        if runs:
            kd[n] = runs
    graph, cka = {}, {}
    for n in (25, 50, 100, 300, 1000):
        runs = [run(os.path.join(LOW, f"toolcall_5090_n{n}"), f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}")
                for s in (1, 2, 3)]
        runs = [h for h in runs if h and h["accuracy_step"][-1] == 600]
        if runs:
            graph[n] = runs
    for n in (25, 50, 100, 300, 1000, 5000):
        d = os.path.join(LOW, "toolcall_5090_full" if n == 5000 else f"toolcall_5090_n{n}")
        runs = [run(d, f"toolcall_ctx2-cka-l10-st600-s{s}") for s in (1, 2, 3)]
        runs = [h for h in runs if h and h["accuracy_step"][-1] == 600]
        if runs:
            cka[n] = runs

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
    for ax, key, title in ((axes[0], UNSEEN, "Held-out tools"), (axes[1], SEEN, "Seen tools")):
        xs = sorted(kd)
        means = [st.mean(late(h, key) for h in kd[n]) for n in xs]
        lo = [min(late(h, key) for h in kd[n]) for n in xs]
        hi = [max(late(h, key) for h in kd[n]) for n in xs]
        ax.fill_between(xs, lo, hi, color=KD_C, alpha=0.15, linewidth=0)
        ax.plot(xs, means, color=KD_C, marker="o", markersize=8, label="KD (3 seeds)")
        for n in sorted(cka):
            vals = [late(h, key) for h in cka[n]]
            m = st.mean(vals)
            ax.errorbar([n * 0.86], [m], yerr=[[m - min(vals)], [max(vals) - m]], color=SCR_C, marker="s",
                        markersize=8, markerfacecolor=SURF, markeredgewidth=2, capsize=4, linewidth=1.5,
                        label="CKA (representation geometry)" if n == min(cka) else None, zorder=4)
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
                ax.text(n * 1.06, max(vals) + 0.012, f"{eq / n:.1f}×", ha="center", va="bottom",
                        color="#8a3512", fontsize=15, fontweight="bold", zorder=6)
        ax.set_xscale("log")
        ticks = [25, 50, 100, 300, 1000, 5000]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{n:,}" for n in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training prompts (log scale)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Accuracy")
    axes[0].legend(loc="upper left", frameon=False)
    for ax in axes:
        ax.text(0.98, 0.03, "N×: KD needs N× the prompts to match GRAD", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=12.5, color=INK2)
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
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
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
    ax.set_title("KD loss (train)", loc="left", fontweight="bold")
    ax.set_xlabel("Training step")
    ax.legend(loc="upper right", frameon=False)
    ax = axes[2]
    n = min(len(h["step_graph_loss"]) for h in gr)
    y = smooth([st.mean(h["step_graph_loss"][i] for h in gr) for i in range(n)])
    ax.plot(range(1, n + 1), y, color=GR_C)
    ax.set_title("Graph loss (GRAD)", loc="left", fontweight="bold")
    ax.set_xlabel("Training step")
    save(fig, "fig_mechanism")


# ── why the graph loss helps: KD runs out of gradient, the graph term does not ─
def why_graph() -> None:
    """Gradient dynamics logged in every GRAD run (--track-grad-metrics): pre-clip norms of the KD and graph gradients
    and their ratio. Left: the two norms at 100 prompts (3 seeds). Right: the graph term's share of each update,
    |g_graph|^2 / (|g_graph|^2 + |g_KD|^2) (the two are ~orthogonal, cos ~ 0), for every data size."""
    def ld(p):
        return list(json.load(open(p))["runs"].values())[0] if os.path.exists(p) else None
    runs = {}
    for n in (100, 300, 1000):
        for s in (1, 2, 3):
            k = f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}"
            h = ld(os.path.join(LOW, f"toolcall_5090_n{n}", k, f"{k}.json"))
            if h and h["accuracy_step"][-1] == 600:
                runs.setdefault(n, []).append(h)
    for s in (1, 2, 3):
        k = f"toolcall_ctx2-pinfull-n100r-l3-st600-s{s}"
        h = ld(os.path.join(FULL, k, f"{k}.json"))
        if h:
            runs.setdefault(5000, []).append(h)

    def mean_series(hs, key, fn=lambda v: v):
        n = min(len(h[key]) for h in hs)
        return [st.mean(fn(h[key][i]) for h in hs) for i in range(n)]

    kd_runs = {}
    for n in (100, 300, 1000, 5000):
        for s in (1, 2, 3):
            k = f"toolcall_ctx2-kd-st600-s{s}"
            h = ld(os.path.join(FULL if n == 5000 else os.path.join(LOW, f"toolcall_5090_n{n}"), k, f"{k}.json"))
            if h:
                kd_runs.setdefault(n, {})[s] = h

    def window(h, lo, hi):
        return st.mean(v for a, v in zip(h["accuracy_step"], h[UNSEEN]) if lo <= a <= hi)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 5.3))
    # left: in the same GRAD runs, the KD loss collapses (outputs memorized), the routing loss only halves
    hs = runs[100]
    for key, color, name in (("step_kl_loss", KD_C, "KD loss (outputs)"),
                             ("step_graph_loss", GR_C, "graph loss (routing)")):
        y = mean_series(hs, key)
        y0 = st.mean(y[:5])
        y = smooth([v / y0 for v in y], 9)
        a1.plot(range(1, len(y) + 1), y, color=color)
        a1.text(len(y) + 10, y[-1], name, color=INK, va="center", fontsize=13)
    a1.set_yscale("log")
    a1.set_xlim(0, 900)
    a1.set_xticks([0, 200, 400, 600])
    a1.set_xlabel("Training step")
    a1.set_ylabel("Training loss / its start")
    a1.set_title("100 prompts: outputs get memorized,\nthe routing target does not", loc="left", fontweight="bold")
    # right: GRAD's held-out lead over KD (same seed, same prompts) early and at the end of training
    ns = [n for n in (100, 300, 1000, 5000) if n in runs and n in kd_runs]
    for label, lo, hi, color in (("at step 100", 75, 125, "#f19a6a"), ("end of training", 300, 600, "#8a3512")):
        means = []
        for i, n in enumerate(ns):
            leads = []
            for h in runs[n]:
                s = int(h.get("config", {}).get("seed", 0)) if isinstance(h.get("config"), dict) else 0
                k = kd_runs[n].get(s) if s in kd_runs[n] else list(kd_runs[n].values())[len(leads) % len(kd_runs[n])]
                leads.append(window(h, lo, hi) - window(k, lo, hi))
            means.append(st.mean(leads))
            a2.scatter([n] * len(leads), leads, color=color, s=14, alpha=0.6, zorder=4)
        a2.plot(ns, means, color=color, marker="o", markersize=8, label=label, zorder=5)
    a2.axhline(0, color=INK2, linewidth=1.2)
    a2.set_xscale("log")
    a2.set_xticks(ns)
    a2.set_xticklabels([f"{n:,}" for n in ns])
    a2.minorticks_off()
    a2.set_xlabel("Training prompts (log scale)")
    a2.set_ylabel("GRAD − KD (held-out)")
    a2.set_title("An early lead at every size,\nkept only when data is scarce", loc="left", fontweight="bold")
    a2.legend(loc="upper right", frameon=False)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_why")


# ── what GRAD fixes: errors by lookups needed (50 prompts) ─────────────────────
def error_analysis(src_dir: str | None = None):
    """KD vs GRAD at 50 prompts, 3 seeds, seen + held-out test calls pooled (1,000 per model per seed): accuracy by
    the number of lookups a call needs, and the kinds of errors on two-hop calls. Reads eb_s{1,2,3}.json written by
    the scratchpad error_breakdown.py (keys "kd", "grad"; rows: split, hops, correct, error)."""
    import collections
    d = src_dir or os.path.join(LOW, "toolcall_5090_n50", "error_breakdown")
    runs = [json.load(open(os.path.join(d, f"eb_s{s}.json"))) for s in (1, 2, 3)
            if os.path.exists(os.path.join(d, f"eb_s{s}.json"))]
    if not runs:
        print("error_analysis: no data in", d)
        return None
    kinds = ["shortcut", "other person", "intermediate", "wrong tool"]
    acc = {m: {h: [] for h in (0, 1, 2)} for m in ("kd", "grad")}
    errs = {m: collections.defaultdict(list) for m in ("kd", "grad")}
    for r in runs:
        for m in ("kd", "grad"):
            for h in (0, 1, 2):
                rr = [x for x in r[m] if x["hops"] == h]
                acc[m][h].append(sum(x["correct"] for x in rr) / len(rr))
            two = [x for x in r[m] if x["hops"] == 2]
            for k in kinds:
                errs[m][k].append(100 * sum(1 for x in two if x["error"] == k) / len(two))
            errs[m]["other"].append(100 * sum(1 for x in two if not x["correct"] and x["error"] not in kinds)
                                    / len(two))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1, 1.2]})
    w = 0.36
    labels = {0: "none\n(in request)", 1: "1 lookup", 2: "2 lookups\n(via manager)"}
    for j, (m, c, name) in enumerate((("kd", KD_C, "KD"), ("grad", GR_C, "GRAD"))):
        for i, h in enumerate((0, 1, 2)):
            xi = i + (j - 0.5) * w
            a1.bar(xi, st.mean(acc[m][h]), width=w, color=c, edgecolor=SURF, linewidth=1.5,
                   label=name if i == 0 else None)
            a1.scatter([xi] * len(acc[m][h]), acc[m][h], color=INK, s=12, zorder=5)
            a1.text(xi, max(acc[m][h]) + 0.02, f"{st.mean(acc[m][h]):.2f}", ha="center", va="bottom", fontsize=12)
    a1.set_xticks(range(3)); a1.set_xticklabels([labels[h] for h in (0, 1, 2)])
    a1.set_ylim(0, 1.08); a1.set_ylabel("Accuracy"); a1.grid(axis="x", visible=False)
    a1.set_title("Accuracy by lookups needed", loc="left", fontweight="bold")
    a1.legend(loc="upper right", frameon=False)
    cats = kinds + ["other"]
    names = {"shortcut": "asker’s own fact\n(the shortcut)", "other person": "another person’s fact",
             "intermediate": "stopped at the manager", "wrong tool": "wrong tool", "other": "other"}
    hh = 0.38
    for j, (m, c, name) in enumerate((("kd", KD_C, "KD"), ("grad", GR_C, "GRAD"))):
        for i, k in enumerate(cats):
            yi = i + (j - 0.5) * hh
            v = st.mean(errs[m][k])
            a2.barh(yi, v, height=hh, color=c, edgecolor=SURF)
            a2.text(v + 0.6, yi, f"{v:.0f}", va="center", fontsize=12)
    a2.set_yticks(range(len(cats))); a2.set_yticklabels([names[k] for k in cats]); a2.invert_yaxis()
    a2.set_xlabel("Errors per 100 two-hop calls"); a2.grid(axis="y", visible=False)
    a2.set_title("Mistakes on two-hop calls", loc="left", fontweight="bold")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_errors")
    for m in ("kd", "grad"):
        print(m, "acc by hops", {h: round(st.mean(acc[m][h]), 3) for h in (0, 1, 2)},
              "two-hop errors /100", {k: round(st.mean(errs[m][k]), 1) for k in cats})
    return acc, errs


# ── method figures (drawn at print size for an 11-inch poster column; values illustrative) ──────────────────────
TOK = ["Mei", "Delhi", "Raj’s", "manager", "city:"]
TOK_C = ["#6250d6", "#008300", "#e87ba4", "#eda100", "#e34948"]   # palette slots 7, 6, 5, 4, 8 (1-3 = KD/GRAD/scr.)
OUT_C = "#2b2b2b"


def supergraph_schematic(width: float = 11.0, height: float = 5.95) -> None:
    """One transformer over five prompt tokens (3 layers: attention + MLP). MLP neurons are shaded in their token's
    colour by |gradient x activation|; each token's top neurons are ringed and bundled into a badge above the column
    (the token's supernode). The output node is late-layer neurons whose write matches the prediction; they can sit at
    any token (measured on the student: ~7% at the last token, 94% in the last third of the layers). Arrows run
    supernode to supernode, width = summed attribution."""
    import numpy as np
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    xs = [1.7, 3.3, 4.9, 6.5, 8.55]
    dy = 0.45                             # room for the legend row
    layer_y = [0.85 + dy, 1.85 + dy, 2.85 + dy]
    n_neur, r = 6, 0.085
    yb, rb = 4.3 + dy, 0.17
    xo = 9.45
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    rng = np.random.default_rng(7)
    score = rng.uniform(0.06, 0.42, size=(5, 3, n_neur))
    top = {0: [(1, 2), (2, 4)], 1: [(1, 1), (2, 3), (0, 5)], 2: [(0, 1), (1, 4)], 3: [(1, 2), (2, 0)],
           4: [(0, 3), (1, 1)]}
    outs = [(3, 2, 4), (4, 2, 1), (4, 2, 3)]
    for c, picks in top.items():
        for (l, k) in picks:
            score[c, l, k] = rng.uniform(0.85, 1.0)
    for (c, l, k) in outs:
        score[c, l, k] = rng.uniform(0.85, 1.0)

    def neuron_xy(c, l, k):
        return xs[c] - 0.55 + k * 0.22, layer_y[l] + 0.68

    for x in xs:
        ax.plot([x, x], [0.55 + dy, layer_y[2] + 0.92], color="#d3d2cc", lw=2.2, zorder=0)
    ax.text(7.52, 2.15 + dy, "…", ha="center", va="center", fontsize=26, color=INK2)
    for l, y in enumerate(layer_y):
        ax.text(0.05, y + 0.68, "layer " + ("L" if l == 2 else str(l + 1)), ha="left", va="center", fontsize=15,
                color=INK2)
        for c, x in enumerate(xs):
            ax.add_patch(FancyBboxPatch((x - 0.45, y), 0.9, 0.26, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc="#ecebe6", ec="#9a998f", lw=1, zorder=2))
            ax.text(x, y + 0.13, "attn", ha="center", va="center", fontsize=13, color=INK2, zorder=3)
            ax.add_patch(FancyBboxPatch((x - 0.7, y + 0.44), 1.4, 0.48,
                                        boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec="#9a998f",
                                        lw=1, zorder=2))
            if c > 0 and c != 4:
                ax.add_patch(FancyArrowPatch((xs[c - 1] + 0.47, y + 0.05), (x - 0.47, y + 0.2), arrowstyle="-|>",
                                             mutation_scale=9, color="#a8a79f", lw=1.1, zorder=1))
            for k in range(n_neur):
                nx, ny = neuron_xy(c, l, k)
                color = OUT_C if (c, l, k) in outs else TOK_C[c]
                ax.add_patch(Circle((nx, ny), r, fc=color, alpha=float(score[c, l, k]), ec="none", zorder=3))
                ax.add_patch(Circle((nx, ny), r, fc="none", ec="#bdbcb5", lw=0.6, zorder=3))
    ax.text(4.1, 0.7 + dy, "attention reads earlier tokens", ha="center", va="center", fontsize=13, color=INK2,
            style="italic", bbox=dict(fc="white", ec="none", pad=1))
    for c, picks in top.items():
        for (l, k) in picks:
            nx, ny = neuron_xy(c, l, k)
            ax.add_patch(Circle((nx, ny), r + 0.045, fc="none", ec=TOK_C[c], lw=2.2, zorder=4))
            ax.plot([nx, xs[c]], [ny + r + 0.045, yb - rb], color=TOK_C[c], lw=1.3, alpha=0.75, zorder=4.5)
        ax.add_patch(Circle((xs[c], yb), rb, fc=TOK_C[c], ec="white", lw=1.5, zorder=6))
    for (c, l, k) in outs:
        nx, ny = neuron_xy(c, l, k)
        ax.add_patch(Circle((nx, ny), r + 0.045, fc="none", ec=OUT_C, lw=2.4, zorder=4))
        ax.plot([nx, xo], [ny + r + 0.045, yb - rb], color=OUT_C, lw=1.3, alpha=0.75, zorder=4.5)
    ax.add_patch(Circle((xo, yb), rb, fc=OUT_C, ec="white", lw=1.5, zorder=6))
    for c, t in enumerate(TOK):
        ax.add_patch(FancyBboxPatch((xs[c] - 0.55, 0.1 + dy), 1.1, 0.4,
                                    boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=TOK_C[c], lw=2.2,
                                    zorder=2))
        ax.text(xs[c], 0.3 + dy, t, ha="center", va="center", fontsize=16, color=INK, zorder=3)
    px = xo + 0.42
    ax.add_patch(FancyBboxPatch((px, yb - 0.21), 1.0, 0.42, boxstyle="round,pad=0.02,rounding_size=0.08", fc=OUT_C,
                                ec=OUT_C, lw=2, zorder=2))
    ax.text(px + 0.5, yb, "Delhi", ha="center", va="center", fontsize=16, color="white", fontweight="bold")
    ax.text(px + 0.5, yb + 0.42, "prediction", ha="center", va="center", fontsize=14, color=INK2)
    ax.add_patch(FancyArrowPatch((xo + rb, yb), (px - 0.02, yb), arrowstyle="-|>", mutation_scale=12, color=OUT_C,
                                 lw=1.6, zorder=6))
    tt = {(0, 1): 1.6, (0, 2): 0.7, (0, 3): 1.1, (0, 4): 0.6, (1, 2): 0.8, (1, 3): 0.6, (1, 4): 1.4, (2, 3): 2.2,
          (2, 4): 0.9, (3, 4): 2.0}                    # illustrative weights, earlier token -> later token
    for (a, b), w in tt.items():
        h = 0.06 + 0.055 * (b - a)
        d = (xs[b] - rb) - (xs[a] + rb)
        ax.add_patch(FancyArrowPatch((xs[a] + rb, yb + 0.03), (xs[b] - rb, yb + 0.03),
                                     connectionstyle=f"arc3,rad={-2 * h / d:.4f}", arrowstyle="-|>",
                                     mutation_scale=8 + 2 * w, color=TOK_C[a], lw=w, alpha=0.6, zorder=5))
    for c, w, h in ((1, 4.6, 0.52), (0, 2.8, 0.6), (3, 1.7, 0.38), (2, 1.0, 0.45), (4, 2.2, 0.31)):
        d = (xo - rb) - (xs[c] + rb)
        ax.add_patch(FancyArrowPatch((xs[c] + rb, yb + 0.03), (xo - rb, yb + 0.03),
                                     connectionstyle=f"arc3,rad={-2 * h / d:.4f}", arrowstyle="-|>",
                                     mutation_scale=10 + 2 * w, color=TOK_C[c], lw=w, alpha=0.85, zorder=5))
    ax.text(5.4, 5.33 + dy, "supergraph: edges between all supernodes, earlier to later (width = summed attribution)",
            ha="center", va="center", fontsize=14, color=INK2, style="italic")
    # legend row
    x = 0.1
    items = (("fade", TOK_C[1], "neuron shade = |grad × act|"), ("ring", TOK_C[1], "top-100 neurons at a token"),
             ("badge", TOK_C[1], "supernode"), ("badge", OUT_C, "output node (late layers)"))
    for kind, fc, label in items:
        if kind == "fade":
            ax.add_patch(Circle((x + 0.08, 0.2), r, fc=fc, alpha=0.3, ec="none"))
            ax.add_patch(Circle((x + 0.32, 0.2), r, fc=fc, ec="none")); x += 0.5
        elif kind == "ring":
            ax.add_patch(Circle((x + 0.1, 0.2), r, fc=fc, ec="none"))
            ax.add_patch(Circle((x + 0.1, 0.2), r + 0.045, fc="none", ec=fc, lw=2.2)); x += 0.28
        else:
            ax.add_patch(Circle((x + 0.13, 0.2), rb * 0.85, fc=fc, ec="white", lw=1.2)); x += 0.33
        t = ax.text(x, 0.2, label, ha="left", va="center", fontsize=13, color=INK2)
        x += 0.093 * len(label) + 0.35
    save(fig, "fig_supergraph_schematic")


def pipeline_diagram(width: float = 11.0, height: float = 4.45) -> None:
    """GRAD at a glance: the prompt goes through a frozen teacher and the trained student; each gives a supergraph
    (token supernodes -> output node) and next-token probabilities. KL matches the outputs (KD, blue); lambda * JSD
    matches the supergraph rows (the graph term, orange)."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    GRAY_F, GRAY_E = "#ecebe6", "#9a998f"

    def arrow(p0, p1, color=INK2, lw=1.6, style="-|>"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=13, color=color, lw=lw, zorder=4))

    def rbox(x, y, w, h, fc, ec, lw=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=lw,
                                    zorder=2))

    yt, ys = 3.5, 0.95                                    # row centres: teacher, student
    rbox(0.05, 1.62, 1.7, 1.16, "#f6f5f1", GRAY_E)
    ax.text(0.9, 2.42, "prompt", ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.9, 2.0, "tools, context,\nrequest", ha="center", va="center", fontsize=12, color=INK2)
    for yc, name, sub in ((yt, "Teacher 1.5B", "frozen"), (ys, "Student 0.5B", "trained")):
        rbox(2.2, yc - 0.42, 1.65, 0.84, GRAY_F, GRAY_E)
        ax.text(3.03, yc + 0.12, name, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(3.03, yc - 0.2, sub, ha="center", va="center", fontsize=12, style="italic", color=INK2)
    arrow((1.75, 2.45), (2.2, yt - 0.1)); arrow((1.75, 1.95), (2.2, ys + 0.1))
    shares = {yt: [2.6, 4.4, 0.8, 1.6, 1.3], ys: [1.9] * 5}
    probs = {yt: [0.92, 0.05, 0.02], ys: [0.55, 0.2, 0.15]}
    bx = [4.6, 5.15, 5.7, 6.25, 6.8]
    xo = 8.1
    for yc in (yt, ys):
        rbox(4.25, yc - 0.55, 4.3, 1.1, "#fbfbf9", "#d3d2cc", lw=1)
        arrow((3.85, yc), (4.25, yc))
        for k, (x, w) in enumerate(zip(bx, shares[yc])):
            ax.add_patch(Circle((x, yc - 0.18), 0.13, fc=TOK_C[k], ec="white", lw=1.2, zorder=6))
            h = 0.26 + 0.055 * (4 - k)
            d = (xo - 0.13) - (x + 0.13)
            ax.add_patch(FancyArrowPatch((x + 0.13, yc - 0.15), (xo - 0.13, yc - 0.15),
                                         connectionstyle=f"arc3,rad={-2 * h / d:.4f}", arrowstyle="-|>",
                                         mutation_scale=8 + 2 * w, color=TOK_C[k], lw=w, alpha=0.85, zorder=5))
        ax.add_patch(Circle((xo, yc - 0.18), 0.13, fc=OUT_C, ec="white", lw=1.2, zorder=6))
        for a in range(5):                                # token -> token edges, forward only
            for b in range(a + 1, 5):
                w = (1.0 + 0.9 * ((a * 3 + b) % 3) / 2) if yc == yt else 1.0
                h = 0.04 + 0.04 * (b - a)
                d = (bx[b] - 0.13) - (bx[a] + 0.13)
                ax.add_patch(FancyArrowPatch((bx[a] + 0.13, yc - 0.15), (bx[b] - 0.13, yc - 0.15),
                                             connectionstyle=f"arc3,rad={-2 * h / d:.4f}", arrowstyle="-|>",
                                             mutation_scale=6 + 2 * w, color=TOK_C[a], lw=w, alpha=0.55, zorder=5))
        # next-token probabilities
        rbox(8.95, yc - 0.55, 2.0, 1.1, "#fbfbf9", "#d3d2cc", lw=1)
        arrow((xo + 0.14, yc - 0.18), (8.95, yc - 0.18), color=OUT_C, lw=1.4)
        for j, (tok, p) in enumerate(zip(("Delhi", "Madrid", "Quito"), probs[yc])):
            yy = yc + 0.3 - 0.3 * j
            ax.text(9.7, yy, tok, ha="right", va="center", fontsize=11, color=INK)
            ax.add_patch(Rectangle((9.76, yy - 0.09), 1.1 * p, 0.18, fc=OUT_C if j == 0 else "#b8b7b0", ec="none",
                                   zorder=5))
    ax.text(6.4, yt + 0.72, "teacher’s supergraph: the target", ha="center", va="center", fontsize=13,
            style="italic", color=INK2)
    ax.text(6.4, ys - 0.72, "student’s supergraph", ha="center", va="center", fontsize=13, style="italic",
            color=INK2)
    ax.text(9.95, yt + 0.72, "next-token probabilities", ha="center", va="center", fontsize=13, style="italic",
            color=INK2)
    # the two losses
    rbox(4.95, 1.9, 2.9, 0.65, "#fbe3d6", GR_C, lw=2)
    ax.text(6.4, 2.33, "λ · JSD", ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(6.4, 2.04, "routing shares (supergraph rows)", ha="center", va="center", fontsize=11, style="italic",
            color=INK)
    arrow((6.4, yt - 0.55), (6.4, 2.55), color=GR_C, lw=2.2); arrow((6.4, ys + 0.55), (6.4, 1.9), color=GR_C, lw=2.2)
    ax.text(8.45, 2.22, "+", ha="center", va="center", fontsize=22, fontweight="bold", color=INK)
    rbox(9.05, 1.9, 1.8, 0.65, "#dbe8f8", KD_C, lw=2)
    ax.text(9.95, 2.33, "KL (KD)", ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
    ax.text(9.95, 2.04, "match outputs", ha="center", va="center", fontsize=11, style="italic", color=INK)
    arrow((9.95, yt - 0.55), (9.95, 2.55), color=KD_C, lw=2.2); arrow((9.95, ys + 0.55), (9.95, 1.9), color=KD_C, lw=2.2)
    save(fig, "fig_pipeline")


def routing_example(width: float = 11.0) -> None:
    """One cached teacher decision graph drawn on its prompt: each token shaded by its share of the routing into the
    predicting (last-token) node, the facts the answer is looked up from underlined. Data:
    results/graph_diag/toolcall_routing_example.json (scratchpad routing_examples.py, from the teacher-target cache)."""
    import re
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from experiments.toolcall_routing_content import spans
    from matplotlib.colors import to_rgb
    d = json.load(open(os.path.join(ROOT, "results", "graph_diag", "toolcall_routing_example.json")))
    prompt = d["prompt"]
    sp = spans(prompt)
    chain = [(s, t) for i, (_, s, t) in enumerate(sp["facts"]) if i in d["chain"]]
    start = prompt.index("Context:")
    toks = [t for t in d["tokens"] if t["start"] >= start]
    vmax = 0.04
    base, hot = to_rgb(SURF), to_rgb(GR_C)
    fs, lh, x0 = 14.5, 0.36, 0.12
    fig = plt.figure(figsize=(width, 4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    r = fig.canvas.get_renderer()
    sp_w = ax.text(0, 0, "a a", fontsize=fs).get_window_extent(r).width - ax.text(0, 0, "aa", fontsize=fs).get_window_extent(r).width
    for t in list(ax.texts):
        t.remove()
    sp_w /= fig.dpi

    def width_of(s):
        t = ax.text(0, 0, s, fontsize=fs)
        w = t.get_window_extent(r).width / fig.dpi
        t.remove()
        return w

    # lay out once to get the height
    placed, x, y = [], x0, 0.35
    for t in toks:
        txt = t["text"]
        nl = "\n" in txt
        core = txt.replace("\n", "").strip()
        if txt.replace("\n", "").startswith(" "):
            x += sp_w
        if core:
            w = width_of(core)
            if x + w > width - 0.15 and not re.fullmatch(r"[.,:;)]+", core):  # punctuation stays on its line
                x, y = x0, y + lh
            mid = (t["start"] + t["end"]) / 2
            placed.append((x, y, w, core, t["share"], any(s <= mid < e for s, e in chain)))
            x += w
        if nl:
            x, y = x0, y + lh * 1.3
    pred = f"→ {d['value']}"
    pw = width_of(pred)
    if x + sp_w + pw + 0.2 > width - 0.15:
        x, y = x0, y + lh
    height = y + 0.75
    fig.set_size_inches(width, height)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    for x, y, w, core, share, in_chain in placed:
        a = min(1.0, share / vmax) ** 0.8
        col = tuple(b + (h - b) * a for b, h in zip(base, hot))
        ax.add_patch(plt.Rectangle((x - 0.015, y - lh * 0.43), w + 0.03, lh * 0.84, color=col, lw=0, zorder=1))
        ax.text(x, y, core, fontsize=fs, va="center", ha="left", color=INK, zorder=3)
        if in_chain:
            ax.plot([x - 0.015, x + w + 0.015], [y + lh * 0.47] * 2, color="#8a3512", lw=3.2, solid_capstyle="butt",
                    zorder=2)
    px = x + sp_w + 0.16
    ax.text(px, y, pred, fontsize=fs, va="center", ha="left", color=SURF, fontweight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.25", fc="#2b2b2b", ec="none"))
    # colour key
    kx, ky = width - 3.6, height - 0.22
    for i in range(40):
        a = (i / 39) ** 0.8
        ax.add_patch(plt.Rectangle((kx + 1.6 * i / 40, ky - 0.08), 1.6 / 40 + 0.002, 0.16,
                                   color=tuple(b + (h - b) * a for b, h in zip(base, hot)), lw=0))
    ax.text(kx - 0.08, ky, "routing share  0", fontsize=12, va="center", ha="right", color=INK2)
    ax.text(kx + 1.68, ky, f"≥{vmax:.0%}", fontsize=12, va="center", ha="left", color=INK2)
    ax.plot([x0, x0 + 0.45], [ky] * 2, color="#8a3512", lw=3.2)
    ax.text(x0 + 0.55, ky, "facts the answer is looked up from", fontsize=12, va="center", ha="left", color=INK2)
    save(fig, "fig_routing_example")


if __name__ == "__main__":
    pipeline_diagram()
    supergraph_schematic()
    data_efficiency()
    scramble()
    scramble_low()
    dynamics()
    mechanism()

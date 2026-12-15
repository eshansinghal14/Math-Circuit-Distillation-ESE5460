"""Figures for the CIS 6200 final report (CLUTRR results, Dec 9-11 2026).

Reads the run histories pulled to results/clutrr/ and writes PDF + PNG to "CIS 6200 Project/report/figures/":

  fig_method      schematic of GRAD on a CLUTRR story (illustrative routing weights, not measured).
  fig_results     (a, b) per-seed test accuracy of the fine-tuned student, KD, KD + MCD and KD + GRAD for the Qwen
                  and Llama pairs; (c) accuracy against the number of training stories, KD and GRAD.
  fig_dynamics    (a) validation accuracy against step; (b) training KD loss against step; (c) accuracy against
                  GPU minutes per run for the GRAD variants and KD.

Accuracy = the last evaluation (step 600) on the first 500 test stories, which every run scores; the six-seed
full-test numbers are in docs/RESEARCH_NOTES.md 4.11. Colors: categorical slots 1-3 of the dataviz reference palette
(validated for the poster), neutral grey for the fine-tuned student and the scrambled control.

    python src/experiments/plot_report.py
"""

from __future__ import annotations

import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
QW = os.path.join(ROOT, "results", "clutrr", "clutrr_5090_v1r")
LL = os.path.join(ROOT, "results", "clutrr", "clutrr_llama_v1")
OUT = os.path.join(ROOT, "CIS 6200 Project", "report", "figures")

KD_C, GR_C, MCD_C = "#2a78d6", "#eb6834", "#1baf7a"
SFT_C, SCR_C = "#9a998f", "#52514e"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "lines.linewidth": 1.4, "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def run(base: str, name: str) -> dict:
    with open(os.path.join(base, name, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def final(base: str, tag: str, seed: int, n: int = 100, key: str = "accuracy") -> float:
    return run(base, f"clutrr-{tag}-n{n}-st600-s{seed}")[key][-1]


def start(base: str, tag: str, seed: int, n: int = 100) -> float:
    return run(base, f"clutrr-{tag}-n{n}-st600-s{seed}")["accuracy"][0]


def save(fig, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


# ─────────────────────────────────────────────────────────────────────────────
# Method schematic
# ─────────────────────────────────────────────────────────────────────────────

_YS = 1.0   # y units per x unit in the method axes; circles are drawn as ellipses that look round


def _dot(xy, r, **kw):
    return Ellipse(xy, 2 * r, 2 * r * _YS, **kw)


def _expansion(ax, width: float, h: float) -> None:
    """How nodes are built: at each token, every MLP neuron of every layer is scored by |gradient x activation| on the
    teacher's prediction; the 100 highest become that token's supernode. The output node takes last-token neurons whose
    direct logit effect matches the teacher's next-token distribution."""
    import numpy as np
    rng = np.random.default_rng(3)
    ax.set_xlim(0, width)
    ax.set_ylim(0, h)
    ax.axis("off")
    cols = [("[Amy]", 0.95, "#7aa7de", {(2, 4), (1, 1)}), ("son", 1.85, "#7aa7de", {(2, 2), (0, 5)}),
            ("[Glen]", 2.75, "#7aa7de", {(1, 3), (2, 0)}), ("Answer:", 3.95, GR_C, {(1, 1), (0, 4)})]
    out_members = {(2, 1), (2, 4)}          # output-node neurons: last token only
    layer_y = [0.22, 0.42, 0.62]
    for name, y in zip(("layer 1", "layer 2", "layer L"), layer_y):
        ax.text(0.08, y, name, ha="left", va="center", fontsize=6.0, color=INK2)
    ax.text(3.35, 0.42, "…", ha="center", va="center", fontsize=9, color=INK2)
    y_top = 0.82
    for tok, x, c, ring in cols:
        ax.text(x, 0.06, tok, ha="center", va="center", fontsize=6.3, color=INK)
        ax.add_patch(Ellipse((x, y_top), 0.12, 0.12, fc=c, ec="white", lw=0.8, zorder=6))
        for li, y in enumerate(layer_y):
            ax.add_patch(FancyBboxPatch((x - 0.33, y - 0.065), 0.66, 0.13, boxstyle="round,pad=0.0,rounding_size=0.03",
                                        fc="white", ec="#a3a29a", lw=0.5, zorder=2))
            for k in range(6):
                xx = x - 0.25 + 0.1 * k
                is_out = tok == "Answer:" and (li, k) in out_members
                a = 0.95 if ((li, k) in ring or is_out) else float(rng.uniform(0.12, 0.6))
                ax.add_patch(Ellipse((xx, y), 0.06, 0.06, fc=INK if is_out else c, alpha=a, ec="none", zorder=3))
                if (li, k) in ring or is_out:
                    rc = INK if is_out else c
                    ax.add_patch(Ellipse((xx, y), 0.085, 0.085, fc="none", ec=rc, lw=0.9, zorder=4))
                    tx, ty = (4.55, y_top) if is_out else (x, y_top)
                    ax.plot([xx, tx], [y + 0.045, ty - 0.06], color=rc, lw=0.55, alpha=0.8, zorder=1)
    ax.add_patch(Ellipse((4.55, y_top), 0.13, 0.13, fc=INK, ec="white", lw=0.8, zorder=6))
    ax.text(4.55, 0.06, "output node", ha="center", va="center", fontsize=6.0, color=INK2)
    for j, line in enumerate(("supernode: a token's", "$k$ MLP neurons (all", "layers) with the largest", "|grad × act|;",
                              "output node: last-token", "neurons whose logit", "effect best matches the", "teacher's next token")):
        ax.text(4.76, 0.86 - 0.1 * j, line, ha="left", va="center", fontsize=5.5, color=INK2)
    ax.text(0.04, 0.9, "(a)", ha="left", va="center", fontsize=7, weight="bold", color=INK)


def method(width: float = 5.5, height: float = 1.7) -> None:
    """Story tokens -> one supernode per token (top-100 MLP neurons by |grad x act|) plus an output node. Three kinds of
    rows are scored: the decision token's row (into the last position), the output node's row, and the rows of the
    content tokens the teacher's decision row reads most (source rows). Filler sources are masked. Teacher and student
    rows are compared with JSD; KD compares the next-token distributions."""
    h_exp = 0.95
    total = height + h_exp
    fig = plt.figure(figsize=(width, total))
    _expansion(fig.add_axes([0, height / total, 1, h_exp / total]), width, h_exp)
    ax = fig.add_axes([0, 0, 1, height / total])
    ax.set_xlim(0, width)
    ax.set_ylim(0.3, 2.3)   # layout drawn in a 2.3-unit frame, squeezed to the figure height
    global _YS
    _YS = 2.0 / height
    ax.axis("off")
    toks = ["[Ann]", "'s", "daughter", "[Amy]", "Her", "son", "[Glen]", "Question:", "[Glen]", "of",
            "[Ann]", "Answer:"]
    filler = {1, 4, 7, 9}
    xs = [0.3 + 0.322 * i for i in range(len(toks))]
    dec = len(toks) - 1
    src = 6                      # a source row: the story's [Glen], which reads 'son' and [Amy]
    # illustrative shares of the decision row (teacher / student) over the content sources
    t_share = {0: 0.9, 2: 2.6, 3: 1.4, 5: 2.8, 6: 1.6, 8: 1.0, 10: 1.3}
    s_share = {0: 1.6, 2: 0.9, 3: 0.8, 5: 1.0, 6: 1.1, 8: 2.2, 10: 2.4}
    row_y = {"T": 1.72, "S": 0.82}
    xo = xs[-1] + 0.4
    for who, yb in row_y.items():
        shares = t_share if who == "T" else s_share
        label = "teacher (frozen)" if who == "T" else "student (trained)"
        ax.text(0.04, yb + 0.33, label, ha="left", va="center", fontsize=7.5, style="italic", color=INK2)
        for i, x in enumerate(xs):
            fc = "#d9d8d2" if i in filler else (GR_C if i == dec else "#7aa7de")
            ax.add_patch(_dot((x, yb), 0.075, fc=fc, ec="white", lw=0.8, zorder=6))
        ax.add_patch(_dot((xo, yb), 0.085, fc=INK, ec="white", lw=0.8, zorder=6))
        # decision row: content sources -> the last position
        for i, w in shares.items():
            d = (xs[dec] - 0.08) - (xs[i] + 0.08)
            h = min(0.06 + 0.02 * (dec - i), 0.26)
            ax.add_patch(FancyArrowPatch((xs[i] + 0.06, yb + 0.05), (xs[dec] - 0.06, yb + 0.05),
                                         connectionstyle=f"arc3,rad={-2 * h / d:.4f}", arrowstyle="-|>",
                                         mutation_scale=5 + w, color=GR_C, lw=0.45 * w, alpha=0.85, zorder=5))
        # a source row: [Glen] (story) reads 'son' and [Amy]
        for i, w in ((5, 1.6 if who == "T" else 0.7), (3, 1.2 if who == "T" else 0.6)):
            d = xs[src] - xs[i]
            ax.add_patch(FancyArrowPatch((xs[i] + 0.06, yb - 0.05), (xs[src] - 0.06, yb - 0.05),
                                         connectionstyle=f"arc3,rad={0.5 * 0.1 / d * 4:.4f}", arrowstyle="-|>",
                                         mutation_scale=5 + w, color="#7aa7de", lw=0.5 * w, alpha=0.95, zorder=5))
        # masked filler edges (drawn faint, not scored)
        for i in filler:
            ax.add_patch(FancyArrowPatch((xs[i] + 0.06, yb + 0.05), (xs[dec] - 0.06, yb + 0.05),
                                         connectionstyle=f"arc3,rad={-2 * min(0.05 + 0.018 * (dec - i), 0.23) / (xs[dec] - xs[i]):.4f}",
                                         arrowstyle="-", color="#c9c8c1", lw=0.5, ls=(0, (2, 2)), zorder=4))
        ax.add_patch(FancyArrowPatch((xs[dec] + 0.08, yb), (xo - 0.09, yb), arrowstyle="-|>", mutation_scale=6,
                                     color=INK, lw=0.8, zorder=5))
    # tokens
    for i, (x, t) in enumerate(zip(xs, toks)):
        ax.text(x, 0.47, t, ha="center", va="center", fontsize=6.0, color=INK2 if i in filler else INK,
                rotation=0, style="italic" if i in filler else "normal")
    ax.text(xo, 0.45, "output\nnode", ha="center", va="center", fontsize=6.2, color=INK2)
    # JSD bracket between the two decision rows
    xm = (xs[3] + xs[10]) / 2
    ax.add_patch(FancyBboxPatch((xm - 0.95, 1.2), 1.9, 0.25, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc="#fbe3d6", ec=GR_C, lw=1.0, zorder=7))
    ax.text(xm, 1.325, r"$\lambda\cdot$JSD(teacher row $\Vert$ student row)", ha="center", va="center", fontsize=7,
            zorder=8)
    # next-token distributions and KD
    px = xo + 0.12
    for who, yb in row_y.items():
        probs = (0.93, 0.04, 0.02) if who == "T" else (0.55, 0.25, 0.12)
        for j, (tok, p) in enumerate(zip(("grandson", "son", "nephew"), probs)):
            yy = yb + 0.17 - 0.15 * j
            ax.text(px + 0.62, yy, tok, ha="right", va="center", fontsize=6.0)
            ax.add_patch(Rectangle((px + 0.66, yy - 0.05), 0.42 * p, 0.10, fc=KD_C if j == 0 else "#b8b7b0",
                                   ec="none"))
        pass
    ax.add_patch(FancyBboxPatch((px + 0.25, 1.2), 0.85, 0.25, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc="#dbe8f8", ec=KD_C, lw=1.0, zorder=7))
    ax.text(px + 0.67, 1.325, r"KL$_\tau$ (KD)", ha="center", va="center", fontsize=7, zorder=8)
    # legend line
    ax.text(0.04, 2.2, "(b)", ha="left", va="center", fontsize=7, weight="bold", color=INK)
    lx, ly = 0.3, 2.2
    items = ((GR_C, "decision row: routing into the last token"), ("#7aa7de", "source row: routing into a content token"),
             (INK, "output node"))
    for c, lab in items:
        ax.add_patch(_dot((lx + 0.05, ly), 0.045, fc=c, ec="none"))
        ax.text(lx + 0.12, ly, lab, ha="left", va="center", fontsize=6.3, color=INK2)
        lx += 0.3 + 0.047 * len(lab)
    save(fig, "fig_method")


# ─────────────────────────────────────────────────────────────────────────────
# Main results
# ─────────────────────────────────────────────────────────────────────────────

def se(v) -> float:
    """Standard error of the mean."""
    return st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0.0


def main_panel(ax) -> None:
    """Both model pairs on one axis: per method, mean test accuracy with standard-error bars."""
    pairs = (("Qwen2.5 1.5B→0.5B", QW, "kdre", "mcdw1e5", "g8re", INK, "o", -0.13, "white"),
             ("Llama-3 8B→1B", LL, "kdwt8lr3", "mcdw1e5", "g8rsB", INK2, "s", 0.13, None))
    labels = ["fine-tuned\nstudent", "KD", "KD\n+MCD", "KD\n+GRAD"]
    for name, base, kd, mcd, grad, c, mk, dx, face in pairs:
        means, errs = [], []
        for tag in (None, kd, mcd, grad):
            v = [start(base, kd, sd) if tag is None else final(base, tag, sd) for sd in (1, 2, 3)]
            means.append(st.mean(v)); errs.append(se(v))
        xs = [i + dx for i in range(4)]
        ax.errorbar(xs, means, yerr=errs, fmt=mk, color=c, mfc=face or c, mec=c, ms=4, mew=0.9, elinewidth=0.9,
                    capsize=2, label=name, zorder=3)
    ax.axhline(0.99, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(3.45, 0.975, "teachers 0.99", ha="right", va="top", fontsize=6.2, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=6.2)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("test accuracy")
    ax.set_title("(a) main results (100 stories)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.94), frameon=False, handlelength=1.0, fontsize=5.9,
              borderaxespad=0.2)


def band(ax, xs, means, errs, c, mk, lab, ms=3.5, lw=1.4):
    """Mean line with a shaded standard-error band."""
    ax.fill_between(xs, [m - e for m, e in zip(means, errs)], [m + e for m, e in zip(means, errs)],
                    color=c, alpha=0.18, lw=0)
    ax.plot(xs, means, color=c, lw=lw, label=lab)


def data_panel(ax) -> None:
    ns = [50, 100, 200, 400]
    for tag, c, lab, mk in (("kdwt8lr3", KD_C, "KD", "o"), ("g8rsB", GR_C, "KD+GRAD", "D")):
        vals = [[final(QW, tag, sd, n) for sd in (1, 2, 3)] for n in ns]
        band(ax, ns, [st.mean(v) for v in vals], [se(v) for v in vals], c, mk, lab)
    sft = [[start(QW, "kdwt8lr3", sd, n) for sd in (1, 2, 3)] for n in ns]
    band(ax, ns, [st.mean(v) for v in sft], [se(v) for v in sft], SFT_C, "s", "fine-tuned student", ms=3, lw=1.0)
    ax.axhline(0.99, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("training stories (log scale)")
    ax.set_ylabel("test accuracy (Qwen)")
    ax.set_ylim(0.2, 1.02)
    ax.set_title("(b) amount of data", loc="left")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6, fontsize=5.9)


def results(width: float = 5.5, height: float = 1.75) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(width, height), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
    main_panel(axes[0])
    data_panel(axes[1])
    compute_panel(axes[2])
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_results")


# ─────────────────────────────────────────────────────────────────────────────
# Dynamics and compute
# ─────────────────────────────────────────────────────────────────────────────

def mean_curve(base: str, tag: str, seeds, key: str):
    runs = [run(base, f"clutrr-{tag}-n100-st600-s{s}") for s in seeds]
    steps = runs[0]["accuracy_step"]
    return steps, [st.mean(r[key][i] for r in runs) for i in range(len(steps))]


def smooth(v, k: int = 15):
    out = []
    for i in range(len(v)):
        w = v[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


FLOPS = os.path.join(ROOT, "results", "clutrr", "clutrr_flops")


def cumulative_flops(n_steps: int = 600) -> dict:
    """Cumulative training FLOPs after each step, per method, from the seed-1 measurement runs (--track-flops).

    KD: the mean measured KD step, every step. GRAD: the measured steps of the graph phase (teacher targets counted
    on their first visit, as in training), then KD steps. MCD: transcoder training before step 1, the mean measured
    MCD step, and the measured retraining at step 500.
    """
    kd = run(FLOPS, "clutrr-flopkd-n100-st30-s1")["step_flops"]
    f_kd = st.mean(kd)
    gr = run(FLOPS, "clutrr-flopgrad-n100-st160-s1")["step_flops"]
    mc = run(FLOPS, "clutrr-flopmcd-n100-st510-s1")
    f_mcd = st.mean(mc["step_flops"])
    retrain = sum(mc.get("step_mcd_retrain_flops", []))
    out = {"KD": [0.0], "KD+GRAD": [0.0], "KD+MCD": [float(mc.get("mcd_setup_flops", 0.0))]}
    for t in range(1, n_steps + 1):
        out["KD"].append(out["KD"][-1] + f_kd)
        out["KD+GRAD"].append(out["KD+GRAD"][-1] + (gr[t - 1] if t <= 150 else f_kd))
        out["KD+MCD"].append(out["KD+MCD"][-1] + f_mcd + (retrain if t == 500 else 0.0))
    return out


def compute_panel(ax) -> None:
    """Test accuracy over training against cumulative training FLOPs (Qwen, seeds 1-3, mean and standard error)."""
    cum = cumulative_flops()
    ends = []
    for tag, c, lab, mk in (("kdre", KD_C, "KD", "o"), ("mcdw1e5", MCD_C, "KD+MCD", "s"), ("g8re", GR_C, "KD+GRAD", "D")):
        runs = [run(QW, f"clutrr-{tag}-n100-st600-s{sd}") for sd in (1, 2, 3)]
        steps = runs[0]["accuracy_step"]
        vals = [[r["accuracy"][i] for r in runs] for i in range(len(steps))]
        xs = [cum[lab][stp] / 1e15 for stp in steps]
        means = [st.mean(v) for v in vals]
        band(ax, xs, means, [se(v) for v in vals], c, mk, lab, ms=2.5)
        ends.append((xs[-1], means[-1], c))
    # Runs that end before GRAD's budget: their final accuracy carried forward (dashed; not trained).
    x_max = cum["KD+GRAD"][-1] / 1e15
    for x_end, y_end, c in ends:
        if x_end < x_max:
            ax.plot([x_end, x_max], [y_end, y_end], color=c, lw=1.2, ls=(0, (3, 2)))
    ax.set_xlabel("training PFLOPs")
    ax.set_ylabel("test accuracy (Qwen)")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("(c) accuracy against compute", loc="left")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, fontsize=5.9)


def dynamics(width: float = 4.2, height: float = 1.7) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    ax = axes[0]
    ax.axvspan(0, 150, color="#fbe3d6", alpha=0.6, lw=0)
    ax.text(75, 0.9, "graph on", ha="center", va="top", fontsize=5.8, color=INK2)
    for tag, c, lab in (("kdre", KD_C, "KD"), ("mcdw1e5", MCD_C, "KD+MCD"), ("g8re", GR_C, "KD+GRAD")):
        x, y = mean_curve(QW, tag, (1, 2, 3), "accuracy_clutrr_val")
        ax.plot(x, y, color=c, label=lab)
    x, y = mean_curve(QW, "g8rescr", (1, 2, 3), "accuracy_clutrr_val")
    ax.plot(x, y, color=SCR_C, ls=(0, (3, 1.5)), label="scrambled target")
    ax.set_xlabel("step")
    ax.set_ylabel("validation accuracy")
    ax.set_ylim(-0.1, 0.92)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title("(a) accuracy during training", loc="left")
    ax.legend(loc="lower right", frameon=False, handlelength=1.3, fontsize=5.6, labelspacing=0.25)
    ax = axes[1]
    for tag, c, lab in (("kdre", KD_C, "KD"), ("g8re", GR_C, "KD+GRAD")):
        runs = [run(QW, f"clutrr-{tag}-n100-st600-s{s}") for s in (1, 2, 3)]
        y = [st.mean(r["step_kl_loss"][i] for r in runs) for i in range(600)]
        ax.plot(range(1, 601), smooth(y), color=c, label=f"KD loss, {lab}")
    runs = [run(QW, f"clutrr-g8re-n100-st600-s{s}") for s in (1, 2, 3)]
    g = [st.mean(r["step_graph_loss"][i] for r in runs) for i in range(150)]
    ax.plot(range(1, 151), [v * 10 for v in smooth(g)], color=GR_C, ls=(0, (3, 1.5)), label="graph loss ×10")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss on training stories")
    ax.set_title("(b) training losses", loc="left")
    ax.legend(loc="upper right", frameon=False, handlelength=1.3, fontsize=5.8, labelspacing=0.25)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_dynamics")


if __name__ == "__main__":
    method()
    results()
    dynamics()

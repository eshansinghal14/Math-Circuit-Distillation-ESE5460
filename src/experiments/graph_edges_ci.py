"""Which teacher-student distance tracks a wrong decision, with bootstrap intervals (CPU, from the two dumps).

    python src/experiments/graph_edges_ci.py <allrows dump> <rows2 outlast dump> <cut_hits.json>
"""
import json
import sys

import numpy as np
import torch

import graph_edges as G

FILLER = ("self", "section marker", "punctuation")


def row_jsd(t, s):
    return float(G.jsd_terms(t[None], s[None]).sum())


def masked(t, s, mask):
    tm, sm = t * mask, s * mask
    return row_jsd(tm / tm.sum().clamp(min=G.EPS), sm / sm.sum().clamp(min=G.EPS))


def values(dump, name, tag):
    out = {}
    for c, g in zip(dump["cuts"], dump["models"][name]["graphs"]):
        d = G.describe(c)
        t, s = G.shares(c["W_T"]), G.shares(g["W_S"])
        K = d["K"]
        v = {}
        for row, lab in ((d["last"], "decision row"), (d["out"], f"output row ({tag})")):
            kinds = [G.source_kind(d, row, j) for j in range(K)]
            content = torch.tensor([k not in FILLER for k in kinds])
            v[lab] = row_jsd(t[row], s[row])
            v[lab + ", content sources only"] = masked(t[row], s[row], content)
            v[lab + ", filler sources only"] = masked(t[row], s[row], ~content)
            top = torch.zeros(K, dtype=torch.bool)
            top[t[row].topk(min(10, K)).indices] = True
            v[lab + ", teacher's 10 largest sources"] = masked(t[row], s[row], top)
        if tag == "all positions":
            rows = G.jsd_terms(t, s).sum(dim=1)
            inf = G.influence(t, d)
            v["every row, equal weight (trained full-matrix loss)"] = float(rows.mean())
            v["every row, weighted by influence on the decision"] = float((inf * rows).sum() / inf.sum())
            v["two rows: output (all positions) + decision (trained two-row loss)"] = 0.5 * (
                v["decision row"] + v["output row (all positions)"])
        else:
            v = {k: x for k, x in v.items() if k.startswith("output row")}
        for k, x in v.items():
            out.setdefault(k, []).append(x)
    return {k: np.array(x) for k, x in out.items()}, [G.describe(c)["kind"] for c in dump["cuts"]]


def auc(x, wrong):
    p, q = x[wrong], x[~wrong]
    if len(p) == 0 or len(q) == 0:
        return np.nan
    return float(((p[:, None] > q[None, :]) + 0.5 * (p[:, None] == q[None, :])).mean())


def strat_auc(x, wrong, kind):
    num = den = 0.0
    for k in sorted(set(kind)):
        m = np.array([kk == k for kk in kind])
        n = int(wrong[m].sum()) * int((~wrong[m]).sum())
        if n:
            num += n * auc(x[m], wrong[m])
            den += n
    return num / den if den else np.nan


def main():
    dump_all = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    dump_last = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    cut = json.load(open(sys.argv[3]))
    models = [m for m in dump_all["models"] if m != "raw"]
    vals, wrong, kinds = {}, {}, None
    for m in list(dump_all["models"]):
        a, kinds = values(dump_all, m, "all positions")
        b, _ = values(dump_last, m, "last token")
        a.update(b)
        a["two rows: output (last token) + decision"] = 0.5 * (a["decision row"] + a["output row (last token)"])
        vals[m] = a
        wrong[m] = ~np.array(cut["models"][m]["hit"])
    names = list(vals[models[0]])
    n = len(kinds)
    print(f"{n} decisions; wrong: " + ", ".join(f"{m} {int(wrong[m].sum())}" for m in vals) +
          " | kinds: " + ", ".join(f"{k} {kinds.count(k)}" for k in sorted(set(kinds))))
    print("wrong by kind: " + " | ".join(
        f"{m}: " + ", ".join(f"{k} {int(wrong[m][np.array([kk == k for kk in kinds])].sum())}" for k in sorted(set(kinds)))
        for m in vals))
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(2000)]
    ref = "every row, equal weight (trained full-matrix loss)"

    def mean_auc(name, idx=None, strat=False):
        res = []
        for m in models:
            x, w, k = vals[m][name], wrong[m], kinds
            if idx is not None:
                x, w, k = x[idx], w[idx], [kinds[i] for i in idx]
            res.append(strat_auc(x, w, k) if strat else auc(x, w))
        return float(np.nanmean(res))

    ref_b = np.array([mean_auc(ref, i) for i in boots])
    print(f"\nAUC for a wrong decision, mean of the trained students {models} (95% bootstrap interval over decisions); "
          f"within decision kind; difference from the full-matrix loss; raw student")
    for name in names:
        b = np.array([mean_auc(name, i) for i in boots])
        diff = b - ref_b
        per = " ".join(f"{m} {auc(vals[m][name], wrong[m]):.2f}" for m in models)
        print(f"  {name:68s} {mean_auc(name):.2f} ({np.percentile(b, 2.5):.2f}-{np.percentile(b, 97.5):.2f}) | "
              f"within kind {mean_auc(name, strat=True):.2f} | diff {np.mean(diff):+.2f} "
              f"({np.percentile(diff, 2.5):+.2f} to {np.percentile(diff, 97.5):+.2f}) | {per} | "
              f"raw {auc(vals['raw'][name], wrong['raw']):.2f}")
    print("\nmean distance by model (raw, then trained):")
    for name in names:
        print(f"  {name:68s} " + " ".join(f"{m} {vals[m][name].mean():.4f}" for m in vals))
    a, b_ = "decision row, content sources only", "decision row"
    d = np.array([mean_auc(a, i) - mean_auc(b_, i) for i in boots])
    print(f"\ncontent-only decision row minus the whole decision row: {np.mean(d):+.3f} "
          f"({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")
    a, b_ = "output row (last token)", "output row (all positions)"
    d = np.array([mean_auc(a, i) - mean_auc(b_, i) for i in boots])
    print(f"output row from the last token minus from all positions: {np.mean(d):+.3f} "
          f"({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")


if __name__ == "__main__":
    main()

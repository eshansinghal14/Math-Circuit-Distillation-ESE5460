"""Automatic filler masks for the last-token rows, tested offline on the two dumps (CPU).

A source token is filler when its string occurs in at least a fraction `theta` of the other problems' prompts
(document frequency, leave-one-problem-out), or is the decision token's own position. Compared with the
hand-written list (own position, section markers, punctuation) by how well the masked distance flags a wrong
decision.

    python src/experiments/filler_mask_check.py <allrows dump> <rows2 outlast dump> <cut_hits.json>
"""
import collections
import json
import sys

import numpy as np
import torch

import graph_edges as G
from graph_edges_ci import auc, masked, row_jsd, strat_auc

HAND = ("self", "section marker", "punctuation")


def doc_freq(dump):
    """token string -> set of problems whose (longest) prompt holds it."""
    longest = {}
    for c in dump["cuts"]:
        if c["problem"] not in longest or len(c["labels"]) > len(longest[c["problem"]]["labels"]):
            longest[c["problem"]] = c
    where = collections.defaultdict(set)
    for p, c in longest.items():
        for lab in c["labels"]:
            if lab != G.OUT:
                where[G.base(lab)].add(p)
    return where, len(longest)


def df_of(where, n, token, problem):
    others = where.get(token, set()) - {problem}
    return len(others) / max(1, n - 1)


def main():
    dumps = {"decision row": torch.load(sys.argv[1], map_location="cpu", weights_only=False),
             "output row (last token)": torch.load(sys.argv[2], map_location="cpu", weights_only=False)}
    cut = json.load(open(sys.argv[3]))
    where, n_prob = doc_freq(dumps["decision row"])
    models = list(dumps["decision row"]["models"])
    trained = [m for m in models if m != "raw"]
    thetas = (0.9, 0.7, 0.5, 0.3, 0.15)
    vals = {m: collections.defaultdict(list) for m in models}
    kinds, kept_stats, example = [], collections.defaultdict(list), None
    for which, dump in dumps.items():
        for n_cut, c in enumerate(dump["cuts"]):
            d = G.describe(c)
            row = d["last"] if which == "decision row" else d["out"]
            K = d["K"]
            t = G.shares(c["W_T"])[row]
            df = torch.tensor([1.0 if j in (d["last"], d["out"]) else df_of(where, n_prob, d["b"][j], c["problem"])
                               for j in range(K)])
            hand = torch.tensor([G.source_kind(d, row, j) not in HAND and j != d["last"] for j in range(K)])
            masks = {"whole row": torch.ones(K, dtype=torch.bool), "hand list": hand}
            for th in thetas:
                masks[f"automatic, in under {int(th * 100)}% of prompts"] = df < th
            soft = {"automatic, soft (weight 1 - frequency)": 1.0 - df}
            if which == "decision row":
                kinds.append(d["kind"])
                for k, m in masks.items():
                    kept_stats[k].append((float(m.float().mean()), float(t[m].sum() / t.sum().clamp(min=G.EPS)),
                                          float((m & hand).sum() / max(1, int(hand.sum()))),
                                          float((~m & ~hand).sum() / max(1, int((~hand).sum()))),
                                          float(all(m[j] for j in d["src"])) if d["src"] else np.nan))
                if example is None and d["kind"] == "word" and K > 60:
                    example = (c, d, df, t)
            for m_ in models:
                s = G.shares(dump["models"][m_]["graphs"][n_cut]["W_S"])[row]
                for k, m in masks.items():
                    vals[m_][f"{which} | {k}"].append(row_jsd(t, s) if k == "whole row" else masked(t, s, m))
                for k, w in soft.items():
                    tw, sw = t * w, s * w
                    vals[m_][f"{which} | {k}"].append(row_jsd(tw / tw.sum().clamp(min=G.EPS), sw / sw.sum().clamp(min=G.EPS)))
    wrong = {m: ~np.array(cut["models"][m]["hit"]) for m in models}
    vals = {m: {k: np.array(v) for k, v in vals[m].items()} for m in models}
    n = len(kinds)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(1000)]

    def mean_auc(name, idx=None, strat=False):
        res = []
        for m in trained:
            x, w, k = vals[m][name], wrong[m], kinds
            if idx is not None:
                x, w, k = x[idx], w[idx], [kinds[i] for i in idx]
            res.append(strat_auc(x, w, k) if strat else auc(x, w))
        return float(np.nanmean(res))

    print(f"{n} decisions, {n_prob} problems; document frequency leave-one-problem-out over the held-out prompts")
    print("\nmask (decision row): sources kept | teacher weight kept | of the hand list's content kept | of its filler dropped"
          " | answer's source tokens all kept")
    for k, v in kept_stats.items():
        a = np.array(v)
        print(f"  {k:44s} {a[:, 0].mean():.2f} | {a[:, 1].mean():.2f} | {a[:, 2].mean():.2f} | {a[:, 3].mean():.2f} | "
              f"{np.nanmean(a[:, 4]):.2f}")
    print(f"\nAUC for a wrong decision, mean of {trained} (95% interval) | within decision kind | per model | raw")
    for name in vals[trained[0]]:
        b = np.array([mean_auc(name, i) for i in boots])
        per = " ".join(f"{m} {auc(vals[m][name], wrong[m]):.2f}" for m in trained)
        print(f"  {name:66s} {mean_auc(name):.2f} ({np.percentile(b, 2.5):.2f}-{np.percentile(b, 97.5):.2f}) | "
              f"{mean_auc(name, strat=True):.2f} | {per} | raw {auc(vals['raw'][name], wrong['raw']):.2f}")
    print("\nmean distance by model:")
    for name in vals[trained[0]]:
        print(f"  {name:66s} " + " ".join(f"{m} {vals[m][name].mean():.4f}" for m in models))
    c, d, df, t = example
    print(f"\nexample ({d['kind']} decision, answer {c['answer']!r}): token [frequency, teacher share of the decision row]")
    for th in (0.5, 0.15):
        print(f"  kept at under {int(th * 100)}%: " + " ".join(
            f"{d['b'][j].strip() or repr(d['b'][j])}[{float(df[j]):.2f},{float(t[j]):.3f}]" for j in d["pos"] if df[j] < th))
    print("  dropped at 50%: " + " ".join(sorted({(d['b'][j].strip() or repr(d['b'][j])) for j in d["pos"] if df[j] >= 0.5})))
    print("  prompt: " + c["prompt"].replace("\n", " / ")[:600])


if __name__ == "__main__":
    main()

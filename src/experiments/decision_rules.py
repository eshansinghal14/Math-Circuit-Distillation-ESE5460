"""Decision-token rules judged by the graph signal they keep.

    python decision_rules.py <answer-token dump.pt> <token_scores.json> kdA kdB [other ...]   (models must be in both files)

The dump holds a two-row graph (last token, output) at EVERY answer token. For each rule that picks decision
tokens (the hand format rule, top-m by min(prompt-swap, untrained-student KL), a threshold on the current
student's KL) this reports how many tokens it keeps, the share of the student's wrong tokens it covers, and
whether the masked graph distance on the kept tokens separates wrong from right (AUC, and the paired test
across the two KD seeds: on tokens one seed gets right and the other wrong, which seed is farther from the
teacher).
"""
import collections
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_edges as G  # noqa: E402
from routing_signal import FILL, auc, dist  # noqa: E402


def main():
    dump = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    ts = json.load(open(sys.argv[2]))
    models = sys.argv[3:]
    a, b = models[:2]
    cuts = dump["cuts"]
    N = len(cuts)
    key = {p["prompt"] + pre: (pi, k) for pi, p in enumerate(ts["problems"]) for k, pre in enumerate(p["prefix"])}
    pk = [key[c["prompt"]] for c in cuts]
    P = ts["problems"]
    prob = np.array([pi for pi, _ in pk])
    hand = np.array([bool(P[pi]["hand"][k]) for pi, k in pk])
    swap = np.array([P[pi]["swap"][k] for pi, k in pk])
    rawkl = np.array([P[pi]["models"]["raw"]["kl"][k] for pi, k in pk])
    t_hit = np.array([P[pi]["t_hit"][k] for pi, k in pk])
    tok = [P[pi]["answer_tokens"][k] for pi, k in pk]
    score = np.minimum(swap, rawkl)
    desc = [G.describe(c) for c in cuts]
    T = [G.shares(c["W_T"]) for c in cuts]
    n_prob = len(set(prob))
    print(f"{N} answer tokens of {n_prob} problems; hand rule keeps {hand.sum()} ({hand.sum() / n_prob:.2f} a problem); "
          f"teacher wrong on {int((~t_hit).sum())}")

    def topm(m):
        keep = np.zeros(N, bool)
        for pi in set(prob):
            idx = np.where(prob == pi)[0]
            keep[idx[np.argsort(-score[idx])[:m]]] = True
        return keep

    def w_of(i, r):
        d = desc[i]
        w = torch.tensor([0.0 if d["b"][j] in FILL else 1.0 for j in range(d["K"])])
        w[r] = 0
        if d["out"] is not None:
            w[d["out"]] = 0
        return w

    def measure(m, row_key, power=None):
        out = []
        for i in range(N):
            r = desc[i][row_key]
            t, s = T[i][r], G.shares(dump["models"][m]["graphs"][i]["W_S"])[r]
            if power:
                t, s = t ** power, s ** power
            out.append(dist(t, s, w_of(i, r), "jsd"))
        return np.array(out)

    # per-token correctness and KL (tau 2) come from the token-score file; the dump's own are per problem
    models = [m for m in models if m in P[0]["models"]] or models
    hit = {m: np.array([P[pi]["models"][m]["hit"][k] for pi, k in pk], dtype=bool) for m in models}
    kl = {m: np.array([P[pi]["models"][m]["kl2"][k] for pi, k in pk], dtype=float) for m in models}
    D = {}
    for m in models:
        for name, rk, p in (("decision row", "last", None), ("output row", "out", None), ("output row ^3", "out", 3),
                            ("decision row ^3", "last", 3)):
            D[m, name] = measure(m, rk, p)
        D[m, "both rows (trained loss)"] = np.nanmean(np.stack([D[m, "decision row"], D[m, "output row"]]), 0)
        D[m, "both rows ^3"] = np.nanmean(np.stack([D[m, "decision row ^3"], D[m, "output row ^3"]]), 0)
    names = ["both rows (trained loss)", "output row", "both rows ^3", "output row ^3"]

    print("\nwhere the wrong tokens are (token string: wrong count, by model)")
    for m in models:
        c = collections.Counter(tok[i].strip()[:1].isdigit() and "<digit>" or ("<hand>" if hand[i] else tok[i]) for i in np.where(~hit[m])[0])
        print(f"  {m}: {int((~hit[m]).sum())} wrong, {int((~hit[m] & hand).sum())} on hand tokens | {dict(c.most_common(6))}")

    def paired(sel, x):
        wins = n = 0
        for i in np.where(sel & (hit[a] != hit[b]))[0]:
            wr, rt = (b, a) if hit[a][i] else (a, b)
            if np.isnan(x[wr][i]) or np.isnan(x[rt][i]):
                continue
            n += 1
            wins += x[wr][i] > x[rt][i]
        return f"{wins / n:.2f} of {n}" if n else "n/a"

    rules = [("every answer token", np.ones(N, bool)), ("hand rule", hand), ("not hand", ~hand)]
    for m_ in (2, 3, 4, 5):
        rules.append((f"top-{m_} by min(swap, raw KL)", topm(m_)))
    for th in (0.5, 1.0, 2.0):
        rules.append((f"min(swap, raw KL) > {th}", score > th))
    print("\nrules that do not look at the current student")
    for label, sel in rules:
        print(f" {label}: keeps {sel.sum()} tokens ({sel.sum() / n_prob:.2f} a problem)")
        for m in (a, b):
            wrong = ~hit[m]
            cov = (wrong & sel).sum() / max(wrong.sum(), 1)
            line = f"   {m}: covers {cov:.2f} of {int(wrong.sum())} wrong; wrong rate inside {wrong[sel].mean():.2f}"
            for nm in names:
                line += f" | {nm} AUC {auc(D[m, nm][sel], wrong[sel]):.2f}"
            print(line)
        print("   paired (wrong seed farther): " + " | ".join(f"{nm} {paired(sel, {m: D[m, nm] for m in (a, b)})}" for nm in names))
        print(f"   mean trained loss on kept tokens: {a} {np.nanmean(D[a, names[0]][sel]):.4f}; share of all-token loss mass "
              f"on the student's wrong tokens {np.nansum(D[a, names[0]][sel & ~hit[a]]) / np.nansum(D[a, names[0]][sel]):.2f}")

    print("\nrules that look at the current student (its KL to the teacher at the token, tau 2)")
    for th in (0.1, 0.5, 1.0):
        for m in (a, b):
            sel = kl[m] > th
            wrong = ~hit[m]
            line = (f" {m} KL > {th}: keeps {sel.sum()} ({sel.sum() / n_prob:.2f} a problem), covers "
                    f"{(wrong & sel).sum() / max(wrong.sum(), 1):.2f} of wrong, wrong rate inside {wrong[sel].mean():.2f}")
            for nm in names:
                line += f" | {nm} AUC {auc(D[m, nm][sel], wrong[sel]):.2f}"
            print(line)
        for extra in ("and swap > 1", "and teacher right"):
            for m in (a, b):
                sel = (kl[m] > th) & ((swap > 1) if "swap" in extra else t_hit)
                wrong = ~hit[m]
                print(f"   {m} KL > {th} {extra}: keeps {sel.sum()}, covers {(wrong & sel).sum() / max(wrong.sum(), 1):.2f}, "
                      f"wrong rate inside {wrong[sel].mean():.2f}")

    if len(models) > 2:
        print("\nother students against the first KD seed (mean distance to the teacher; accuracy)")
        for label, sel in (("hand tokens", hand), ("other tokens", ~hand)):
            for m in models:
                print(f"  {label:13s} {m:6s} acc {hit[m][sel].mean():.3f} | " +
                      " | ".join(f"{nm} {np.nanmean(D[m, nm][sel]):.4f}" for nm in names))


if __name__ == "__main__":
    main()

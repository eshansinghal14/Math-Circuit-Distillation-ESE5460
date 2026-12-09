"""    python paired_seeds.py <all-rows dump.pt> <cut_hits.json> kdA kdB

Paired test across two KD seeds: on decisions one seed gets right and the other wrong, is the distance to the
teacher larger for the wrong seed? The cut is held fixed, so difficulty and kind cancel."""
import json, sys
import numpy as np, torch
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_edges as G
from routing_signal import FILL, kind, dist, auc, strat_auc

dump = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
hits = json.load(open(sys.argv[2]))
a, b = sys.argv[3:5]
cuts = dump["cuts"]; N = len(cuts)
kinds = [kind(c) for c in cuts]
desc = [G.describe(c) for c in cuts]
T = [G.shares(c["W_T"]) for c in cuts]
S = {m: [G.shares(g["W_S"]) for g in dump["models"][m]["graphs"]] for m in (a, b)}
hit = {m: np.array(hits["models"][m]["hit"], dtype=bool) for m in (a, b)}
disc = np.where(hit[a] != hit[b])[0]
print(f"{len(disc)} discordant decisions ({a} right / {b} wrong: {int((hit[a] & ~hit[b]).sum())}; reverse {int((~hit[a] & hit[b]).sum())}); "
      f"kinds {dict(zip(*np.unique([kinds[i] for i in disc], return_counts=True)))}")


import collections
_by = collections.defaultdict(list); SEEN = collections.Counter()
for d, t in zip(desc, T):
    for j in d["pos"][:-1]:
        _by[d["b"][j]].append(float(t[d["last"]][j]))
    for tok in {d["b"][j] for j in d["pos"][:-1]}:
        SEEN[tok] += 1
CV = collections.defaultdict(lambda: 99.0, {k: np.std(v) / (np.mean(v) + 1e-9) for k, v in _by.items()})
print("cv mask drops:", sorted(k for k in CV if SEEN[k] >= 0.2 * N and CV[k] <= 0.8))


def w_of(i, r, mask=True, topk=None, union=None):
    d = desc[i]; K = d["K"]
    w = torch.ones(K); w[r] = 0
    if d["out"] is not None: w[d["out"]] = 0
    if mask == "cv":
        w = w * torch.tensor([0.0 if (j in d["pos"] and SEEN[d["b"][j]] >= 0.2 * N and CV[d["b"][j]] <= 0.8) else 1.0 for j in range(K)])
    elif mask:
        w = w * torch.tensor([0.0 if d["b"][j] in FILL else 1.0 for j in range(K)])
    return w


def measure(row_key, form, power=None, mask=True, topk=None, union=False):
    out = {m: [] for m in (a, b)}
    for i in range(N):
        d = desc[i]; r = d[row_key]
        for m in (a, b):
            if r is None: out[m].append(np.nan); continue
            w = w_of(i, r, mask)
            t, s = T[i][r], S[m][i][r]
            if topk:
                k = min(topk, int((w > 0).sum()))
                keep = torch.zeros_like(w); keep[(t * w).topk(k).indices] = 1
                if union: keep[(s * w).topk(k).indices] = 1
                w = w * keep
            if power: t, s = t ** power, s ** power
            out[m].append(dist(t, s, w, form))
    return {m: np.array(v) for m, v in out.items()}


def rep(label, v):
    wins = n = 0
    for i in disc:
        wr, rt = (b, a) if hit[a][i] else (a, b)
        if np.isnan(v[wr][i]) or np.isnan(v[rt][i]): continue
        n += 1; wins += v[wr][i] > v[rt][i]
    se = np.sqrt(0.25 / max(n, 1))
    pooled = np.mean([strat_auc(v[m], ~hit[m], kinds) for m in (a, b)])
    print(f"  {label:50s} wrong seed farther from teacher in {wins / max(n, 1):.3f} of {n} (chance 0.5 +- {se:.3f}) | within-kind AUC {pooled:.3f}")


for rk in ("last", "out"):
    print(f"[{rk} row]")
    rep("unmasked jsd", measure(rk, "jsd", mask=False))
    rep("unmasked teacher top-10 jsd", measure(rk, "jsd", mask=False, topk=10))
    rep("masked jsd (trained loss)", measure(rk, "jsd"))
    rep("masked kl", measure(rk, "kl"))
    rep("masked l1", measure(rk, "l1"))
    rep("masked top1", measure(rk, "top1"))
    for p in (1.5, 2, 3, 4):
        rep(f"masked power {p} jsd", measure(rk, "jsd", power=p))
    for k in (3, 5, 10):
        rep(f"masked teacher top-{k} jsd", measure(rk, "jsd", topk=k))
        rep(f"masked teacher+student top-{k} union jsd", measure(rk, "jsd", topk=k, union=True))
print("[format-free cv mask]")
for rk in ("last", "out"):
    for p in (None, 2, 3):
        rep(f"{rk} row, cv mask, power {p or 1} jsd", measure(rk, "jsd", power=p, mask="cv"))
    rep(f"{rk} row, cv mask, union top-3 jsd", measure(rk, "jsd", mask="cv", topk=3, union=True))
print("[combined]")
for form, p in (("jsd", None), ("jsd", 2), ("jsd", 3)):
    x, y = measure("last", form, power=p), measure("out", form, power=p)
    rep(f"decision + output, power {p or 1}", {m: np.nanmean(np.stack([x[m], y[m]]), 0) for m in (a, b)})
kl = {m: np.array(hits["models"][m]["kl"]) for m in (a, b)}
rep("KD loss at the token (reference)", kl)

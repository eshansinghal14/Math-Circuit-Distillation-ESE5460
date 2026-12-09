"""Which source rule, loss form and row set make the graph distance separate student errors from noise.

    python routing_signal.py <all-rows dump.pt> <cut_hits.json> <token_scores.json> model [model ...]

No training. For every decision cut of the dump, the distance between the teacher's and a student's graph is
computed under each (source rule, loss form, row set); a setting is good if the distance is larger where the
student's token at that decision is wrong (AUC) and tracks the student's KD loss there (Spearman rho).
Source rules decide which source columns a row is compared on; only "freq" (the trained rule) knows the format.
"""
import collections
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_edges as G  # noqa: E402

FILL = {"Tools", "Context", "Request", "Call", ":", ".", ",", ")", ");", ")\n", ".\n", "'s", " is", "<|im_end|>"}
EPS = 1e-8


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = rankdata(x)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def strat_auc(x, y, groups):
    """AUC within each decision kind, pooled by the number of (wrong, right) pairs: removes the fact that
    kinds differ both in error rate and in typical distance."""
    x, y = np.asarray(x, float), np.asarray(y, bool)
    num = den = 0.0
    for g in sorted(set(groups)):
        m = np.array([k == g for k in groups]) & ~np.isnan(x)
        n = int(y[m].sum()) * int((~y[m]).sum())
        if n:
            num += n * auc(x[m], y[m])
            den += n
    return num / den if den else float("nan")


def kind(c):
    p = c["prompt"]
    if "(" not in p.split("Call:")[-1]:
        return "tool"
    req = p.split("Request:")[1].split("\n")[0]
    g = c["answer"].strip().split(",")[0].split(")")[0].strip()
    if g.isdigit():
        return "number"
    if g and g in req:
        return "copy"
    return "two-hop" if "manager" in req else "one-hop"


def dist(t, s, w, form):
    """Distance of two rows on the columns weighted by w (0 = dropped), renormalised."""
    tm, sm = t * w, s * w
    if form.startswith("sq-"):          # MCD: squared weights concentrate the mass on the dominant edges
        tm, sm, form = tm ** 2, sm ** 2, form[3:]
    if float(tm.sum()) <= 0 or int((w > 0).sum()) < 2:
        return float("nan")
    tm, sm = tm / tm.sum().clamp(min=EPS), sm / sm.sum().clamp(min=EPS)
    if form == "w1":         # 1-D Wasserstein over source position (kept columns, in order): near shifts are cheap
        keep = w > 0
        return float((tm[keep] - sm[keep]).cumsum(0).abs().sum() / int(keep.sum()))
    if form == "jsd":
        return float(G.jsd_terms(tm[None], sm[None]).sum())
    if form == "kl":
        return float((tm * ((tm + EPS).log() - (sm + EPS).log())).sum())
    if form == "l1":
        return float((tm - sm).abs().sum())
    if form == "l2":
        return float(((tm - sm) ** 2).sum())
    if form == "hellinger":
        return float(((tm.sqrt() - sm.sqrt()) ** 2).sum())
    if form == "top1":       # does the student put its largest share where the teacher does
        return float(1.0 - sm[tm.argmax()] / sm.max().clamp(min=EPS))
    raise ValueError(form)


def main():
    dump = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    hits = json.load(open(sys.argv[2]))
    ts = json.load(open(sys.argv[3]))
    models = sys.argv[4:]
    cuts = dump["cuts"]
    assert len(hits["cuts"]) == len(cuts) and all(a["prompt"] == b["prompt"] for a, b in zip(hits["cuts"], cuts))
    key = {p["prompt"] + pre: (p, k) for p in ts["problems"] for k, pre in enumerate(p["prefix"])}
    kinds = [kind(c) for c in cuts]
    print(f"{len(cuts)} decision cuts:", dict(collections.Counter(kinds)))

    # per cut: node surprisal under the untrained student (prompt tokens, then the answer prefix)
    desc, T, surp = [], [], []
    n_unkeyed = 0
    for c in cuts:
        d = G.describe(c)
        if c["prompt"] in key:
            p, k = key[c["prompt"]]
            nll = [0.0] + list(p["prompt_nll"]["raw"]) + [-np.log(max(x, 1e-12)) for x in p["models"]["raw"]["p_gold"][:k]]
            assert len(nll) == d["K"] - 1, (len(nll), d["K"])
        else:                # problem not in the token-score file: every node passes the surprisal rules
            n_unkeyed += 1
            nll = [9.0] * (d["K"] - 1)
        desc.append(d)
        T.append(G.shares(c["W_T"]))
        surp.append(torch.tensor(nll + [0.0], dtype=torch.float32))

    if n_unkeyed:
        print(f"NOTE: {n_unkeyed} of {len(cuts)} cuts have no token scores; the surprisal rules keep every node there")

    # token-string statistics of the teacher's decision row across cuts (the "variability" rule): a string
    # whose share barely changes from prompt to prompt carries no information about the request
    by_tok = collections.defaultdict(list)
    for d, t in zip(desc, T):
        row = t[d["last"]]
        for j in d["pos"][:-1]:
            by_tok[d["b"][j]].append(float(row[j]))
    n_cut = len(cuts)
    cv = {tok: (np.std(v) / (np.mean(v) + 1e-9), len(v)) for tok, v in by_tok.items()}
    graph_freq = {tok: len(set()) for tok in by_tok}  # placeholder, filled below
    seen_in = collections.Counter()
    for d in desc:
        for tok in {d["b"][j] for j in d["pos"][:-1]}:
            seen_in[tok] += 1

    def col_weights(rule, i, row):
        """Weights over source columns for scored row ``row`` of cut i (own node and output node dropped)."""
        d, t = desc[i], T[i]
        K = d["K"]
        w = torch.ones(K)
        if rule == "whole":
            return w
        w[row] = 0.0
        if d["out"] is not None:
            w[d["out"]] = 0.0
        if d["last"] != row:
            pass
        if rule == "freq":
            for j in range(K):
                if d["b"][j] in FILL:
                    w[j] = 0.0
        elif rule.startswith("surp>"):
            w = w * (surp[i] > float(rule[5:])).float()
        elif rule == "surp-weight":
            w = w * surp[i].clamp(max=8.0)
        elif rule.startswith("top"):
            keep = torch.zeros(K)
            keep[(t[row] * w).topk(min(int(rule[3:]), K)).indices] = 1.0
            w = w * keep
        elif rule.startswith("cv>"):       # needs the string in >= 20% of the graphs to be judged; rare = content
            th = float(rule[3:])
            for j in d["pos"]:
                tok = d["b"][j]
                if seen_in[tok] >= 0.2 * n_cut and cv[tok][0] <= th:
                    w[j] = 0.0
        elif rule.startswith("surp>") is False and rule.startswith("both"):   # surprisal mask, then teacher top-k
            th, k = rule[4:].split("/")
            w = w * (surp[i] > float(th)).float()
            keep = torch.zeros(K)
            keep[(t[row] * w).topk(min(int(k), K)).indices] = 1.0
            w = w * keep
        return w

    # agreement of each format-free rule with the frequency mask, over the decision rows' source columns
    print("\nformat-free source rules against the frequency mask (decision-row sources of every cut):")
    is_fill, s_val, cv_val, t_val = [], [], [], []
    for i, d in enumerate(desc):
        for j in d["pos"][:-1]:
            is_fill.append(d["b"][j] in FILL)
            s_val.append(float(surp[i][j]))
            tok = d["b"][j]
            cv_val.append(cv[tok][0] if seen_in[tok] >= 0.2 * n_cut else 99.0)
            t_val.append(float(T[i][d["last"]][j]))
    is_fill = np.array(is_fill)
    print(f"  {is_fill.mean():.2f} of source nodes are filler by frequency, holding "
          f"{np.array(t_val)[is_fill].sum() / np.array(t_val).sum():.2f} of the decision rows' weight")
    print(f"  AUC for 'content' : surprisal {auc(s_val, ~is_fill):.3f} | share variability {auc(cv_val, ~is_fill):.3f} "
          f"| teacher edge weight {auc(t_val, ~is_fill):.3f}")
    for th in (0.5, 1.0, 2.0, 3.0):
        keep = np.array(s_val) > th
        print(f"  surprisal > {th}: keeps {keep.mean():.2f} of nodes; {keep[~is_fill].mean():.2f} of content, {keep[is_fill].mean():.2f} of filler")
    low = sorted(((v[0], tok) for tok, v in cv.items() if seen_in[tok] >= 0.2 * n_cut))[:16]
    print("  strings with the least variable share:", [(tok, round(c, 2)) for c, tok in low])

    rules = ["whole", "freq", "surp>0.5", "surp>1", "surp>2", "surp-weight", "top5", "top10", "top20", "cv>0.5", "cv>0.8",
             "both1/10", "both1/20"]
    forms = ["jsd", "kl", "l1", "l2", "hellinger", "top1", "sq-jsd", "w1", "sq-w1"]

    def mcd_like(i, Sm, rule, topk):
        """MCD's circuit distribution on our graph: every row's kept edges as ONE distribution, squared, each
        model's top-k edges, compared by JSD on the union (our nodes correspond, so no transport is needed)."""
        d = desc[i]
        rows = [r for r in d["pos"] if r != d["pos"][0]] + ([d["out"]] if d["out"] is not None else [])
        Wm = torch.stack([col_weights(rule, i, r) for r in rows])
        t, s = (T[i][rows] * Wm) ** 2, (Sm[i][rows] * Wm) ** 2
        t, s = t.flatten(), s.flatten()
        k = min(topk, int((t > 0).sum()), int((s > 0).sum()))
        if k < 2:
            return float("nan")
        keep = torch.zeros_like(t)
        keep[t.topk(k).indices] = 1.0
        keep[s.topk(k).indices] = 1.0
        t, s = t * keep, s * keep
        t, s = t / t.sum().clamp(min=EPS), s / s.sum().clamp(min=EPS)
        return float(G.jsd_terms(t[None], s[None]).sum())

    def source_rows(i, n, rule):
        """The n sources the teacher's decision row reads most, among the rule's kept columns."""
        d, t = desc[i], T[i]
        w = col_weights(rule, i, d["last"])
        score = t[d["last"]] * (w > 0).float()
        order = [int(j) for j in torch.argsort(score, descending=True) if float(score[j]) > 0]
        good = []
        for j in order:
            wj = col_weights(rule, i, j)
            if int(((t[j] * wj) > 0).sum()) >= 2:
                good.append(j)
            if len(good) == n:
                break
        return good

    all_S = {m: [G.shares(g["W_S"]) for g in dump["models"][m]["graphs"]] for m in models}
    for name in models:
        S = all_S[name]
        others = [m for m in models if m != name and m.startswith("kd") and name.startswith("kd")]
        S2 = all_S[others[0]] if others else None
        wrong = ~np.array(hits["models"][name]["hit"], dtype=bool)
        kd_loss = np.array(hits["models"][name]["kl"])
        two = np.array([k == "two-hop" for k in kinds])
        print(f"\n===== {name}: {int(wrong.sum())} wrong of {len(wrong)} decisions ({int(wrong[two].sum())} of {int(two.sum())} two-hop)")

        def report(label, x, noise=None):
            x = np.asarray(x, float)
            ok = ~np.isnan(x)
            rho = spearmanr(x[ok], kd_loss[ok]).statistic
            extra = f" | teacher-student / student-student {np.nanmean(x) / np.nanmean(noise):.2f}" if noise is not None else ""
            print(f"  {label:46s} AUC {auc(x, wrong):.3f} | within kind {strat_auc(x, wrong, kinds):.3f} | two-hop "
                  f"{auc(x[two], wrong[two]):.3f} | rho(KD loss) {rho:+.3f} | mean {np.nanmean(x):.4f}{extra}")

        def seed_noise(rule, form):
            """The same distance between two KD seeds' graphs (teacher's columns): what seed noise alone gives."""
            if S2 is None:
                return None
            return [dist(S2[i][desc[i]["last"]], S[i][desc[i]["last"]], col_weights(rule, i, desc[i]["last"]), form)
                    for i in range(len(cuts))]

        print(" (a) decision row, source rule x JSD")
        for rule in rules:
            report(rule, [dist(T[i][desc[i]["last"]], S[i][desc[i]["last"]], col_weights(rule, i, desc[i]["last"]), "jsd")
                          for i in range(len(cuts))], seed_noise(rule, "jsd"))
        print(" (b) decision row, loss form (freq rule | surp>1 rule)")
        for form in forms:
            for rule in ("freq", "surp>1"):
                report(f"{form} / {rule}", [dist(T[i][desc[i]["last"]], S[i][desc[i]["last"]],
                                                 col_weights(rule, i, desc[i]["last"]), form) for i in range(len(cuts))],
                       seed_noise(rule, form))
        print(" (d) MCD-style circuit distribution over all rows (squared weights, top-k edges)")
        for rule in ("whole", "freq"):
            for topk in (50, 200, 1000):
                report(f"{rule}: top {topk} edges", [mcd_like(i, S, rule, topk) for i in range(len(cuts))])
        print(" (c) row sets, JSD (freq rule | surp>1 rule): decision + output rows, plus n source rows")
        for rule in ("freq", "surp>1"):
            for label, n in (("output row only", -1), ("decision + output", 0), ("+3 source rows", 3), ("+6 source rows", 6),
                             ("+12 source rows", 12), ("+24 source rows", 24), ("+every kept source row", 999)):
                vals, src_only = [], []
                for i in range(len(cuts)):
                    d = desc[i]
                    last2 = [dist(T[i][r], S[i][r], col_weights(rule, i, r), "jsd") for r in (d["last"], d["out"])]
                    if n < 0:
                        vals.append(last2[1])
                        continue
                    extra = [dist(T[i][r], S[i][r], col_weights(rule, i, r), "jsd") for r in source_rows(i, n, rule)] if n else []
                    extra = [e for e in extra if not np.isnan(e)]
                    vals.append(0.5 * np.nanmean(last2) + 0.5 * np.mean(extra) if extra else np.nanmean(last2))
                    src_only.append(np.mean(extra) if extra else np.nan)
                report(f"{rule}: {label}", vals)
                if n > 0:
                    report(f"{rule}:   those source rows alone", src_only)


if __name__ == "__main__":
    main()

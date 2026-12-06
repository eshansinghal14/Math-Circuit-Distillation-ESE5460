"""Teacher against student, edge by edge, from graph_distance --dump-graphs (CPU).

    python src/experiments/graph_edges.py <graph_dump_allrows...pt> [<graph_dump_rows2_outlast...pt> [<cut_hits.json>]]

cut_hits.json (experiments/cut_hits.py) adds, per decision, whether each student's token is right.
graph_edges_ci.py puts bootstrap intervals on the comparison of the candidate losses.

Part 1: which edges carry the teacher-student distance (by kind of source, by edge weight, by target row).
Part 2: candidate losses - their value for each student and whether they separate wrong from right answers.
Part 3: the output node taken from every position against from the last token only.
"""
import collections
import math
import re
import statistics as st
import sys

import torch

torch.set_num_threads(2)
EPS = 1e-8
OUT = "dla"
SECTIONS = ("Tools", "Context", "Request", "Call")


def base(lab):
    return re.sub(r"#\d+$", "", lab[4:] if lab.startswith("pos:") else lab)


def alnum(s):
    return re.sub(r"[^A-Za-z0-9]", "", s)


def shares(W):
    w = W.float().abs()
    return w / w.sum(dim=1, keepdim=True).clamp(min=EPS)


def jsd_terms(t, s):
    m = 0.5 * (t + s)
    lt, ls, lm = (t + EPS).log(), (s + EPS).log(), (m + EPS).log()
    return 0.5 * (t * (lt - lm) + s * (ls - lm))


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def describe(cut):
    """Node kinds of one graph: section of every position node, markers, punctuation, answer sources."""
    labs = cut["labels"]
    K = len(labs)
    pos = [i for i, l in enumerate(labs) if l != OUT]
    out = [i for i, l in enumerate(labs) if l == OUT]
    b = [base(l) for l in labs]
    section, cur = {}, "Tools"
    for i in pos:
        if b[i] in SECTIONS[1:]:
            cur = b[i]
        section[i] = cur
    marker = {i for i in pos if b[i] in SECTIONS or b[i].strip() == ":"}
    punct = {i for i in pos if i not in marker and not alnum(b[i])}
    chunk = (re.findall(r"[A-Za-z0-9]+", cut["answer"]) or [""])[0]
    src = set()
    for i in pos[:-1]:
        t = alnum(b[i])
        if not t or section[i] == "Call":
            continue
        if chunk.isdigit():
            if section[i] == "Request" and t.isdigit() and t in chunk:
                src.add(i)
        elif t == chunk or (len(t) >= 3 and chunk.startswith(t)):
            src.add(i)
    kind = "tool choice" if cut["prompt"].rstrip(" ").endswith("Call:") else ("number" if chunk.isdigit() else "word")
    return dict(K=K, pos=pos, out=out[0] if out else None, last=pos[-1], b=b, section=section, marker=marker,
                punct=punct, src=src, kind=kind, rank={i: r for r, i in enumerate(pos)},
                key=[alnum(x) for x in b])


def source_kind(d, i, j):
    if j == i:
        return "self"
    if j == d["out"]:
        return "output node"
    if j in d["marker"]:
        return "section marker"
    if j in d["punct"]:
        return "punctuation"
    if i != d["out"] and d["key"][j] and d["key"][j] == d["key"][i]:
        return "same token earlier"
    if i != d["out"] and 0 < d["rank"][i] - d["rank"][j] <= 2:
        return "previous 2 tokens"
    return "other content"


def target_kind(d, i):
    if i == d["out"]:
        return "output node"
    if i == d["last"]:
        return "decision token"
    return d["section"][i] + " section"


def influence(t, d):
    """How much of the decision token's input flows from each node in the teacher's graph (itself = 1)."""
    B = t.clone()
    B.fill_diagonal_(0.0)
    K = B.shape[0]
    e = torch.zeros(K)
    e[d["last"]] = 1.0
    return torch.linalg.solve((torch.eye(K) - B).T, e)


CUT = None          # cut_hits.py output: per decision, is each model's teacher-forced token right


def cut_hits(name, cuts):
    """Per graph of ``cuts``: is model ``name``'s token at that decision right (None without the file)."""
    if CUT is None or name not in CUT["models"]:
        return None
    if len(CUT["cuts"]) != len(cuts) or any(a["prompt"] != b["prompt"] for a, b in zip(CUT["cuts"], cuts)):
        print("   (decision-level correctness file does not line up with this dump; ignored)")
        return None
    return CUT["models"][name]["hit"]


def part1_2(path):
    dump = torch.load(path, map_location="cpu", weights_only=False)
    cuts = dump["cuts"]
    desc = [describe(c) for c in cuts]
    print(f"\n########## {path.split('/')[-1]}: {len(cuts)} graphs, models {list(dump['models'])}")
    kinds = ["self", "section marker", "punctuation", "previous 2 tokens", "same token earlier", "other content",
             "output node"]
    bins = [(0.10, 9.9, ">= 0.10"), (0.03, 0.10, "0.03-0.10"), (0.01, 0.03, "0.01-0.03"), (0.0, 0.01, "< 0.01")]
    # the kind of every (target, source) pair, once per graph
    kind_masks = []
    for c, d in zip(cuts, desc):
        K = d["K"]
        km = {k: torch.zeros(K, K, dtype=torch.bool) for k in kinds}
        for i in range(K):
            for j in range(K):
                km[source_kind(d, i, j)][i, j] = True
        kind_masks.append(km)

    for name, model in dump["models"].items():
        graphs = model["graphs"]
        hits = model.get("hits")
        acc = st.mean(float(h) for h in hits) if hits else float("nan")
        tw, sw, lw, dw = (collections.Counter() for _ in range(4))
        bt, bl, bd, bn = (collections.Counter() for _ in range(4))
        rows_loss, rows_n = collections.Counter(), collections.Counter()
        cand = collections.defaultdict(list)
        by_problem = collections.defaultdict(lambda: collections.defaultdict(list))
        cut_ok = cut_hits(name, cuts)
        dt, ds, dl = (collections.Counter() for _ in range(3))        # the decision row alone, by kind of source
        src_t, src_s, src_ok = [], [], []
        worst = 0.0
        for n_cut, (c, d, km, g) in enumerate(zip(cuts, desc, kind_masks, graphs)):
            t, s = shares(c["W_T"]), shares(g["W_S"])
            J = jsd_terms(t, s)
            row = J.sum(dim=1)
            worst = max(worst, abs(float(row.mean()) - g["loss"]))
            for k in kinds:
                m = km[k]
                tw[k] += float(t[m].sum())
                sw[k] += float(s[m].sum())
                lw[k] += float(J[m].sum())
                dw[k] += float((t[m] - s[m]).abs().sum())
                r = d["last"]
                dt[k] += float(t[r][m[r]].sum())
                ds[k] += float(s[r][m[r]].sum())
                dl[k] += float(J[r][m[r]].sum())
            if d["src"]:
                src = sorted(d["src"])
                src_t.append(float(t[d["last"]][src].sum()))
                src_s.append(float(s[d["last"]][src].sum()))
                src_ok.append(None if cut_ok is None else cut_ok[n_cut])
            off = ~torch.eye(d["K"], dtype=torch.bool)
            for lo, hi, lab in bins:
                m = off & (t >= lo) & (t < hi)
                bt[lab] += float(t[m].sum())
                bl[lab] += float(J[m].sum())
                bd[lab] += float((t[m] - s[m]).abs().sum() / 1.0)
                bn[lab] += float((t[m] + s[m]).sum())
            for i in range(d["K"]):
                rows_loss[target_kind(d, i)] += float(row[i])
                rows_n[target_kind(d, i)] += 1
            # candidate losses for this graph
            inf = influence(t, d)
            content = ~(km["self"] | km["section marker"] | km["punctuation"])
            tc, sc = t * content, s * content
            tc, sc = tc / tc.sum(1, keepdim=True).clamp(min=EPS), sc / sc.sum(1, keepdim=True).clamp(min=EPS)
            rc = jsd_terms(tc, sc).sum(dim=1)
            has = (t * content).sum(1) > 0.02
            call_rows = [i for i in d["pos"] if d["section"][i] == "Call"]
            v = {
                "every row, equal weight (trained full-matrix loss)": float(row.mean()),
                "output node + decision token (trained two-row loss)": float((row[d["out"]] + row[d["last"]]) / 2),
                "decision token row only": float(row[d["last"]]),
                "output node row only": float(row[d["out"]]),
                "rows of the Call section": float(row[call_rows].mean()),
                "every row, weighted by influence on the decision": float((inf * row).sum() / inf.sum()),
                "every row, content sources only": float(rc[has].mean()),
                "decision row, content sources only": float(rc[d["last"]]),
                "influence-weighted, content sources only": float((inf[has] * rc[has]).sum() / inf[has].sum()),
            }
            for k, x in v.items():
                cand[k].append(x)
                by_problem[k][c["problem"]].append(x)
        T, S, L = sum(tw.values()), sum(sw.values()), sum(lw.values())
        print(f"\n=== {name}: accuracy on these problems {acc:.3f} | mean loss {st.mean(g['loss'] for g in graphs):.4f} "
              f"(recomputed within {worst:.1e})")
        print(f"   {'source of the edge':22s} {'teacher wt':>10s} {'student wt':>10s} {'loss share':>10s} {'rel. diff':>9s} {'loss/wt':>8s}")
        for k in kinds:
            if tw[k] + sw[k] == 0:
                continue
            print(f"   {k:22s} {tw[k] / T:10.3f} {sw[k] / S:10.3f} {lw[k] / L:10.3f} {dw[k] / (tw[k] + sw[k]):9.3f} "
                  f"{(lw[k] / L) / max(1e-9, tw[k] / T):8.2f}")
        print(f"   {'edge weight (teacher)':22s} {'teacher wt':>10s} {'loss share':>10s} {'rel. diff':>9s}   (off-diagonal edges)")
        Tb, Lb = sum(bt.values()), sum(bl.values())
        for _, _, lab in bins:
            print(f"   {lab:22s} {bt[lab] / Tb:10.3f} {bl[lab] / Lb:10.3f} {bd[lab] / max(1e-9, bn[lab]):9.3f}")
        tot = sum(rows_loss.values())
        print("   target row: mean distance (share of the full-matrix loss, share of rows): " + " | ".join(
            f"{k} {rows_loss[k] / rows_n[k]:.4f} ({rows_loss[k] / tot:.2f}, {rows_n[k] / sum(rows_n.values()):.2f})"
            for k in ("Tools section", "Context section", "Request section", "Call section", "decision token", "output node")
            if rows_n[k]))
        Td, Sd, Ld = sum(dt.values()), sum(ds.values()), sum(dl.values())
        print("   decision row alone, by source (teacher wt / student wt / share of the row's distance): " + " | ".join(
            f"{k} {dt[k] / Td:.2f}/{ds[k] / Sd:.2f}/{dl[k] / Ld:.2f}" for k in kinds if dt[k] + ds[k] > 0))
        if src_t:
            line = (f"   decision row, weight on the tokens the answer comes from: teacher {st.mean(src_t):.3f}, student "
                    f"{st.mean(src_s):.3f} ({len(src_t)} graphs)")
            if cut_ok is not None:
                good = [s_ for s_, ok in zip(src_s, src_ok) if ok]
                bad = [s_ for s_, ok in zip(src_s, src_ok) if not ok]
                deficit = [t_ - s_ for t_, s_ in zip(src_t, src_s)]
                line += (f" | student when its token is right {st.mean(good) if good else float('nan'):.3f} ({len(good)}), "
                         f"wrong {st.mean(bad) if bad else float('nan'):.3f} ({len(bad)}) | AUC of the shortfall for wrong "
                         f"{auc([x for x, ok in zip(deficit, src_ok) if not ok], [x for x, ok in zip(deficit, src_ok) if ok]):.2f}")
            print(line)
        n_bad = "" if cut_ok is None else f" ({sum(not ok for ok in cut_ok)} of {len(cut_ok)} decisions wrong)"
        print(f"   {'candidate loss':52s} {'mean':>8s} {'AUC wrong call':>15s} {'AUC wrong decision':>19s}{n_bad}")
        for k, x in cand.items():
            a = b_ = float("nan")
            if hits:
                per = {p: st.mean(vs) for p, vs in by_problem[k].items()}
                a = auc([x_ for p, x_ in per.items() if not hits[p]], [x_ for p, x_ in per.items() if hits[p]])
            if cut_ok is not None:
                b_ = auc([x_ for x_, ok in zip(x, cut_ok) if not ok], [x_ for x_, ok in zip(x, cut_ok) if ok])
            print(f"   {k:52s} {st.mean(x):8.4f} {a:15.2f} {b_:19.2f}")
        if cut_ok is not None and CUT is not None:
            kl = CUT["models"][name]["kl"]
            print(f"   {'KD loss at the decision token (reference)':52s} {st.mean(kl):8.4f} {'':15s} "
                  f"{auc([x_ for x_, ok in zip(kl, cut_ok) if not ok], [x_ for x_, ok in zip(kl, cut_ok) if ok]):19.2f}")
    return dump, desc


def part3(dump_all, desc_all, path_last):
    dump_last = torch.load(path_last, map_location="cpu", weights_only=False)
    print(f"\n########## output node: every position (all-rows dump) against the last token only ({path_last.split('/')[-1]})")
    for label, dump in (("ALL positions", dump_all), ("LAST token only", dump_last)):
        cuts = dump["cuts"]
        desc = [describe(c) for c in cuts]
        print(f"\n--- output node from {label}: {len(cuts)} graphs")
        who = [("teacher", [c["members"] for c in cuts])] + [
            (name, [g["members"] for g in m["graphs"]]) for name, m in dump["models"].items()]
        for name, mems in who:
            at_last, overlap, dist = [], [], collections.Counter()
            for mem in mems:
                if not mem or "output" not in mem or "last" not in mem:
                    continue
                o, l = mem["output"], mem["last"]
                p_last = int(l[0, 1])
                at_last.append(float((o[:, 1] == p_last).float().mean()))
                lset = {tuple(x) for x in l.tolist()}
                overlap.append(sum(tuple(x) in lset for x in o.tolist()))
                for p in o[:, 1].tolist():
                    back = p_last - p
                    dist["decision token" if back == 0 else ("1-5 back" if back <= 5 else ("6-20 back" if back <= 20 else "further back"))] += 1
            n = sum(dist.values())
            if at_last:
                print(f"   {name:8s} output-node neurons at the decision token: {st.mean(at_last):.2f} | shared with the decision "
                      f"token's own node: {st.mean(overlap):.1f} of 100 | by distance: "
                      + ", ".join(f"{k} {v / n:.2f}" for k, v in dist.most_common()))
        # what the teacher's output row reads, and how it relates to the decision row
        src_share, src_chance, top3, first2, mark, red = [], [], [], [], [], []
        by_kind = collections.defaultdict(list)
        for c, d in zip(cuts, desc):
            t = shares(c["W_T"])
            row = t[d["out"]].clone()
            row[d["out"]] = 0.0
            row = row / row.sum().clamp(min=EPS)
            order = torch.argsort(row, descending=True).tolist()
            if d["src"]:
                sh = float(row[sorted(d["src"])].sum())
                src_share.append(sh)
                src_chance.append(len(d["src"]) / max(1, len(d["pos"]) - 1))
                top3.append(min(order.index(j) for j in d["src"]) < 3)
                by_kind[d["kind"]].append((sh, min(order.index(j) for j in d["src"]) < 3))
            first2.append(float(row[d["pos"][0]] + row[d["pos"][1]]))
            mark.append(float(row[sorted(d["marker"])].sum()))
            dec = t[d["last"]]
            red.append(float(jsd_terms(t[d["out"]], dec).sum()))
        print(f"   teacher output row: on the tokens the answer comes from {st.mean(src_share):.3f} (chance {st.mean(src_chance):.3f}), "
              f"among its top 3 sources in {100 * st.mean(top3):.0f}% | on the first two tokens {st.mean(first2):.3f} | on section "
              f"markers {st.mean(mark):.3f}")
        print("      by decision: " + " | ".join(
            f"{k}: {st.mean(x[0] for x in v):.3f}, top 3 in {100 * st.mean(x[1] for x in v):.0f}% ({len(v)})" for k, v in by_kind.items()))
        print(f"   teacher output row against the teacher's own decision-token row (JSD, 0 = same row): {st.mean(red):.3f}")
        # does the output row change with the decision? consecutive cuts of one problem, on the nodes they share
        chg_out, chg_dec = [], []
        for a in range(len(cuts) - 1):
            ca, cb = cuts[a], cuts[a + 1]
            if ca["problem"] != cb["problem"]:
                continue
            da, db = desc[a], desc[a + 1]
            n = len(da["pos"])
            if db["b"][:n] != da["b"][:n] or n < 5:
                continue
            ta, tb = shares(ca["W_T"]), shares(cb["W_T"])
            ra, rb = ta[da["out"]][:n], tb[db["out"]][:n]
            if float(ra.sum()) <= 0 or float(rb.sum()) <= 0:
                continue
            chg_out.append(float(jsd_terms(ra / ra.sum(), rb / rb.sum()).sum()))
            qa, qb = ta[da["last"]][:n], tb[db["last"]][:n]
            if float(qa.sum()) > 0 and float(qb.sum()) > 0:
                chg_dec.append(float(jsd_terms(qa / qa.sum(), qb / qb.sum()).sum()))
        if chg_out:
            print(f"   same prompt, next decision (shared sources only): output row moves by {st.mean(chg_out):.3f}, the decision "
                  f"token's row by {st.mean(chg_dec):.3f} ({len(chg_out)} pairs)")
        # teacher-student distance of the two rows, and whether it separates wrong from right
        print(f"   {'model':6s} {'output row':>10s} {'AUC':>5s} {'decision row':>12s} {'AUC':>5s} {'two-row mean':>12s} {'AUC':>5s}")
        for name, m in dump["models"].items():
            hits = m.get("hits")
            o, l = collections.defaultdict(list), collections.defaultdict(list)
            for c, d, g in zip(cuts, desc, m["graphs"]):
                J = jsd_terms(shares(c["W_T"]), shares(g["W_S"])).sum(dim=1)
                o[c["problem"]].append(float(J[d["out"]]))
                l[c["problem"]].append(float(J[d["last"]]))
            po = {p: st.mean(v) for p, v in o.items()}
            pl = {p: st.mean(v) for p, v in l.items()}
            pb = {p: 0.5 * (po[p] + pl[p]) for p in po}

            ok = cut_hits(name, cuts)
            if ok is not None:                 # per decision instead of per call
                flat_o = [float(jsd_terms(shares(c["W_T"]), shares(g["W_S"])).sum(dim=1)[d["out"]])
                          for c, d, g in zip(cuts, desc, m["graphs"])]
                flat_l = [float(jsd_terms(shares(c["W_T"]), shares(g["W_S"])).sum(dim=1)[d["last"]])
                          for c, d, g in zip(cuts, desc, m["graphs"])]

                def cut_auc(v):
                    return auc([x for x, h in zip(v, ok) if not h], [x for x, h in zip(v, ok) if h])
                print(f"   {name:6s} per decision: AUC wrong, output row {cut_auc(flat_o):.2f}, decision row {cut_auc(flat_l):.2f}, "
                      f"two-row mean {cut_auc([0.5 * (a + b) for a, b in zip(flat_o, flat_l)]):.2f}")

            def a_(per):
                return auc([x for p, x in per.items() if not hits[p]], [x for p, x in per.items() if hits[p]]) if hits else float("nan")
            print(f"   {name:6s} {st.mean(po.values()):10.4f} {a_(po):5.2f} {st.mean(pl.values()):12.4f} {a_(pl):5.2f} "
                  f"{st.mean(pb.values()):12.4f} {a_(pb):5.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        import json
        CUT = json.load(open(sys.argv[3]))
    dump_all, desc_all = part1_2(sys.argv[1])
    if len(sys.argv) > 2:
        part3(dump_all, desc_all, sys.argv[2])

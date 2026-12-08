"""Two-hop decisions: what the teacher's graph shows on the decision row and on intermediate rows, and
whether intermediate rows flag student errors beyond the last-token rows. All-rows dump, CPU."""
import json, sys, collections, numpy as np, torch
import graph_edges as G
from graph_edges_ci import masked, auc
FILL = {"Tools", "Context", "Request", "Call", ":", ".", ",", ")", ");", ")\n", ".\n", "'s", " is", "<|im_end|>"}
d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cut = json.load(open(sys.argv[2]))
def kind(c):
    p = c["prompt"]
    if "(" not in p.split("Call:")[-1]: return "tool"
    req = p.split("Request:")[1].split("\n")[0]
    g = c["answer"].strip().split(",")[0].split(")")[0].strip()
    if g.isdigit(): return "number"
    if g and g in req: return "copy"
    return "two-hop" if "manager" in req else "one-hop"
kinds = [kind(c) for c in d["cuts"]]
print("kinds", collections.Counter(kinds))
models = [m for m in d["models"] if m != "raw"]
print("\ndecisions right by kind: " + " | ".join(f"{k}: " + " ".join(f"{m} {np.mean([cut['models'][m]['hit'][i] for i, kk in enumerate(kinds) if kk == k]):.2f}" for m in ['raw'] + models) for k in ("two-hop", "one-hop", "tool")))
# teacher structure on two-hop cuts
role_w = collections.defaultdict(list); inter = collections.defaultdict(list)
vals = {m: collections.defaultdict(list) for m in d["models"]}
for n, c in enumerate(d["cuts"]):
    ds = G.describe(c); K = ds["K"]; b = ds["b"]; sec = ds["section"]
    t = G.shares(c["W_T"])
    content = torch.tensor([j not in (ds["last"], ds["out"]) and b[j] not in FILL for j in range(K)])
    req = [i for i in ds["pos"] if sec[i] == "Request" and b[i] not in FILL and b[i].strip() not in ("Request",)]
    call = [i for i in ds["pos"][:-1] if sec[i] == "Call" and b[i] not in FILL]
    inf = G.influence(t, ds)
    if kinds[n] == "two-hop":
        p = c["prompt"]; reqtxt = p.split("Request:")[1].split("\n")[0]
        ans = G.alnum((c["answer"].strip().split(",")[0].split(")")[0]))
        # subject = the name before "'s manager" in the request; bridge = the name after "<subject>'s manager is"
        import re
        m = re.search(r"(\w+)'s manager", reqtxt)
        subj = m.group(1) if m else None
        ctx = p.split("Context:")[1].split("\n")[0]
        mb = re.search(rf"{subj}'s manager is (\w+)", ctx) if subj else None
        bridge = mb.group(1) if mb else None
        ctx_pos = [i for i in ds["pos"] if sec[i] == "Context"]
        def toks(name, where): return [i for i in where if name and G.alnum(b[i]) == name]
        row = t[ds["last"]]
        tot = float(row[content].sum())
        ans_src = [i for i in ctx_pos if ans and (G.alnum(b[i]) == ans or (len(G.alnum(b[i])) >= 2 and ans.startswith(G.alnum(b[i]))))]
        groups = {"answer token in context": ans_src, "bridge name in context": toks(bridge, ctx_pos), "subject name in context": toks(subj, ctx_pos),
                  "request: subject name": toks(subj, req), "request: manager": [i for i in req if b[i].strip() == "manager"],
                  "request: other content": [i for i in req if G.alnum(b[i]) != subj and b[i].strip() != "manager"], "call tokens": call}
        for g, idx in groups.items():
            role_w[g].append(float(row[idx].sum()) / tot if idx else np.nan)
        role_w["(share of row on content sources)"].append(tot)
        # intermediate rows: where do request rows read from
        for r in req:
            rr = t[r]; tt = float(rr[content].sum())
            if tt <= 0: continue
            key = "request row '" + ("subject" if G.alnum(b[r]) == subj else "manager" if b[r].strip() == "manager" else "other") + "'"
            inter[key + " <- bridge name in context"].append(float(rr[toks(bridge, ctx_pos)].sum()) / tt)
            inter[key + " <- subject name in context"].append(float(rr[toks(subj, ctx_pos)].sum()) / tt)
            inter[key + " <- answer token in context"].append(float(rr[[i for i in ans_src if i < r]].sum()) / tt)
            inter[key + " | influence on the decision"].append(float(inf[r]))
        for i in ans_src:
            inter["answer-token row | influence on the decision"].append(float(inf[i]))
    for m in d["models"]:
        s = G.shares(d["models"][m]["graphs"][n]["W_S"])
        def rows_dist(rows, w=None):
            v = [masked(t[r], s[r], content) for r in rows]
            if not v: return np.nan
            return float(np.average(v, weights=None if w is None else [float(inf[r]) for r in rows]))
        vals[m]["decision row"].append(masked(t[ds["last"]], s[ds["last"]], content))
        vals[m]["request rows (content tokens)"].append(rows_dist(req))
        vals[m]["request rows, influence-weighted"].append(rows_dist(req, True))
        vals[m]["call rows before the decision"].append(rows_dist(call))
        top = [int(i) for i in torch.argsort(inf, descending=True) if int(i) not in (ds["last"], ds["out"])][:5]
        vals[m]["5 rows the decision reads most"].append(rows_dist(top))
        vals[m]["decision + request rows"].append(np.nanmean([vals[m]["decision row"][-1], vals[m]["request rows (content tokens)"][-1]]))
print("\nteacher, two-hop decisions: share of the decision row's content weight by source role (mean)")
for g, v in role_w.items(): print(f"  {g:38s} {np.nanmean(v):.3f}")
print("teacher, two-hop decisions: request-token rows (share of their content weight) and influence")
for g, v in sorted(inter.items()): print(f"  {g:62s} {np.nanmean(v):.3f}  (n {len(v)})")
two = np.array([k == "two-hop" for k in kinds])
print("\ncontent-source distance to the teacher, two-hop decisions: mean by model | AUC for a wrong decision (two-hop only)")
for name in vals[models[0]]:
    out = []
    for m in d["models"]:
        x = np.array(vals[m][name], dtype=float)[two]; w = ~np.array(cut["models"][m]["hit"], dtype=bool)[two]
        ok = ~np.isnan(x)
        out.append(f"{m} {np.nanmean(x):.4f} / {auc(x[ok], w[ok]):.2f}")
    print(f"  {name:36s} " + " | ".join(out))

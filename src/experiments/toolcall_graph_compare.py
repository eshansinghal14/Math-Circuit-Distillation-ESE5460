"""Do students' decision-token graphs route like the teacher's on test prompts, and does that track their errors?

Reads the files experiments/dump_decision_graphs.py writes (one per model, same cuts) and, cut by cut, compares
each model's two scored rows (output node, last token) with the teacher's: the |.|-normalised inbound shares,
aligned by supernode label, compared by Jensen-Shannon divergence. Per model:
  * accuracy of its greedy call; mean routing JSD to the teacher (last row, output row)
  * AUC of a prompt's mean routing JSD for "this call is wrong" (0.5 = no information)
  * lookup routing (last row): for argument values read from the context, the per-token routing on the fact(s)
    holding the gold value vs on the distractor facts (median ratio, share of decisions where it is higher); split
    by whether the model's call is right
  * the same for tool names: the gold tool's signature vs the other tools'

    python -m experiments.toolcall_graph_compare <dump dir> [--labels teacher untrained kd100 grad100]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.toolcall_routing_content import chain_facts, spans  # noqa: E402
from graph_loss.graph import occurrence_labels  # noqa: E402


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["entries"], d["__meta__"]


def rows(ent):
    """{"output": {label: share}, "last": {label: share}} from one cached entry."""
    labels = [(l[0] if l else "") for l in ent["labels"]]
    A = ent["adj"].float().abs()
    pos = [i for i, l in enumerate(labels) if l.startswith("pos:")]
    out = {}
    for name, i in (("output", labels.index("dla") if "dla" in labels else None), ("last", pos[-1] if pos else None)):
        if i is None:
            continue
        r = A[i]
        s = float(r.sum())
        if s > 0:
            out[name] = {labels[j]: float(r[j]) / s for j in range(len(labels)) if float(r[j]) > 0}
    return out


def jsd(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}
    kl = lambda a: sum(a[k] * math.log(a[k] / m[k]) for k in a if a[k] > 0)  # noqa: E731
    return 0.5 * kl(p) + 0.5 * kl(q)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg))


def lookup_stats(tok, cut, ent):
    """(kind, gold per-token share, distractor per-token share) in the last row, or None."""
    if "\nCall:" not in cut or "Context:" not in cut:
        return None
    r = rows(ent).get("last")
    if not r:
        return None
    enc = tok(cut, add_special_tokens=False, return_offsets_mapping=True)
    labs = occurrence_labels(tok, enc["input_ids"], "pos")
    sp = spans(cut)
    call_prefix = cut[sp["call"][0] + len("Call:"):]
    remainder = str(ent["answer"])
    request = cut[sp["request"][0]:sp["request"][1]]
    if "(" not in call_prefix:
        gold = (call_prefix.strip() + remainder).split("(")[0].strip()
        units = [(name, s, t) for name, s, t in sp["tools"]]
        kind = "tool"
        golds = {gold}
    else:
        value = re.split(r"[,)]", remainder, 1)[0].strip()
        chain, hops = chain_facts(value, sp["facts"], request)
        if not hops:
            return None
        units = [(i, s, t) for i, (_, s, t) in enumerate(sp["facts"])]
        kind = f"value{hops}"
        golds = set(chain)
    per = {}
    for p, (a, b) in enumerate(enc["offset_mapping"]):
        mid = (a + b) / 2
        for u, s, t in units:
            if s <= mid < t:
                m, n = per.get(u, (0.0, 0))
                per[u] = (m + r.get(labs[p], 0.0), n + 1)
    g = [per[u] for u in golds if u in per]
    o = [v for u, v in per.items() if u not in golds]
    if not g or not o:
        return None
    return kind, sum(m for m, _ in g) / sum(n for _, n in g), sum(m for m, _ in o) / sum(n for _, n in o)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dump_dir")
    ap.add_argument("--labels", nargs="+", default=["teacher", "untrained", "kd100", "grad100"])
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    dumps = {l: load(os.path.join(args.dump_dir, f"{l}.pt")) for l in args.labels
             if os.path.exists(os.path.join(args.dump_dir, f"{l}.pt"))}
    t_ent, t_meta = dumps["teacher"]
    summary = {}
    for label, (ent, meta) in dumps.items():
        calls = meta["calls"]
        per_prompt = {}
        for cut, e in ent.items():
            if cut not in t_ent:
                continue
            a, b = rows(e), rows(t_ent[cut])
            d = {k: jsd(a[k], b[k]) for k in ("output", "last") if k in a and k in b}
            per_prompt.setdefault(meta["cut_of"][cut], []).append(d)
        res = {"accuracy": meta["accuracy"], "n_prompts": len(calls)}
        for k in ("last", "output"):
            v = {p: st.mean(x[k] for x in ds if k in x) for p, ds in per_prompt.items() if any(k in x for x in ds)}
            res[f"jsd_{k}"] = st.mean(v.values()) if v else float("nan")
            if label != "teacher":
                res[f"auc_wrong_{k}"] = auc([x for p, x in v.items() if not calls[p]["right"]],
                                            [x for p, x in v.items() if calls[p]["right"]])
        look = {}
        for cut, e in ent.items():
            s = lookup_stats(tok, cut, e)
            if s is None:
                continue
            kind, g, o = s
            right = calls[meta["cut_of"][cut]]["right"]
            look.setdefault(kind, []).append((g, o, right))
        for kind, v in sorted(look.items()):
            res[f"look_{kind}"] = {
                "n": len(v), "median_ratio": st.median(g / o for g, o, _ in v if o > 0),
                "gold_higher": st.mean(g > o for g, o, _ in v),
                "gold_higher_when_right": st.mean(g > o for g, o, r in v if r) if any(r for *_, r in v) else None,
                "gold_higher_when_wrong": st.mean(g > o for g, o, r in v if not r) if any(not r for *_, r in v) else None}
        summary[label] = res
        print(f"\n== {label}: accuracy {res['accuracy']:.3f} ({res['n_prompts']} prompts) | routing JSD to teacher "
              f"last {res['jsd_last']:.4f}, output {res['jsd_output']:.4f}"
              + (f" | AUC wrong: last {res['auc_wrong_last']:.2f}, output {res['auc_wrong_output']:.2f}"
                 if label != "teacher" else ""))
        for kind in sorted(k for k in res if k.startswith("look_")):
            r = res[kind]
            wr = lambda x: "-" if x is None else f"{x:.0%}"  # noqa: E731
            print(f"   {kind[5:]:7s} n {r['n']:4d} | gold vs distractor per token: median {r['median_ratio']:.2f}x, "
                  f"higher in {r['gold_higher']:.0%} (calls right {wr(r['gold_higher_when_right'])}, "
                  f"wrong {wr(r['gold_higher_when_wrong'])})")
    out = os.path.join(args.dump_dir, "compare.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

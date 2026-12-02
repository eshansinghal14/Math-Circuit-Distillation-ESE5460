"""Where does KD's gradient go, versus where the teacher's graph routes? Per decision token, on the same prompts.

Reads experiments/kd_grad_tokens.py's output (per-token gradient of KL(teacher || student) at the decision position)
and the teacher-target caches the cuts came from (the teacher's supergraph at the same decisions). For decisions whose
argument value is looked up in the context, both are reduced to the same statistic: per-token mass on the fact(s)
holding the gold value versus on the distractor facts (median ratio, share of decisions where the facts get more),
plus the share of all prompt mass on the facts, the distractors, the request and the last 8 tokens.

    python -m experiments.kd_grad_vs_routing results/graph_diag/kd_grad_tokens.json <cache.pt> [<cache.pt> ...]
"""
from __future__ import annotations

import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.toolcall_routing_content import chain_facts, spans  # noqa: E402
from graph_loss.graph import occurrence_labels  # noqa: E402
from graph_loss.training import _load_cache_file  # noqa: E402


def token_kinds(tok, prompt):
    """Per token: ('chain' | 'other_fact' | 'request' | 'tools' | 'call' | 'template'), or None if not a lookup."""
    sp = spans(prompt)
    call_prefix = prompt[sp["call"][0] + len("Call:"):]
    if "(" not in call_prefix:
        return None
    return sp, call_prefix


def main() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    d = json.load(open(sys.argv[1]))
    entries = {}
    for p in sys.argv[2:]:
        entries.update(_load_cache_file(p)[0])
    cuts = d["cuts"]
    sources = {"teacher routing (last row)": None}
    sources.update({f"KD gradient, {lab} ({m})": (lab, m) for lab in d["models"] for m in ("resid", "gxa")})
    stats = {k: [] for k in sources}
    for i, c in enumerate(cuts):
        prompt, answer = c["prompt"], c["answer"]
        if "\nCall:" not in prompt or "Context:" not in prompt:
            continue
        sp = spans(prompt)
        call_prefix = prompt[sp["call"][0] + len("Call:"):]
        if "(" not in call_prefix:
            continue
        value = re.split(r"[,)]", answer, 1)[0].strip()
        request = prompt[sp["request"][0]:sp["request"][1]]
        chain, hops = chain_facts(value, sp["facts"], request)
        if not hops:
            continue
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        n = len(offs)
        kind = []
        for a, b in offs:
            mid = (a + b) / 2
            k = "template"
            if mid >= sp["call"][0]:
                k = "call"
            elif sp["request"][0] <= mid < sp["request"][1]:
                k = "request"
            for j, (_, s, t) in enumerate(sp["facts"]):
                if s <= mid < t:
                    k = "chain" if j in chain else "other_fact"
            kind.append(k)
        # teacher routing per token (last-token row of the cached supergraph)
        ent = entries.get(prompt)
        vecs = {}
        if ent is not None:
            labels = [(l[0] if l else "") for l in ent["labels"]]
            pos_of = {lab: p for p, lab in enumerate(occurrence_labels(tok, enc["input_ids"], "pos")) if lab}
            pos_cols = [i_ for i_, l in enumerate(labels) if l.startswith("pos:")]
            row = ent["adj"][pos_cols[-1]].float().abs()
            v = [0.0] * n
            for j, l in enumerate(labels):
                if l in pos_of:
                    v[pos_of[l]] += float(row[j])
            vecs["teacher routing (last row)"] = v
        for name, src in sources.items():
            if src is None:
                continue
            lab, m = src
            r = d["models"][lab][i]
            if len(r[m]) != n:
                continue
            vecs[name] = r[m]
        for name, v in vecs.items():
            v = list(v[: n - 1]) + [0.0]  # drop the attributed (last) position itself
            tot = sum(v) or 1.0
            ch = [v[p] for p in range(n) if kind[p] == "chain"]
            ot = [v[p] for p in range(n) if kind[p] == "other_fact"]
            if not ch or not ot:
                continue
            stats[name].append({
                "ratio": (sum(ch) / len(ch)) / max(sum(ot) / len(ot), 1e-12),
                "facts_share": sum(ch) / tot, "distract_share": sum(ot) / tot,
                "request_share": sum(v[p] for p in range(n) if kind[p] == "request") / tot,
                "recent8_share": sum(v[max(0, n - 9):n - 1]) / tot,
                "hops": hops})
    tshare = None
    print(f"{'source':38s} {'n':>4s} {'facts/distr per tok':>20s} {'facts win':>9s} | share: facts  distract  request  last-8")
    summary = {}
    for name, rs in stats.items():
        if not rs:
            continue
        med = st.median(r["ratio"] for r in rs)
        win = st.mean(r["ratio"] > 1 for r in rs)
        row = {k: st.mean(r[k] for r in rs) for k in ("facts_share", "distract_share", "request_share", "recent8_share")}
        summary[name] = {"n": len(rs), "median_ratio": med, "facts_win": win, **row}
        print(f"{name:38s} {len(rs):4d} {med:20.2f} {win:9.0%} | {row['facts_share']:12.3f} {row['distract_share']:9.3f} "
              f"{row['request_share']:8.3f} {row['recent8_share']:7.3f}")
    out = os.path.join(os.path.dirname(sys.argv[1]), "kd_grad_vs_routing.json")
    json.dump(summary, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

"""Does the teacher's attribution graph follow the lookup a tool call needs? Routing shares by kind of source token.

Reads cached teacher targets (graph_kd's teacher-target cache: one supergraph per decision token of a training
prompt, exactly what GRAD matches) and splits the two scored rows - the output (DLA) node's and the last token's
inbound shares - by the kind of prompt token each source supernode sits at:
    chain        the context sentence(s) the gold value is looked up from: the fact holding it ("Ben lives in
                 Lima.") and, for a two-hop request ("Eli's manager's city"), the link fact ("Eli's manager is Ben.")
    other_fact   every other context sentence (distractors: the same kinds of facts about other people)
    request      the request line
    tools        the tool list
    call         "Call:" and the call written so far
    template     section labels and newlines
Decisions are split into tool-name tokens and argument values; argument values into those read from the request
(0 lookups) and those read from the context (1 or 2 lookups). For a context value, if the graph describes the
lookup, the chain facts carry more routing per token than the distractor facts, which have the same form.
Reported: mean share and token share per kind, per-token lift (share / token share), the per-decision ratio of
chain to distractor per-token mass, and how often the chain wins. For tool names: per-token mass on the gold
tool's signature vs the other tools' signatures.

    python -m experiments.toolcall_routing_content <cache.pt> [<cache.pt> ...] [--tokenizer Qwen/Qwen2.5-0.5B-Instruct]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_loss.graph import occurrence_labels  # noqa: E402
from graph_loss.training import _load_cache_file  # noqa: E402

KINDS = ("chain", "other_fact", "request", "tools", "call", "template")


def spans(prompt: str):
    """Character spans of the prompt's parts: tool signatures, context sentences, request, call."""
    out = {"tools": [], "facts": [], "request": None, "call": None, "labels": []}
    t0 = prompt.index("Tools:")
    out["labels"].append((t0, t0 + len("Tools:")))
    line_end = prompt.index("\n", t0)
    for m in re.finditer(r"([A-Za-z_]+)\(([^)]*)\)", prompt[t0:line_end]):
        out["tools"].append((m.group(1), t0 + m.start(), t0 + m.end()))
    c0 = prompt.index("Context:")
    out["labels"].append((c0, c0 + len("Context:")))
    c_end = prompt.index("\nRequest:")
    for m in re.finditer(r"[^.]+\.", prompt[c0 + len("Context:"):c_end]):
        s = c0 + len("Context:") + m.start()
        out["facts"].append((m.group(0).strip(), s, s + len(m.group(0))))
    r0 = prompt.index("Request:")
    out["labels"].append((r0, r0 + len("Request:")))
    r_end = prompt.index("\nCall:")
    out["request"] = (r0 + len("Request:"), r_end)
    out["call"] = (r_end + 1, len(prompt))
    return out


def owner(sentence: str) -> str:
    w = sentence.split()[0]
    return w[:-2] if w.endswith("'s") else w


def word_in(text: str, w: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(w) + r"(?![\w])", text) is not None


def chain_facts(value: str, facts, request: str):
    """Indices of the facts a context value is looked up from, and the number of lookups (0 = from the request)."""
    holders = [i for i, (s, _, _) in enumerate(facts) if word_in(s, value) and owner(s) != value]
    if not holders:
        return [], 0
    i = holders[0]
    o = owner(facts[i][0])
    if word_in(request, o):
        return [i], 1
    for j, (s, _, _) in enumerate(facts):  # "X's manager is O." with X named in the request
        m = re.match(r"(\w+)'s manager is " + re.escape(o) + r"\b", s)
        if m and word_in(request, m.group(1)):
            return [i, j], 2
    return [i], 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    entries = {}
    for path in args.caches:
        e, _ = _load_cache_file(path)
        entries.update(e)
    print(f"{len(entries)} cached teacher graphs from {len(args.caches)} file(s)")

    rec = {"value_ctx": [], "value_req": [], "tool": []}
    skipped = 0
    for prompt, ent in entries.items():
        if "\nCall:" not in prompt or "Context:" not in prompt:
            skipped += 1
            continue
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        pos_of = {lab: p for p, lab in enumerate(occurrence_labels(tok, ids, "pos")) if lab}
        labels = [(l[0] if l else "") for l in ent["labels"]]
        cols = [pos_of.get(l) for l in labels]
        if sum(c is not None for c in cols) != len(ids):
            skipped += 1  # labels do not line up with this tokenisation
            continue
        sp = spans(prompt)
        call_prefix = prompt[sp["call"][0] + len("Call:"):]
        remainder = str(ent["answer"])
        in_name = "(" not in call_prefix
        kind_tok = ["template"] * len(ids)
        fact_of = [None] * len(ids)
        tool_of = [None] * len(ids)
        for p, (a, b) in enumerate(offs):
            mid = (a + b) / 2 if b > a else a
            if sp["call"][0] <= mid:
                kind_tok[p] = "call"
            elif sp["request"][0] <= mid < sp["request"][1]:
                kind_tok[p] = "request"
            for i, (_, s, t) in enumerate(sp["facts"]):
                if s <= mid < t:
                    kind_tok[p], fact_of[p] = "other_fact", i
            for name, s, t in sp["tools"]:
                if s <= mid < t:
                    kind_tok[p], tool_of[p] = "tools", name
            if any(s <= mid < t for s, t in sp["labels"]):
                kind_tok[p] = "template"
        request = prompt[sp["request"][0]:sp["request"][1]]
        if in_name:
            gold_tool = (call_prefix.strip() + remainder).split("(")[0].strip()
            group = "tool"
        else:
            value = re.split(r"[,)]", remainder, 1)[0].strip()
            if not value:
                skipped += 1
                continue
            chain, hops = chain_facts(value, sp["facts"], request)
            group = "value_ctx" if hops else "value_req"
            for p in range(len(ids)):
                if fact_of[p] in chain and kind_tok[p] == "other_fact":
                    kind_tok[p] = "chain"
        A = ent["adj"].float().abs()
        dla = labels.index("dla") if "dla" in labels else None
        last = max((c for c in cols if c is not None), default=None)
        last_col = cols.index(last) if last is not None else None
        r = {"hops": hops if not in_name else None, "n_facts": len(sp["facts"]), "rows": {}}
        for row_name, ri in (("output", dla), ("last", last_col)):
            if ri is None:
                continue
            row = A[ri].clone()
            if dla is not None:
                row[dla] = 0.0
            row = row / row.sum().clamp(min=1e-12)
            mass = {k: 0.0 for k in KINDS}
            per_fact, per_tool = {}, {}
            for j, c in enumerate(cols):
                if c is None:
                    continue
                mass[kind_tok[c]] += float(row[j])
                if fact_of[c] is not None:
                    per_fact[fact_of[c]] = per_fact.get(fact_of[c], 0.0) + float(row[j])
                if tool_of[c] is not None:
                    per_tool[tool_of[c]] = per_tool.get(tool_of[c], 0.0) + float(row[j])
            ntok = {k: kind_tok.count(k) for k in KINDS}
            entry = {"mass": mass, "ntok": ntok}
            if group == "value_ctx":
                chain_pt = mass["chain"] / max(ntok["chain"], 1)
                other_pt = mass["other_fact"] / max(ntok["other_fact"], 1) if ntok["other_fact"] else None
                entry.update(chain_per_tok=chain_pt, other_per_tok=other_pt)
            if group == "tool":
                ntool = {n: sum(1 for p in range(len(ids)) if tool_of[p] == n) for n in per_tool}
                if gold_tool in per_tool and len(per_tool) > 1:
                    g = per_tool[gold_tool] / ntool[gold_tool]
                    o = (sum(v for n, v in per_tool.items() if n != gold_tool)
                         / max(sum(v for n, v in ntool.items() if n != gold_tool), 1))
                    entry.update(gold_tool_per_tok=g, other_tool_per_tok=o)
            r["rows"][row_name] = entry
        rec[group].append(r)
    print(f"skipped {skipped}; decisions: " + ", ".join(f"{k} {len(v)}" for k, v in rec.items()))

    summary = {}
    for group, rs in rec.items():
        if not rs:
            continue
        summary[group] = {}
        print(f"\n== {group} ({len(rs)} decisions"
              + (f"; hops 1: {sum(r['hops'] == 1 for r in rs)}, 2: {sum(r['hops'] == 2 for r in rs)}" if group == "value_ctx" else "")
              + ") ==")
        print(f"   {'':16s}" + "".join(f"{k:>11s}" for k in KINDS))
        for row_name in ("output", "last"):
            got = [r["rows"][row_name] for r in rs if row_name in r["rows"]]
            share = {k: st.mean(g["mass"][k] for g in got) for k in KINDS}
            tshare = {k: st.mean(g["ntok"][k] / max(sum(g["ntok"].values()), 1) for g in got) for k in KINDS}
            print(f"   {row_name + ' share':16s}" + "".join(f"{share[k]:11.3f}" for k in KINDS))
            print(f"   {'token share':16s}" + "".join(f"{tshare[k]:11.3f}" for k in KINDS))
            print(f"   {'lift':16s}" + "".join(f"{(share[k] / tshare[k] if tshare[k] else float('nan')):11.2f}" for k in KINDS))
            s = {"share": share, "token_share": tshare}
            if group == "value_ctx":
                pairs = [(g["chain_per_tok"], g["other_per_tok"]) for g in got if g.get("other_per_tok")]
                if pairs:
                    ratio = st.median(c / o for c, o in pairs if o > 0)
                    win = st.mean(c > o for c, o in pairs)
                    print(f"   chain vs distractor facts, per token: median ratio {ratio:.2f}, chain higher in "
                          f"{win:.0%} of {len(pairs)} decisions")
                    s.update(chain_vs_other_median_ratio=ratio, chain_wins=win, n_pairs=len(pairs))
                    for h in (1, 2):
                        ph = [(g["chain_per_tok"], g["other_per_tok"]) for r, g in zip(rs, got)
                              if r["hops"] == h and g.get("other_per_tok")]
                        if ph:
                            print(f"     {h} lookup(s): median ratio {st.median(c / o for c, o in ph if o > 0):.2f}, "
                                  f"chain higher in {st.mean(c > o for c, o in ph):.0%} of {len(ph)}")
                            s[f"hops{h}"] = {"median_ratio": st.median(c / o for c, o in ph if o > 0),
                                             "wins": st.mean(c > o for c, o in ph), "n": len(ph)}
            if group == "tool":
                pairs = [(g["gold_tool_per_tok"], g["other_tool_per_tok"]) for g in got if "gold_tool_per_tok" in g]
                if pairs:
                    ratio = st.median(c / o for c, o in pairs if o > 0)
                    win = st.mean(c > o for c, o in pairs)
                    print(f"   gold tool vs other tools' signatures, per token: median ratio {ratio:.2f}, gold higher in "
                          f"{win:.0%} of {len(pairs)} decisions")
                    s.update(gold_vs_other_median_ratio=ratio, gold_wins=win, n_pairs=len(pairs))
            summary[group][row_name] = s
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"caches": args.caches, "n_graphs": len(entries), "summary": summary, "records": rec}, f, indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

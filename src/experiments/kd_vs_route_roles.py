"""KD gradient vs teacher routing by token role: answer value, chain path (names, relation words), distractor values
(the other candidate answers), distractor other tokens. Shares of all prompt mass (attributed position excluded)."""
import json
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from experiments.toolcall_routing_content import chain_facts, spans  # noqa: E402
from graph_loss.graph import occurrence_labels  # noqa: E402
from graph_loss.training import _load_cache_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
d = json.load(open(sys.argv[1]))
entries = {}
for p in sys.argv[2:]:
    entries.update(_load_cache_file(p)[0])
ROLES = ("answer value", "chain path", "distractor values", "distractor other", "request")
res = {}
for i, c in enumerate(d["cuts"]):
    prompt, answer = c["prompt"], c["answer"]
    if "\nCall:" not in prompt or "Context:" not in prompt:
        continue
    sp = spans(prompt)
    if "(" not in prompt[sp["call"][0] + len("Call:"):]:
        continue
    value = re.split(r"[,)]", answer, 1)[0].strip()
    chain, hops = chain_facts(value, sp["facts"], prompt[sp["request"][0]:sp["request"][1]])
    if not hops or prompt not in entries:
        continue
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offs, n = enc["offset_mapping"], len(enc["input_ids"])
    role = [None] * n
    for p, (a, b) in enumerate(offs):
        mid = (a + b) / 2
        if sp["request"][0] <= mid < sp["request"][1]:
            role[p] = "request"
        for j, (sent, s, t) in enumerate(sp["facts"]):
            if s <= mid < t:
                # the fact's value: its last word(s) after "is / in / at / owns / ..." = the final token span before "."
                last = re.search(r"(\S+)\.$", sent.strip())
                vs = s + sent.index(last.group(1)) if last else t
                is_val = mid >= vs
                if j in chain:
                    role[p] = "answer value" if (is_val and sent.strip().endswith(value + ".")) else "chain path"
                else:
                    role[p] = "distractor values" if is_val else "distractor other"
    ent = entries[prompt]
    labels = [(l[0] if l else "") for l in ent["labels"]]
    pos_of = {lab: p for p, lab in enumerate(occurrence_labels(tok, enc["input_ids"], "pos")) if lab}
    pos_cols = [k for k, l in enumerate(labels) if l.startswith("pos:")]
    row = ent["adj"][pos_cols[-1]].float().abs()
    rout = [0.0] * n
    for j, l in enumerate(labels):
        if l in pos_of:
            rout[pos_of[l]] += float(row[j])
    vecs = {"teacher routing": rout}
    for lab in d["models"]:
        for m in ("resid", "gxa"):
            v = d["models"][lab][i][m]
            if len(v) == n:
                vecs[f"KD grad {lab} ({m})"] = v
    for name, v in vecs.items():
        v = list(v[: n - 1]) + [0.0]
        tot = sum(v) or 1.0
        res.setdefault(name, []).append({r_: sum(v[p] for p in range(n) if role[p] == r_) / tot for r_ in ROLES})
print(f"{'share of prompt mass':30s} " + " ".join(f"{r_:>18s}" for r_ in ROLES) + "   n")
for name, rs in res.items():
    print(f"{name:30s} " + " ".join(f"{st.mean(x[r_] for x in rs):18.3f}" for r_ in ROLES) + f" {len(rs):4d}")

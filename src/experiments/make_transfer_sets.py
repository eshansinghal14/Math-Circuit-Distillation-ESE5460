"""Test sets outside the training distribution, for students trained on toolcall_ctx2 (evaluation only).

    cd src && python experiments/make_transfer_sets.py [--n 500] [--bfcl-dir DIR]

Own variants of the tool-call task (same prompt format, written under DIR_ROOT/datasets, answer_type "call"):
  tcx_twohop_seen / tcx_twohop_unseen      every looked-up value takes two hops (training: p_two_hop of ctx2)
  tcx_threehop_seen / tcx_threehop_unseen  every looked-up value takes three hops ("Ava's manager's manager's city")
  tcx_newvals_unseen                       ctx2's mix on held-out tools, with cities, people and fact owners that
                                           never occur in any training prompt
  tcx_tools8_unseen                        ctx2's mix on held-out tools, eight listed tools instead of four
Public benchmark, converted to the same prompt format (DIR_ROOT/datasets/bfcl_<category>/test.json, rows with
the acceptable values of every parameter; graded by experiments/external_eval.py, not by eval_model):
  Berkeley Function Calling Leaderboard v4: simple_python, multiple, live_multiple; single-call questions
  whose acceptable argument values are all scalars.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import generate_tool_dataset as G  # noqa: E402
from utils import DIR_ROOT  # noqa: E402

NEW_POOLS = {
    "city": "Lagos Hanoi Tunis Perth Kyoto Riga Minsk Doha Accra Bogota Tampa Leeds Porto Turin Basel Kazan "
            "Dakar Lyon Cork Split Bergen Davao Macau Tbilisi".split(),
    "person": "Abel Bianca Cyrus Delia Ezra Fiona Gideon Hazel Ines Jonah Keira Lionel Mira Noel Odette Pavel "
              "Renee Silas Thea Ulric Vera Wyatt Xenia Yara".split(),
}
NEW_OWNERS = "Ansel Britt Cade Dara Enzo Faye Gray Hope Idris Jude Kai Lark Moss Nell Oren Pax Rhea Sage Tess Uri Vik Wren Yael Zane".split()
BFCL_URL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data"
BFCL_CATEGORIES = ("simple_python", "multiple", "live_multiple")


def chained_facts(hops: int):
    """context_facts with every lookup of a non-person kind taking ``hops`` hops (2 or 3)."""
    def context_facts(rng, params, values, fill, p_ref, p_two):
        owners = rng.sample(G.OWNERS, len(G.OWNERS))
        taken = {kind: {v for p, k in params for v in (values[p], fill["_" + p]) if k == kind} for _, kind in params}

        def draw(kind):
            v = rng.choice([x for x in G.POOLS[kind] if x not in taken.setdefault(kind, set())])
            taken[kind].add(v)
            return v

        manager = G.FACTS["person"][0]
        facts = []
        for p, kind in params:
            if kind not in G.FACTS or rng.random() >= p_ref:
                continue
            fact, ref = G.FACTS[kind]
            if kind == "person":           # a person is looked up in one hop, as in training
                o = owners.pop()
                facts += [fact.format(o=o, v=values[p]), fact.format(o=owners.pop(), v=draw(kind))]
                fill[p] = ref.format(o=o)
                continue
            chain = [owners.pop() for _ in range(hops)]          # o, manager, (manager's manager)
            for a, b in zip(chain, chain[1:]):
                facts.append(manager.format(o=a, v=b))
            facts.append(fact.format(o=chain[-1], v=values[p]))
            for shortcut in chain[:-1]:                          # stopping early gives a wrong value
                facts.append(fact.format(o=shortcut, v=draw(kind)))
            o2, m2 = owners.pop(), owners.pop()                  # another owner's chain
            facts += [manager.format(o=o2, v=m2), fact.format(o=m2, v=draw(kind))]
            fill[p] = ref.format(o=chain[0] + "'s manager" * (hops - 1))
        while len(facts) < 2:
            kind = rng.choice(sorted(G.FACTS))
            facts.append(G.FACTS[kind][0].format(o=owners.pop(), v=draw(kind)))
        rng.shuffle(facts)
        return facts
    return context_facts


def write_set(name: str, rows: list[dict], note: str) -> None:
    G.write(name, {"train": rows, "test": rows, "all": rows},
            {"answer_type": "call", "split": note, "transfer_set": True})
    print(f"{name}: {len(rows)} rows\n---\n{rows[0]['q_str']}{rows[0]['a_str']}\n")


def own_variants(n: int, seed: int) -> None:
    meta = json.load(open(os.path.join(DIR_ROOT, "datasets", "toolcall_ctx2", "meta.json")))
    p_ref, p_two = float(meta.get("p_ref", 0.8)), float(meta.get("p_two_hop", 0.3))
    print(f"toolcall_ctx2 was generated with p_ref {p_ref}, p_two_hop {p_two}")
    train_prompts = set()
    for ds in ("toolcall_ctx2", "toolcall_ctx2_unseen"):
        for split in ("train", "test"):
            train_prompts |= {r["q_str"] for r in json.load(open(os.path.join(DIR_ROOT, "datasets", ds, f"{split}.json")))}
    every = {**G.TRAIN_TOOLS, **G.UNSEEN_TOOLS}
    orig = (G.context_facts, dict(G.POOLS), list(G.OWNERS), G.N_LISTED)

    def make(name, targets, pool, note, must=None, **kw):
        """``must``: text the request has to contain (keeps only problems with a lookup of the stated depth)."""
        rng = random.Random(f"{seed}-{name}")
        seen, rows = set(train_prompts), []
        while len(rows) < n:
            q, a = G.sample(rng, targets, pool, context=True, **kw)
            if q in seen or (must and must not in q.split("Request:")[1]):
                continue
            seen.add(q)
            rows.append({"q_str": q, "a_str": a})
        write_set(name, rows, note)

    try:
        for hops, word in ((2, "twohop"), (3, "threehop")):
            G.context_facts = chained_facts(hops)
            must = "'s manager" * (hops - 1) + "'s "       # at least one lookup of this depth in the request
            make(f"tcx_{word}_seen", G.TRAIN_TOOLS, G.TRAIN_TOOLS, f"seen tools, every lookup {hops} hops",
                 must=must, p_ref=1.0, p_two=1.0)
            make(f"tcx_{word}_unseen", G.UNSEEN_TOOLS, every, f"held-out tools, every lookup {hops} hops",
                 must=must, p_ref=1.0, p_two=1.0)
        G.context_facts = orig[0]
        G.POOLS.update(NEW_POOLS)
        G.OWNERS[:] = NEW_OWNERS
        make("tcx_newvals_unseen", G.UNSEEN_TOOLS, every, "held-out tools, ctx2 mix, unseen cities / people / owners",
             p_ref=p_ref, p_two=p_two)
        G.POOLS.clear(); G.POOLS.update(orig[1]); G.OWNERS[:] = orig[2]
        G.N_LISTED = 8
        make("tcx_tools8_unseen", G.UNSEEN_TOOLS, every, "held-out tools, ctx2 mix, eight listed tools", p_ref=p_ref, p_two=p_two)
    finally:
        G.context_facts, G.N_LISTED = orig[0], orig[3]
        G.POOLS.clear(); G.POOLS.update(orig[1]); G.OWNERS[:] = orig[2]


def _scalar(v) -> bool:
    return isinstance(v, (str, int, float, bool))


def convert_bfcl(questions: list[dict], answers: list[dict]) -> list[dict]:
    """BFCL rows -> {"q_str", "name", "args": {param: [acceptable values]}, "required": [...]} in our prompt format.

    Kept: one user turn, one ground-truth call, every acceptable value a scalar ("" = may be omitted).
    The prompt lists each function as name(param, ...) in declared order, as the training prompts do;
    descriptions are dropped (the students never saw any).
    """
    truth = {a["id"]: a["ground_truth"] for a in answers}
    rows = []
    for q in questions:
        turns, gt = q["question"], truth.get(q["id"])
        if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0].get("role") != "user" or not gt or len(gt) != 1:
            continue
        (name, args), = gt[0].items()
        if not all(isinstance(vals, list) and vals and all(_scalar(v) for v in vals) for vals in args.values()):
            continue
        sigs = []
        for fn in q["function"]:
            props = (fn.get("parameters") or {}).get("properties") or {}
            sigs.append(f"{fn['name']}({', '.join(props)})")
        text = " ".join(str(turns[0][0]["content"]).split())
        rows.append({
            "id": q["id"],
            "q_str": f"Tools: {'; '.join(sigs)}\nRequest: {text}\nCall:",
            "name": name,
            "args": args,
            "required": [p for p, vals in args.items() if "" not in vals],
            "n_tools": len(sigs),
        })
    return rows


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bfcl(bfcl_dir: str | None) -> None:
    for cat in BFCL_CATEGORIES:
        if bfcl_dir:
            q, a = _read_jsonl(os.path.join(bfcl_dir, f"q_{cat}.json")), _read_jsonl(os.path.join(bfcl_dir, f"a_{cat}.json"))
        else:
            tmp = os.path.join(DIR_ROOT, "datasets", "_bfcl_raw")
            os.makedirs(tmp, exist_ok=True)
            paths = []
            for sub, tag in (("", "q"), ("possible_answer/", "a")):
                dst = os.path.join(tmp, f"{tag}_{cat}.json")
                if not os.path.isfile(dst):
                    urllib.request.urlretrieve(f"{BFCL_URL}/{sub}BFCL_v4_{cat}.json", dst)
                paths.append(dst)
            q, a = _read_jsonl(paths[0]), _read_jsonl(paths[1])
        rows = convert_bfcl(q, a)
        out = os.path.join(DIR_ROOT, "datasets", f"bfcl_{cat}")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "test.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
        print(f"bfcl_{cat}: kept {len(rows)} of {len(q)} questions -> {out}\n---\n{rows[0]['q_str']}  [{rows[0]['name']} {rows[0]['args']}]\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bfcl-dir", default=None, help="folder with q_<category>.json / a_<category>.json already downloaded")
    ap.add_argument("--only", choices=["own", "bfcl"], default=None)
    args = ap.parse_args()
    if args.only != "bfcl":
        own_variants(args.n, args.seed)
    if args.only != "own":
        bfcl(args.bfcl_dir)

"""Evaluate trained students on test sets outside the training distribution (no training).

    cd src && python -u experiments/external_eval.py --out <json> --models label=path [label=path ...]
           [--teacher label=path] [--limit 500] [--math-limit 300] [--skip-math]

Three groups, each scored for every model:
  tool-call sets in the training prompt format (toolcall_ctx2, toolcall_ctx2_unseen and the tcx_* variants of
    make_transfer_sets.py): eval_model's normalised exact match of the call;
  bfcl_* (Berkeley Function Calling Leaderboard, converted by make_transfer_sets.py): the generated first line
    is parsed as name(param: value, ...); "name" = the function is right, "call" = also every required
    parameter is given an acceptable value and no parameter is given an unacceptable one;
  gsm8k, svamp (general ability, chat prompt, last number of the reply): whether the short tool-call training
    changed anything unrelated to it;
  arc_challenge (--arc-limit > 0; AI2 ARC-Challenge test, chat prompt with lettered choices, the first choice
    letter of the reply): general knowledge and reasoning outside both tasks.
--own-sets picks the training-format sets (default: the tool-call ones; e.g. `clutrr clutrr_long` for the CLUTRR
students, or none), --skip-bfcl drops the BFCL group.
Models given as --models are loaded as students (float32 weights, bf16 autocast, as in training); labels of
the form <group>-s<seed> are averaged per group at the end.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (  # noqa: E402
    DIR_ROOT, PromptAnswerDataset, bos_in_eval, eval_model, load_data, load_model, set_bos_mode,
)
from training.utils import load_student, student_autocast  # noqa: E402

OWN_SETS = ("toolcall_ctx2", "toolcall_ctx2_unseen", "tcx_twohop_seen", "tcx_twohop_unseen", "tcx_threehop_seen",
            "tcx_threehop_unseen", "tcx_newvals_unseen", "tcx_tools8_unseen")
BFCL_SETS = ("bfcl_simple_python", "bfcl_multiple", "bfcl_live_multiple")
MATH_PROMPT = "{q}\n\nSolve the problem. Finish with a line of the form 'Answer: <number>'."
ARC_PROMPT = "{q}\n\n{choices}\n\nAnswer with the letter of the correct choice only."
_LETTER = re.compile(r"\b([A-E])\b")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    """Greedy continuations, longest prompts first, batch halved on out-of-memory; returned in input order."""
    # eval_model leaves the model in train mode; with gradient checkpointing on (load_student) a train-mode
    # generate drops the KV cache while still feeding one token a step, and everything after the first
    # token is garbage.
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: dict[int, str] = {}
    side, tok.padding_side = tok.padding_side, "left"
    bos = tok.bos_token or ""
    try:
        i = 0
        while i < len(order):
            idx = order[i:i + batch_size]
            batch = [prompts[j] for j in idx]
            enc = tok(batch, return_tensors="pt", padding=True,
                      add_special_tokens=bos_in_eval() and not (bos and batch[0].startswith(bos))).to(model.device)
            try:
                with student_autocast():
                    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            except torch.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                del enc
                torch.cuda.empty_cache()
                batch_size //= 2
                continue
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out.update(zip(idx, texts))
            i += len(idx)
    finally:
        tok.padding_side = side
    return [out[i] for i in range(len(prompts))]


def _norm(v) -> str:
    s = str(v).strip().strip("'\"").strip().lower()
    try:
        f = float(s.replace(",", ""))
        return repr(f)
    except ValueError:
        pass
    return {"true": "true", "false": "false"}.get(s, " ".join(s.split()))


def parse_call(text: str):
    """(name, {param: value}) from the first line 'name(p: v, q: w)'; (None, {}) when it does not parse."""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    m = re.match(r"([\w.\-]+)\((.*)\)?", line)
    if not m:
        return None, {}
    body = m.group(2).rstrip()
    if body.endswith(")"):
        body = body[:-1]
    args = {}
    for part in re.split(r",\s*(?=[\w.\-]+\s*:)", body):
        if ":" in part:
            k, v = part.split(":", 1)
            args[k.strip()] = v.strip()
    return m.group(1), args


def grade_bfcl(row: dict, text: str) -> tuple[bool, bool]:
    name, args = parse_call(text)
    if name != row["name"]:
        return False, False
    ok = all(p in args for p in row["required"])
    for p, v in args.items():
        ok = ok and p in row["args"] and _norm(v) in {_norm(a) for a in row["args"][p] if a != ""}
    return True, bool(ok)


def math_sets(limit: int) -> dict[str, list[tuple[str, float]]]:
    from datasets import load_dataset
    out = {}
    g = load_dataset("openai/gsm8k", "main", split="test")
    out["gsm8k"] = [(r["question"], float(r["answer"].split("####")[-1].strip().replace(",", ""))) for r in g.select(range(min(limit, len(g))))]
    s = load_dataset("ChilleD/SVAMP", split="test")
    out["svamp"] = [(f"{r['Body']} {r['Question']}", float(r["Answer"])) for r in s.select(range(min(limit, len(s))))]
    return out


def arc_set(limit: int) -> list[tuple[str, str]]:
    from datasets import load_dataset
    a = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    out = []
    for r in a.select(range(min(limit, len(a)))):
        labels = list(r["choices"]["label"])
        letters = [chr(ord("A") + i) for i in range(len(labels))]   # some items use 1-4: relabel as A-D
        choices = "\n".join(f"{l}. {t}" for l, t in zip(letters, r["choices"]["text"]))
        out.append((ARC_PROMPT.format(q=r["question"], choices=choices), letters[labels.index(r["answerKey"])]))
    return out


def arc_correct(text: str, gold: str) -> bool:
    m = _LETTER.search(text.strip())
    return bool(m) and m.group(1) == gold


def math_correct(text: str, gold: float) -> bool:
    tail = text.split("Answer:")[-1] if "Answer:" in text else text
    nums = _NUM.findall(tail)
    if not nums:
        return False
    pick = nums[0] if "Answer:" in text else nums[-1]
    try:
        return abs(float(pick.replace(",", "").rstrip(".")) - gold) < 1e-4
    except ValueError:
        return False


def evaluate(model, tok, args, math, arc=None) -> dict:
    res: dict[str, float] = {}
    for ds in args.own_sets:
        if not os.path.isfile(os.path.join(DIR_ROOT, "datasets", ds, "test.json")):
            continue
        _, test = load_data(ds, test_limit=args.limit)
        with student_autocast():
            res[ds] = eval_model(model, tok, PromptAnswerDataset(ds, test, tok), ds, 256, None)
        print(f"    {ds:24s} {res[ds]:.4f}  (n {len(test)})", flush=True)
    for ds in (() if args.skip_bfcl else BFCL_SETS):
        path = os.path.join(DIR_ROOT, "datasets", ds, "test.json")
        if not os.path.isfile(path):
            continue
        rows = json.load(open(path, encoding="utf-8"))[:args.bfcl_limit]
        texts = generate(model, tok, [r["q_str"] for r in rows], 64, 64)
        grades = [grade_bfcl(r, t) for r, t in zip(rows, texts)]
        res[ds + ":name"] = sum(g[0] for g in grades) / len(rows)
        res[ds + ":call"] = sum(g[1] for g in grades) / len(rows)
        multi = [g for r, g in zip(rows, grades) if r["n_tools"] > 1]
        if multi and len(multi) < len(rows):
            res[ds + ":name(2+ tools)"] = sum(g[0] for g in multi) / len(multi)
        print(f"    {ds:24s} name {res[ds + ':name']:.4f}  call {res[ds + ':call']:.4f}  (n {len(rows)}) | e.g. {texts[0][:70]!r}", flush=True)
    for ds, items in (math or {}).items():
        prompts = [tok.apply_chat_template([{"role": "user", "content": MATH_PROMPT.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True) for q, _ in items]
        texts = generate(model, tok, prompts, 320, 96)
        res[ds] = sum(math_correct(t, g) for t, (_, g) in zip(texts, items)) / len(items)
        print(f"    {ds:24s} {res[ds]:.4f}  (n {len(items)}) | e.g. ...{texts[0][-70:]!r}", flush=True)
    if arc:
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p, _ in arc]
        texts = generate(model, tok, prompts, 16, 96)
        res["arc_challenge"] = sum(arc_correct(t, g) for t, (_, g) in zip(texts, arc)) / len(arc)
        print(f"    {'arc_challenge':24s} {res['arc_challenge']:.4f}  (n {len(arc)}) | e.g. {texts[0][:40]!r}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--teacher", default=None, help="label=path, loaded as the teacher was (bf16)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--bfcl-limit", type=int, default=1000)
    ap.add_argument("--math-limit", type=int, default=300)
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--own-sets", nargs="*", default=list(OWN_SETS))
    ap.add_argument("--skip-bfcl", action="store_true")
    ap.add_argument("--arc-limit", type=int, default=0)
    args = ap.parse_args()
    set_bos_mode("on")
    math = None if args.skip_math else math_sets(args.math_limit)
    arc = arc_set(args.arc_limit) if args.arc_limit > 0 else None
    results: dict[str, dict] = {}
    if os.path.isfile(args.out):
        results = json.load(open(args.out))["models"]
    specs = ([("teacher", args.teacher)] if args.teacher else []) + [("student", s) for s in args.models]
    for kind, spec in specs:
        label, path = spec.split("=", 1)
        if label in results:
            print(f"{label}: already in {args.out}", flush=True)
            continue
        print(f"{label}  <- {path}", flush=True)
        model, tok = load_model(path) if kind == "teacher" else load_student(path, "float32")
        model.eval()
        results[label] = evaluate(model, tok, args, math, arc)
        del model
        torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"args": vars(args), "models": results}, open(args.out, "w"), indent=1)

    groups: dict[str, list[str]] = collections.defaultdict(list)
    for label in results:
        groups[re.sub(r"-s\d+$", "", label)].append(label)
    keys = [k for k in next(iter(results.values()))]
    print("\n" + f"{'set':34s}" + "".join(f"{g[:12]:>13s}" for g in groups))
    for k in keys:
        print(f"{k:34s}" + "".join(f"{sum(results[m].get(k, float('nan')) for m in ms) / len(ms):13.4f}" for ms in groups.values()))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Accuracy by number of hops on datasets whose rows carry "hops" (make_clutrr.py).

    cd src && python -u experiments/hop_acc.py --out <json> --datasets clutrr clutrr_long
           [--teacher label=path] [--models label=path ...] [--limit N]

Normalised exact match of the first generated line against a_str, as eval_model scores "text" datasets.
--teacher loads as the teacher is loaded (bf16); --models as students (float32 weights, bf16 autocast).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import DIR_ROOT, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student  # noqa: E402
from experiments.external_eval import generate  # noqa: E402


def norm(s: str) -> str:
    line = next((ln for ln in s.splitlines() if ln.strip()), "")
    return " ".join(line.strip().lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    set_bos_mode("on")
    results: dict[str, dict] = {}
    specs = ([("teacher", args.teacher)] if args.teacher else []) + [("student", s) for s in args.models]
    for kind, spec in specs:
        label, path = spec.split("=", 1)
        model, tok = load_model(path) if kind == "teacher" else load_student(path, "float32")
        model.eval()
        results[label] = {}
        for ds in args.datasets:
            rows = json.load(open(os.path.join(DIR_ROOT, "datasets", ds, "test.json"), encoding="utf-8"))[:args.limit]
            texts = generate(model, tok, [r["q_str"] for r in rows], 6, 128)
            by = "group" if len({r.get("group") for r in rows}) > 1 else "hops"
            hit: dict = collections.defaultdict(list)
            for r, t in zip(rows, texts):
                hit[r[by]].append(int(norm(t) == norm(r["a_str"])))
            res = {str(h): sum(v) / len(v) for h, v in sorted(hit.items())}
            res["all"] = sum(map(sum, hit.values())) / len(rows)
            res["n"] = {str(h): len(v) for h, v in sorted(hit.items())}
            results[label][ds] = res
            print(f"{label:14s} {ds:12s} all {res['all']:.4f} | " + "  ".join(f"{h}: {res[str(h)]:.3f}" for h in sorted(hit)), flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"args": vars(args), "models": results}, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

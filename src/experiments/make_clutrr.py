"""CLUTRR (kinship reasoning over a short story; Sinha et al. 2019) in the {q_str, a_str} format.

    cd src && python experiments/make_clutrr.py [--csv-dir DIR] [--test-per-hop 500]

Source: the gen_train234_test2to10 configuration (stories whose answer needs composing 2, 3 or 4 stated
relations in training; 2 to 10 in the official test). A row:

    Story: [Ashley]'s daughter, [Lillian], asked her mom to read her a story. [Nicholas]'s sister [Lillian] ...
    Question: [Nicholas] is the what of [Ashley]?
    Answer:                                                                   -> " son"

Written under DIR_ROOT/datasets, answer_type "text" (eval_model: normalised exact match of the first line):
  clutrr        the official train split (2-4 hops), cut into four disjoint parts:
                  test   --test-per-hop stories of each hop count (the official test has only 222 at those lengths)
                  train  --pool stories: the distillation pool (runs take --train-limit of them)
                  sft    everything else: what the teacher is fine-tuned on (sft.py --use-sft-split), so its soft
                         targets on the distillation stories are not memorised labels
  clutrr_val    --val stories, disjoint from all of the above: checkpoint / step selection, never reported
  clutrr_long   the official test stories of 5 to 10 hops (longer chains than any training story)
  clutrr_rob    the test split of the robustness configuration (rob_train_clean_23_test_all_23): 2-3 hop stories,
                clean or with one added fact that is supporting / irrelevant / disconnected ("group"); stories
                also present in clutrr's sft or train parts are dropped
Every row also carries "hops" (and clutrr_rob rows "group"); load_data ignores them, hop_acc.py reads them.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import random
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import DIR_ROOT  # noqa: E402

REPO = "https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/main/"
URL = REPO + "gen_train234_test2to10/"
ROB_URL = REPO + "rob_train_clean_23_test_all_23/test.csv"
NOISE = {"1": "clean", "2": "supporting", "3": "irrelevant", "4": "disconnected"}


def read(split: str, csv_dir: str | None) -> list[dict]:
    if csv_dir:
        path = os.path.join(csv_dir, f"{split}.csv")
    else:
        raw = os.path.join(DIR_ROOT, "datasets", "_clutrr_raw")
        os.makedirs(raw, exist_ok=True)
        path = os.path.join(raw, f"{split}.csv")
        if not os.path.isfile(path):
            urllib.request.urlretrieve(ROB_URL if split == "rob_test" else URL + f"{split}.csv", path)
    rows, seen = [], set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            a, b = ast.literal_eval(r["query"])
            story = " ".join(r["story"].split())
            q = f"Story: {story}\nQuestion: [{b}] is the what of [{a}]?\nAnswer:"
            if q in seen:
                continue
            seen.add(q)
            kind, hops = r["task_name"].split("_")[1].split(".")
            rows.append({"q_str": q, "a_str": " " + r["target_text"].strip(), "hops": int(hops), "group": NOISE.get(kind, kind)})
    return rows


def write(name: str, parts: dict, meta: dict) -> None:
    out = os.path.join(DIR_ROOT, "datasets", name)
    os.makedirs(out, exist_ok=True)
    for split, rows in parts.items():
        with open(os.path.join(out, f"{split}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    hops = {s: sorted({r["hops"] for r in rows}) for s, rows in parts.items()}
    print(f"{name}: " + ", ".join(f"{s} {len(rows)} (hops {hops[s]})" for s, rows in parts.items()))
    r = parts["test"][0]
    print(f"---\n{r['q_str']}{r['a_str']}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default=None, help="folder with train.csv / test.csv already downloaded")
    ap.add_argument("--test-per-hop", type=int, default=500)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--pool", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_all, official_test = read("train", args.csv_dir), read("test", args.csv_dir)
    rng = random.Random(args.seed)
    rng.shuffle(train_all)
    test, train, taken = [], [], {}
    for r in train_all:
        if taken.get(r["hops"], 0) < args.test_per_hop:
            taken[r["hops"]] = taken.get(r["hops"], 0) + 1
            test.append(r)
        else:
            train.append(r)
    val, train, sft = train[:args.val], train[args.val:args.val + args.pool], train[args.val + args.pool:]
    train_q = {r["q_str"] for r in val + train + sft}
    long = [r for r in official_test if r["hops"] >= 5 and r["q_str"] not in train_q]
    meta = {"answer_type": "text", "source": "CLUTRR v1, gen_train234_test2to10"}
    write("clutrr", {"train": train, "sft": sft, "test": test, "all": train + test},
          {**meta, "split": "official train split, disjoint parts: sft (teacher fine-tuning), train (distillation "
                            "pool), test (held out, 2-4 hops); validation stories are in clutrr_val"})
    write("clutrr_val", {"train": val, "test": val, "all": val},
          {**meta, "split": "validation stories from the official train split, disjoint from clutrr's sft / train / "
                            "test (train = test so load_data has a split)"})
    write("clutrr_long", {"train": long, "test": long, "all": long},
          {**meta, "split": "official test stories of 5-10 hops; never trained on (train = test so load_data has a split)"})
    try:
        rob = [r for r in read("rob_test", args.csv_dir) if r["q_str"] not in train_q]
    except (OSError, FileNotFoundError) as e:
        print(f"clutrr_rob skipped: {e}")
        return
    write("clutrr_rob", {"train": rob, "test": rob, "all": rob},
          {"answer_type": "text", "source": "CLUTRR v1, rob_train_clean_23_test_all_23 test split",
           "split": "robustness test stories (clean / supporting / irrelevant / disconnected added fact); never trained on"})


if __name__ == "__main__":
    main()

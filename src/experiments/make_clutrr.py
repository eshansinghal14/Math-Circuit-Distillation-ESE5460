"""CLUTRR (kinship reasoning over a short story; Sinha et al. 2019) in the {q_str, a_str} format.

    cd src && python experiments/make_clutrr.py [--csv-dir DIR] [--test-per-hop 500]

Source: the gen_train234_test2to10 configuration (stories whose answer needs composing 2, 3 or 4 stated
relations in training; 2 to 10 in the official test). A row:

    Story: [Ashley]'s daughter, [Lillian], asked her mom to read her a story. [Nicholas]'s sister [Lillian] ...
    Question: [Nicholas] is the what of [Ashley]?
    Answer:                                                                   -> " son"

Written under DIR_ROOT/datasets, answer_type "text" (eval_model: normalised exact match of the first line):
  clutrr        train = the official train split minus a held-out part; test = that part, --test-per-hop stories
                of each of 2, 3 and 4 hops (the official test has only 222 stories at those lengths)
  clutrr_long   the official test stories of 5 to 10 hops (longer chains than any training story)
Every row also carries "hops"; load_data ignores it, per-hop scoring reads it.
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

URL = "https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/main/gen_train234_test2to10/"


def read(split: str, csv_dir: str | None) -> list[dict]:
    if csv_dir:
        path = os.path.join(csv_dir, f"{split}.csv")
    else:
        raw = os.path.join(DIR_ROOT, "datasets", "_clutrr_raw")
        os.makedirs(raw, exist_ok=True)
        path = os.path.join(raw, f"{split}.csv")
        if not os.path.isfile(path):
            urllib.request.urlretrieve(URL + f"{split}.csv", path)
    rows, seen = [], set()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            a, b = ast.literal_eval(r["query"])
            story = " ".join(r["story"].split())
            q = f"Story: {story}\nQuestion: [{b}] is the what of [{a}]?\nAnswer:"
            if q in seen:
                continue
            seen.add(q)
            rows.append({"q_str": q, "a_str": " " + r["target_text"].strip(), "hops": int(r["task_name"].split(".")[1])})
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
    train_q = {r["q_str"] for r in train}
    long = [r for r in official_test if r["hops"] >= 5 and r["q_str"] not in train_q]
    meta = {"answer_type": "text", "source": "CLUTRR v1, gen_train234_test2to10"}
    write("clutrr", {"train": train, "test": test, "all": train + test},
          {**meta, "split": f"train = official train minus {len(test)} held-out stories; test = those (2-4 hops)"})
    write("clutrr_long", {"train": long, "test": long, "all": long},
          {**meta, "split": "official test stories of 5-10 hops; never trained on (train = test so load_data has a split)"})


if __name__ == "__main__":
    main()

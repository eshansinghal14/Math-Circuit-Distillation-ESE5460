"""Do pinned supernode memberships go stale as the student trains?

graph_kd --pin-student-membership chooses each prompt's student supernodes once, on a
frozen copy of the *untrained* student, and the graph loss is then always measured
through those neurons. If training moves the student's computation onto other
neurons, the pinned set stops describing it and the graph term pushes on neurons that
no longer matter, which would argue for re-selecting every 50-100 steps.

For a sample of decision-token cuts and each listed student (the untrained base is
always included), this reports:
  * graph loss vs the teacher through the PINNED membership (what training optimised),
  * graph loss vs the teacher through a membership selected FRESH on that student,
  * Jaccard overlap between the fresh and pinned member sets (scored supernodes - the
    DLA node and the last position - and all supernodes).
A graph-trained student whose pinned loss beats a KD student's but whose fresh loss
does not has fitted the pinned subset only (stale nodes); fresh ~= pinned means the
routing it learned is not tied to those neurons (a floor, not staleness).

Takes graph_kd's own arguments (same config as the training run, so the teacher-target
and membership caches are hit) plus:
    --check-student NAME=PATH   (repeatable) a final_checkpoint to score
    --n-cuts N                  cuts to sample (default 48)
    --cut-split test|train      which split the cuts come from (default test)
    --out PATH                  JSON with the per-cut numbers (relative to DIR_ROOT)

    cd src && python -m experiments.membership_check <graph_kd args...> \\
        --check-student graph600=/path/final_checkpoint --check-student kd600=/path/final_checkpoint
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import random
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_loss.graph import last_row_supernodes  # noqa: E402
from graph_loss.training import (  # noqa: E402
    _pinned_membership,
    _teacher_target_or_cached,
    compute_prompt_graph_loss,
)
from training.graph_kd import (  # noqa: E402
    GraphKDTrainer,
    build_parser,
    config_from_args,
    decision_token_cuts,
)
from training.utils import sweep_apply  # noqa: E402
from utils import DIR_ROOT, load_data, set_bos_mode  # noqa: E402


def _jaccard(a: list, b: list, labels: set | None) -> float | None:
    sa = {lab: {tuple(x) for x in loc.tolist()} for lab, loc in a}
    sb = {lab: {tuple(x) for x in loc.tolist()} for lab, loc in b}
    common = [lab for lab in sa if lab in sb and (labels is None or lab in labels)]
    vals = [len(sa[l] & sb[l]) / max(len(sa[l] | sb[l]), 1) for l in common]
    return st.mean(vals) if vals else None


def main() -> None:
    parser = build_parser()
    parser.add_argument("--check-student", action="append", default=[], dest="check_student")
    parser.add_argument("--n-cuts", type=int, default=48, dest="n_cuts")
    parser.add_argument("--cut-split", choices=["test", "train"], default="test", dest="cut_split")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    next(iter(sweep_apply(args)))  # resolve the nargs="+" lists to this (single) point
    set_bos_mode(args.bos_mode)
    train_data, test_data = load_data(args.dataset, test_limit=args.test_limit)
    cfg = config_from_args(args, args.seeds[0], os.path.join(DIR_ROOT, args.save_dir))
    trainer = GraphKDTrainer(cfg, train_data, test_data, shared=None)
    gcfg = trainer.graph_config
    device = trainer.student_adapter.device if hasattr(trainer.student_adapter, "device") else torch.device("cuda")
    if hasattr(trainer, "_teacher_to"):
        trainer._teacher_to(torch.device("cuda"))

    data = test_data if args.cut_split == "test" else train_data
    cut_p, cut_a, _ = decision_token_cuts(trainer.tokenizer, list(data.keys()), list(data.values()),
                                          cfg.decision_name_tokens)
    idx = sorted(random.Random(0).sample(range(len(cut_p)), min(args.n_cuts, len(cut_p))))
    cuts = [(cut_p[i], cut_a[i]) for i in idx]
    print(f"{len(cut_p)} {args.cut_split} cuts, scoring {len(cuts)}")

    targets = []
    for p, a in cuts:
        (sg, ids, dla), _hit = _teacher_target_or_cached(p, a, trainer.teacher_adapter, gcfg, device)
        targets.append((sg, ids, dla))
    if trainer.teacher_target_cache is not None:
        trainer.teacher_target_cache.flush()

    no_grad_graph = dict(full_graph_gradient=False, full_graph_gradient_replay=False)
    pinned_cfg = dataclasses.replace(gcfg, **no_grad_graph)
    fresh_cfg = dataclasses.replace(gcfg, membership_adapter=None, membership_cache=None, **no_grad_graph)
    base_state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}

    students = [("base", None)]
    for spec in args.check_student:
        name, path = spec.split("=", 1)
        students.append((name, path))

    results = {}
    for name, path in students:
        if path is None:
            trainer.model.load_state_dict(base_state)
        else:
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=trainer.model.dtype)
            trainer.model.load_state_dict(m.state_dict())
            del m
        trainer.model.eval()
        own_cfg = dataclasses.replace(gcfg, membership_adapter=trainer.student_adapter, membership_cache={},
                                      **no_grad_graph)
        rows = []
        for (p, a), (sg, ids, dla) in zip(cuts, targets):
            lp, _ = compute_prompt_graph_loss(prompt=p, student_adapter=trainer.student_adapter, config=pinned_cfg,
                                              teacher_supergraph=sg, logit_token_ids=ids,
                                              teacher_dla_logits=dla, answer=a)
            lf, _ = compute_prompt_graph_loss(prompt=p, student_adapter=trainer.student_adapter, config=fresh_cfg,
                                              teacher_supergraph=sg, logit_token_ids=ids,
                                              teacher_dla_logits=dla, answer=a)
            pin = _pinned_membership(p, pinned_cfg, ids, dla)
            own = _pinned_membership(p, own_cfg, ids, dla)
            labels = [lab for lab, _ in pin]
            scored = {labels[i] for i in last_row_supernodes([[l] for l in labels])}
            rows.append(dict(loss_pinned=float(lp.detach()), loss_fresh=float(lf.detach()),
                             jaccard_scored=_jaccard(own, pin, scored), jaccard_all=_jaccard(own, pin, None)))
            del lp, lf, pin, own
            gc.collect()
            torch.cuda.empty_cache()
            if len(rows) % 8 == 0:
                print(f"  {name}: {len(rows)}/{len(cuts)} cuts, GPU allocated "
                      f"{torch.cuda.memory_allocated() / 2**30:.1f} GB, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                      flush=True)
        mean = lambda k: st.mean(r[k] for r in rows if r[k] is not None)
        results[name] = dict(path=path, rows=rows, **{f"mean_{k}": mean(k) for k in rows[0]})
        print(f"{name:10s} loss pinned {mean('loss_pinned'):.4f} | loss fresh {mean('loss_fresh'):.4f} | "
              f"jaccard fresh-vs-pinned: scored {mean('jaccard_scored'):.3f}, all {mean('jaccard_all'):.3f}",
              flush=True)

    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(DIR_ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(dict(cuts=[p for p, _ in cuts], results=results), f, indent=1)
        print("wrote", out)


if __name__ == "__main__":
    main()

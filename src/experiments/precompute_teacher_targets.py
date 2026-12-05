"""Build the teacher's graph target for every training prompt once, ahead of training.

The teacher is frozen, so its per-prompt target (supernode adjacency, labels,
logit-target ids, reference logits) is a pure function of the teacher-side
configuration. graph_kd caches those targets (``--teacher-target-cache``), but a
run only reuses a prompt it has already seen, so the first run over a prompt set
still pays the teacher's cost per prompt. This script fills the cache for the
whole training set in one pass, with only the teacher in memory, so every
subsequent run hits it for every prompt and pays the student's cost alone.

Pass exactly the teacher-side arguments the training runs will use; the cache
file is keyed on them, and both this script and graph_kd print the file they
use, so a mismatch is visible. Code changes do not invalidate the file: when the
graph_loss source has changed since it was written, a few cached prompts are
rebuilt and compared, and the file is kept if they still match. Shards let several
sessions share the work: ``--shard 0 3``, ``--shard 1 3``, ``--shard 2 3`` each
take every third prompt, and their flushes merge into the same file.

Usage (from src/):
    python -m experiments.precompute_teacher_targets \\
        --teacher <sft teacher> --dataset toolcall_ctx2 --graph-position decision-tokens \\
        --nodes-per-label 100 --graph-rows last --graph-restrict-rows --temperature 1.0
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from typing import Callable

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import DIR_ROOT, load_data, load_model, set_bos_mode  # noqa: E402

from graph_loss.training import (  # noqa: E402
    GraphAuxConfig,
    TeacherTargetCache,
    _compute_teacher_target,
    _teacher_target_entry,
    teacher_target_cache_key,
)


def precompute(
    items: list[tuple[str, object]],
    cache: TeacherTargetCache,
    compute: Callable[[str, object], dict],
    *,
    flush_every: int = 100,
    log: Callable[[str], None] = print,
) -> int:
    """Fill ``cache`` with ``compute(prompt, answer)`` for every uncached item; returns how many were built."""
    todo = [(p, a) for p, a in items if p not in cache.entries]
    log(f"{len(items)} prompts, {len(items) - len(todo)} already cached, {len(todo)} to build")
    built = 0
    t0 = time.perf_counter()
    for i, (prompt, answer) in enumerate(todo, 1):
        cache.put(prompt, compute(prompt, answer))
        built += 1
        if built % flush_every == 0 or i == len(todo):
            cache.flush()
            elapsed = time.perf_counter() - t0
            rate = elapsed / built
            log(f"  {i}/{len(todo)} built | {rate:.2f} s/prompt | ETA {rate * (len(todo) - i) / 60:.1f} min"
                f" | {len(cache)} in cache")
        if built % 8 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return built


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--teacher", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--supergraph-aggregation", type=str, default="normalised", dest="supergraph_aggregation",
                   choices=["normalised", "raw-signed"], help="Must match graph_kd's flag.")
    p.add_argument("--nodes-per-label", type=int, default=100, dest="nodes_per_label",
                   help="Must match graph_kd --nodes-per-label.")
    p.add_argument("--top-k-logits", "--top_k_logits", type=float, default=0.95, dest="top_k_logits")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Must match graph_kd's --temperature (its default is 1.0).")
    p.add_argument("--teacher-graph-batch-size", type=int, default=512, dest="teacher_graph_batch_size")
    p.add_argument("--freeze-attention", action="store_true", dest="freeze_attention")
    p.add_argument("--freeze-rms-norm", action="store_true", dest="freeze_rms_norm")
    p.add_argument("--teacher-target-cache", type=str, default="cache/teacher_targets",
                   dest="teacher_target_cache_dir",
                   help="Same directory graph_kd uses (relative to the data root unless absolute).")
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "COUNT"),
                   help="Take every COUNT-th prompt starting at INDEX, so sessions can split the work.")
    p.add_argument("--limit", type=int, default=None, help="Stop after this many prompts (smoke test).")
    p.add_argument("--bos-mode", choices=["on", "legacy", "off"], default="on", dest="bos_mode",
                   help="Must match the training runs: the cache key includes it.")
    p.add_argument("--graph-position", choices=["prompt-end", "answer-tokens", "decision-tokens"],
                   default="prompt-end", dest="graph_position",
                   help="Must match graph_kd --graph-position. 'answer-tokens' / 'decision-tokens' build one "
                        "target per cut (answer_token_cuts / decision_token_cuts), every cut a training run "
                        "can sample.")
    p.add_argument("--graph-position-bands", type=int, default=1, dest="graph_position_bands",
                   help="Must match graph_kd --graph-position-bands.")
    p.add_argument("--output-node-positions", choices=["all", "last"], default="all", dest="output_node_positions",
                   help="Must match graph_kd --output-node-positions.")
    p.add_argument("--graph-rows", choices=["all", "last"], default="all", dest="graph_rows",
                   help="Must match graph_kd --graph-rows when --graph-restrict-rows is given.")
    p.add_argument("--graph-restrict-rows", action="store_true", dest="graph_restrict_rows",
                   help="Must match graph_kd --graph-restrict-rows: attribute only the neurons of the "
                        "supernodes --graph-rows scores. The target then holds those rows alone and is "
                        "cached under its own key.")
    p.add_argument("--graph-row-targets", type=int, default=0, dest="graph_row_targets",
                   help="Must match graph_kd --graph-row-targets (it is part of the cache key).")
    p.add_argument("--decision-name-tokens", choices=["choice", "all"], default="choice",
                   dest="decision_name_tokens", help="Must match graph_kd --decision-name-tokens.")
    p.add_argument("--flush-every", type=int, default=100, dest="flush_every")
    p.add_argument("--check-key", type=str, default=None, dest="check_key",
                   help="Abort unless the cache key equals this (the file the training runs use).")
    p.add_argument("--train-limit", type=int, default=None, dest="train_limit",
                   help="Only the prompts of graph_kd's --train-limit subsets (union over --subset-seeds).")
    p.add_argument("--subset-seeds", type=int, nargs="+", default=[1, 2, 3], dest="subset_seeds",
                   help="Subset seeds whose --train-limit subsets are covered (graph_kd's default subset seed is "
                        "the run seed).")
    return p


def main() -> None:
    args = build_parser().parse_args()
    set_bos_mode(args.bos_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data, _ = load_data(args.dataset)
    if args.train_limit:
        from training.utils import subset_train_data
        keep = {}
        for seed in args.subset_seeds:
            keep.update(subset_train_data(train_data, args.train_limit, seed))
        print(f"--train-limit {args.train_limit}, subset seeds {args.subset_seeds}: {len(keep)} prompts")
        train_data = keep
    items = sorted(train_data.items())
    shard_idx, shard_n = args.shard
    items = items[shard_idx::shard_n]
    if args.limit is not None:
        items = items[: args.limit]

    teacher, tokenizer = load_model(args.teacher)
    if args.graph_position != "prompt-end":
        # The same cuts graph_kd samples from (prompt + answer prefix, answer remainder): the cache
        # is keyed by the cut's prompt string, so these are exactly the strings a run looks up.
        from training.graph_kd import answer_token_cuts, decision_token_cuts
        if args.graph_position == "decision-tokens":
            cut_p, cut_a, _ = decision_token_cuts(tokenizer, [p for p, _ in items], [a for _, a in items],
                                                  args.decision_name_tokens)
        else:
            cut_p, cut_a = answer_token_cuts(tokenizer, [p for p, _ in items], [a for _, a in items])[:2]
        print(f"{len(items)} prompts -> {len(cut_p)} {args.graph_position} cuts")
        items = list(zip(cut_p, cut_a))
    teacher.eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)
    if hasattr(teacher.config, "use_cache"):
        teacher.config.use_cache = False
    from graph_loss.hf_adapter import HFLlamaGraphAdapter
    adapter = HFLlamaGraphAdapter(teacher, tokenizer, device)

    config = GraphAuxConfig(
        nodes_per_label=args.nodes_per_label,
        position_bands=args.graph_position_bands,
        output_positions=args.output_node_positions,
        top_k_logits=args.top_k_logits,
        temperature=args.temperature,
        teacher_graph_batch_size=args.teacher_graph_batch_size,
        freeze_attention=args.freeze_attention,
        freeze_rms_norm=args.freeze_rms_norm,
        supergraph_aggregation=args.supergraph_aggregation,
        dataset_name=args.dataset,
        graph_rows=args.graph_rows,
        restrict_target_rows=args.graph_restrict_rows,
        row_targets=args.graph_row_targets,
    )
    cache_dir = args.teacher_target_cache_dir
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(DIR_ROOT, cache_dir)
    key = teacher_target_cache_key(config, args.teacher)
    if args.check_key and key != args.check_key:
        raise SystemExit(f"cache key {key} != --check-key {args.check_key}: teacher-side arguments differ from the runs")
    cache = TeacherTargetCache(os.path.join(cache_dir, f"{key}.pt"))
    print(f"Teacher target cache: {cache.path} ({len(cache)} prompts cached)")

    def compute(prompt: str, answer: object) -> dict:
        supergraph, logit_ids, dla_logits = _compute_teacher_target(prompt, answer, adapter, config, device)
        return _teacher_target_entry(supergraph, logit_ids, dla_logits, answer=answer)

    cache.validate(compute)
    built = precompute(items, cache, compute, flush_every=args.flush_every)
    print(f"Done: built {built} targets; {len(cache)} prompts in {cache.path}")


if __name__ == "__main__":
    main()

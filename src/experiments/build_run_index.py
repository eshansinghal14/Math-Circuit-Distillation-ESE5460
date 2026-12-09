"""Rebuild results/index.jsonl: one line per run found in the result history files.

Each line says what the run was (trainer, dataset, prompts, steps, temperature, weights, graph
settings), which code made it (commit, src/ hash, uncommitted changes; "pre-provenance" for runs
recorded before 2026-12-04), where its full history lives (laptop file, Drive save_dir) and its
headline numbers per eval split: final, best (and its step) and late = mean of the evals in the
second half of training (the reporting metric since RESEARCH_NOTES 4.10).

The full JSONs stay on Drive (source of truth) and the laptop mirror; only this index is committed.
Rebuild after pulling new results, then commit it:

    python src/experiments/build_run_index.py                 # scans results/, writes results/index.jsonl
    python src/experiments/build_run_index.py --where trainer=grad train_limit=100 temperature=2

Standard library only. Reads the per-run records under "runs" (never the file's top level).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Recorded per GRAD run when present. graph_neuron_selection, graph_supernode_type, the two
# *_prop_neurons_per_layer and graph_warmup_steps exist only in runs from before the candidate pool
# was removed (2026-12-05); a run without them chose its nodes from every neuron.
GRAPH_FIELDS = ("graph_position", "graph_rows", "graph_restrict_rows", "graph_row_targets", "decision_name_tokens", "graph_replay_rows",
                "graph_row_sample", "graph_row_anchor", "graph_replay_shared",
                "nodes_per_label", "n_graph_prompts",
                "graph_neuron_selection", "graph_supernode_type", "graph_position_bands", "output_node_positions", "supergraph_aggregation",
                "graph_loss_type", "graph_edge_topk", "graph_filler_frequency", "graph_source_rows", "graph_filler_variability", "decision_score_threshold", "graph_row_power", "n_graph_problems", "teacher_prop_neurons_per_layer",
                "student_prop_neurons_per_layer", "pin_student_membership", "full_graph_gradient",
                "full_graph_gradient_replay", "membership_refresh_every", "scramble_teacher_graph",
                "graph_grad_cap", "graph_warmup_steps", "graph_stop_step", "freeze_attention", "freeze_rms_norm")


def _round(x: Any) -> Any:
    return round(x, 4) if isinstance(x, float) else x


def trainer_of(config: Dict[str, Any], path: str) -> str:
    low = path.replace("\\", "/").lower()
    if "lambda_graph" in config:
        return "grad"
    if "lambda_rep" in config:
        for tag, name in (("cka", "cka"), ("bert", "tinybert")):
            if f"-{tag}-" in low or f"/{tag}" in low or f"_{tag}" in low:
                return name
        return "rep"
    if "kd_target" in config:
        return "kd"
    if "sft" in low:
        return "sft"
    if "teacher" in config and "temperature" in config:
        return "kd"  # standard KD recorded before --kd-target existed
    return "unknown"


def split_metrics(steps: List[int], acc: List[Any], total_steps: Optional[int]) -> Dict[str, Any]:
    pts = [(s, a) for s, a in zip(steps, acc) if isinstance(a, (int, float))]
    if not pts:
        return {}
    last_step = total_steps or max(s for s, _ in pts)
    late = [a for s, a in pts if s >= last_step / 2 and s > 0]
    best_step, best = max(pts, key=lambda p: (p[1], -p[0]))
    return {"final": _round(pts[-1][1]), "final_step": pts[-1][0], "best": _round(best),
            "best_step": best_step, "late": _round(statistics.mean(late)) if late else None,
            "n_evals": len(pts)}


def run_entry(rel: str, key: str, run: Dict[str, Any]) -> Dict[str, Any]:
    c = run.get("config") or {}
    steps = c.get("steps")
    entry: Dict[str, Any] = {
        "file": rel, "run_key": key, "trainer": trainer_of(c, rel),
        "dataset": c.get("dataset"), "eval_datasets": c.get("eval_datasets"),
        "model": c.get("model"), "teacher": c.get("teacher"),
        "train_limit": c.get("train_limit"), "steps": steps, "seed": c.get("seed"),
        "lr": c.get("learning_rate"), "temperature": c.get("temperature"), "kd_target": c.get("kd_target"),
        "lambda_graph": c.get("lambda_graph"), "lambda_rep": c.get("lambda_rep"),
        "batch_size": c.get("batch_size"), "bos_mode": c.get("bos_mode"), "kl_tokens": c.get("kl_tokens"),
        "code_commit": c.get("code_commit") or "pre-provenance",
        "code_hash": c.get("code_hash"), "code_dirty": c.get("code_dirty"),
        "device": c.get("device"), "save_dir": c.get("save_dir"),
    }
    if entry["trainer"] == "grad":
        entry["graph"] = {k: c.get(k) for k in GRAPH_FIELDS if k in c}
    acc_step = run.get("accuracy_step") or []
    metrics = {}
    if run.get("accuracy") is not None:
        metrics[c.get("dataset") or "seen"] = split_metrics(acc_step, run["accuracy"], steps)
    for name, val in run.items():
        if name.startswith("accuracy_") and name != "accuracy_step" and isinstance(val, list):
            metrics[name[len("accuracy_"):]] = split_metrics(acc_step, val, steps)
    entry["metrics"] = metrics
    entry["teacher_baseline"] = _round(run.get("teacher_baseline"))
    entry["student_baseline"] = _round(run.get("student_baseline"))
    return {k: v for k, v in entry.items() if v is not None}


def history_files(roots: List[str]) -> Iterator[str]:
    for root in roots:
        for dirpath, dirs, files in os.walk(root):
            dirs.sort()
            for name in sorted(files):
                if name.endswith(".json") and name != "index.json":
                    yield os.path.join(dirpath, name)


def collect(roots: List[str]) -> Tuple[List[Dict[str, Any]], int]:
    entries, skipped = [], 0
    for path in history_files(roots):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            skipped += 1
            continue
        runs = data.get("runs") if isinstance(data, dict) else None
        if not isinstance(runs, dict):
            continue  # not a training history (caches, diagnostics, summaries)
        rel = os.path.relpath(path, REPO).replace(os.sep, "/")
        for key, run in runs.items():
            if isinstance(run, dict) and isinstance(run.get("config"), dict):
                entries.append(run_entry(rel, key, run))
    entries.sort(key=lambda e: (e["file"], e["run_key"]))
    return entries, skipped


def _matches(entry: Dict[str, Any], where: List[str]) -> bool:
    for cond in where:
        k, _, v = cond.partition("=")
        val = entry.get(k, (entry.get("graph") or {}).get(k))
        if str(val) != v and not (isinstance(val, (int, float)) and _num(v) == val):
            return False
    return True


def _num(v: str) -> Optional[float]:
    try:
        return float(v)
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--roots", nargs="+", default=[os.path.join(REPO, "results")])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "index.jsonl"))
    ap.add_argument("--where", nargs="*", default=None,
                    help="print matching runs (key=value on top-level or graph fields) instead of writing")
    args = ap.parse_args()
    entries, skipped = collect(args.roots)
    if args.where is not None:
        for e in entries:
            if _matches(e, args.where):
                m = "  ".join(f"{s}: late {v.get('late')} best {v.get('best')}" for s, v in e["metrics"].items())
                print(f"{e['file']}  {e['run_key']}  {e['code_commit'][:8]}  {m}")
        return
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    prov = sum(e["code_commit"] != "pre-provenance" for e in entries)
    print(f"{len(entries)} runs -> {os.path.relpath(args.out, REPO)} ({prov} with a recorded commit; "
          f"{skipped} unreadable files skipped)", file=sys.stderr)


if __name__ == "__main__":
    main()

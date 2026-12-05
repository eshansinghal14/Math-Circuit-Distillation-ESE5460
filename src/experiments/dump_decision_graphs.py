"""Dump each model's decision-token supergraphs on test prompts, in the teacher-target cache format.

For every listed model and every --n test prompt of a tool-call dataset, builds the supergraph at each decision token
(tool-name tokens and the first token of each argument value; graph_kd's decision_token_cuts) exactly as graph_kd
builds the teacher's target - position supernodes and the output node, --nodes-per-label neurons per node chosen
on that model, only the scored rows (output node, last token) attributed - and records the model's greedy call and
whether it is right (eval_model's normalised exact match). One file per model:
    <out-dir>/<label>.pt = {"__meta__": {...,"calls": {prompt: {"pred", "right"}}, "cut_of": {cut: prompt}},
                            "entries": {cut prompt: entry}}
so experiments/toolcall_routing_content.py reads it like a teacher cache, and the rows of two models can be compared
cut by cut (same tokeniser, same labels).

    cd src && python -u -m experiments.dump_decision_graphs --dataset toolcall_ctx2_unseen --n 100 --out-dir <dir> \\
        --model teacher=<sft teacher> --model untrained=Qwen/Qwen2.5-0.5B-Instruct --model kd=<ckpt>
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (PromptAnswerDataset, collate_fn, extract_text_answer, load_data, load_model,  # noqa: E402
                   normalize_answer_text, set_bos_mode)
from training.utils import load_student, student_autocast  # noqa: E402
import graph_loss.training as GT  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="toolcall_ctx2_unseen")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--nodes-per-label", type=int, default=100)
    ap.add_argument("--model", action="append", required=True,
                    help="label=path; repeatable. The label 'teacher' loads the model as graph_kd loads its teacher.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--decision-name-tokens", choices=["choice", "all"], default="choice",
                    help="which tool-name tokens get a graph (graph_kd --decision-name-tokens); runs before 2026-12-05 used all")
    ap.add_argument("--graph-row-targets", type=int, default=0,
                    help="target neurons per scored supernode, 0 = every member (graph_kd --graph-row-targets)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature of the graph target (its salient logits and their weights); pass the training run's --temperature to score the target that run was trained on")
    args = ap.parse_args()

    set_bos_mode("on")
    dev = torch.device("cuda")
    _, test = load_data(args.dataset)
    every = sorted(test.items())
    items = every[::max(1, len(every) // args.n)][: args.n]
    K = args.nodes_per_label
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = GT.GraphAuxConfig(
        graph_dtype=torch.bfloat16, top_k_logits=0.95, temperature=args.temperature, teacher_graph_batch_size=16,
        student_graph_batch_size=16, nodes_per_label=K, graph_loss_type="jsd", dataset_name=args.dataset,
        graph_rows="last", restrict_target_rows=True, row_targets=args.graph_row_targets)
    for spec in args.model:
        label, path = spec.split("=", 1)
        if label == "teacher":
            model, tok = load_model(path)
        else:
            model, tok = load_student(path, "bfloat16")
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        ad = HFLlamaGraphAdapter(model, tok, dev)
        entries, calls, cut_of, t0 = {}, {}, {}, time.perf_counter()
        for prompt, answer in items:
            cut_p, cut_a, _ = decision_token_cuts(tok, [prompt], [answer], args.decision_name_tokens)
            for cp, ca in zip(cut_p, cut_a):
                sg, logit_ids, dla = GT._compute_teacher_target(cp, ca, ad, cfg, dev)
                entries[cp] = GT._teacher_target_entry(sg, logit_ids, dla, answer=ca)
                cut_of[cp] = prompt
                del sg
            b = collate_fn([PromptAnswerDataset(args.dataset, {prompt: answer}, tok)[0]], pad_id=tok.eos_token_id)
            ids = b["input_ids"].to(dev)
            first = int(b["response_mask"][0].nonzero()[0])
            n = len(tok(str(answer), add_special_tokens=False)["input_ids"])
            with torch.no_grad(), student_autocast():
                gen = model.generate(ids[:, :first], max_new_tokens=n + 3, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, first:], skip_special_tokens=True)
            calls[prompt] = {"pred": text.strip().split("\n")[0],
                             "right": extract_text_answer(text) == normalize_answer_text(str(answer)),
                             "answer": str(answer)}
        acc = sum(c["right"] for c in calls.values()) / len(calls)
        meta = {"model": path, "label": label, "nodes_per_label": K, "temperature": args.temperature,
                "decision_name_tokens": args.decision_name_tokens, "graph_row_targets": args.graph_row_targets,
                "dataset": args.dataset, "n": len(items),
                "accuracy": acc, "calls": calls, "cut_of": cut_of}
        out = os.path.join(args.out_dir, f"{label}.pt")
        torch.save({"__meta__": meta, "entries": entries}, out)
        print(f"{label:12s} acc {acc:.3f} | {len(entries)} graphs | {time.perf_counter() - t0:.0f}s -> {out}", flush=True)
        del ad, model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

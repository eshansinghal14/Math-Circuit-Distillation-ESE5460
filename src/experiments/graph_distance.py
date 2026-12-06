"""How far is each model's attribution graph from the teacher's, and does that distance track correctness?

The teacher's graph target is built once per test problem. Each listed model is
then scored with the trainer's graph loss against it (no training, no
gradients kept), and its greedy answer token is checked against the gold one.
Reported per model: test accuracy on the scored problems, mean graph loss,
mean graph loss on the problems it gets right and wrong, and the AUC of graph
loss for "wrong" (0.5 = the graph distance says nothing about correctness).
The KD loss at the answer position, KL(teacher || student), is recorded per
problem next to it (and its AUC), so the graph's signal can be compared with
the one KD already has.

--answer-tokens (Qwen, Gemma: one digit per token): the graph loss is the mean
over one graph per answer token (the trainer's answer-tokens cuts), the KD loss
the mean over the answer tokens, and "right" is the greedy answer's leading
integer equal to the gold one (otherwise "right" is the first answer token).

--decision-tokens (tool calls, answer_type "call"): like --answer-tokens, but graphs and the KD loss only at
the answer tokens that carry a choice: every token of the tool name and the first token of each argument
value (after "name: "). The rest of a call is copied from the listed signature. "Right" is the normalised
exact match of the whole greedy call (as eval_model grades it).

Each model's nodes are chosen on that model, against the teacher's logit targets
and reference logits (as an unpinned student's are in training).

Questions it answers:
  - Does KD alone already bring the student's graph to the teacher's? Score KD
    students at several points of training next to a KD + graph student
    (tool calls: KD alone moved the graph loss 0.046 -> 0.031).
  - Floor: the teacher scored against itself.

    cd src && python -u -m experiments.graph_distance --teacher <sft teacher> --dataset toolcall_ctx2_unseen \\
        --decision-tokens --n 100 --model self=<sft teacher> \\
        --model raw=Qwen/Qwen2.5-0.5B-Instruct --model kd600=<ckpt>
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (DIR_ROOT, PromptAnswerDataset, collate_fn, dataset_answer_type, extract_text_answer,  # noqa: E402
                   load_data, load_model, normalize_answer_text, set_bos_mode)
from training.utils import load_student, student_autocast  # noqa: E402
import graph_loss.training as GT  # noqa: E402
from training.graph_kd import answer_token_cuts, decision_token_cuts  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402
from graph_loss.graph import OUTPUT_NODE_LABEL, last_row_supernodes  # noqa: E402


def row_jsd(W_T: torch.Tensor, W_S: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """JSD of every row, as loss.edge_similarity computes it (its mean is the all-rows loss)."""
    t, s = W_T.float().abs(), W_S.float().abs()
    t = t / t.sum(dim=1, keepdim=True).clamp(min=eps)
    s = s / s.sum(dim=1, keepdim=True).clamp(min=eps)
    m = 0.5 * (t + s)
    log_t, log_s, log_m = (t + eps).log(), (s + eps).log(), (m + eps).log()
    return 0.5 * ((t * (log_t - log_m)).sum(dim=1) + (s * (log_s - log_m)).sum(dim=1))


def row_groups(per_row: torch.Tensor, W_T: torch.Tensor, labels: list[str]) -> dict:
    """One cut's all-rows loss split into the two rows --graph-rows last scores and the rest.

    ``read`` is how much of the scored rows' inbound share comes from each node in the teacher's graph
    (mean of the output node's and the last token's rows): the rest of the graph weighted by it is the
    part of the routing the answer is read from.
    """
    keep = sorted(last_row_supernodes([[lab] for lab in labels]))
    k = len(labels)
    other = [i for i in range(k) if i not in keep]
    t = W_T.float().abs()[:, :k]
    share = t / t.sum(dim=1, keepdim=True).clamp(min=1e-8)
    read = share[keep].mean(dim=0)
    rec = {"labels": labels, "jsd": [round(float(v), 6) for v in per_row], "read": [round(float(v), 5) for v in read],
           "scored": float(per_row[keep].mean()),
           "output": float(per_row[[i for i in keep if labels[i] == OUTPUT_NODE_LABEL]].mean()),
           "last": float(per_row[[i for i in keep if labels[i] != OUTPUT_NODE_LABEL]].mean())}
    if other:
        o = torch.tensor(other)
        w = read[o]
        top = o[w.topk(min(5, len(other))).indices]
        rec.update(other=float(per_row[o].mean()),
                   other_weighted=float((per_row[o] * w).sum() / w.sum().clamp(min=1e-8)),
                   other_top5=float(per_row[top].mean()),
                   read_other=float(w.sum()), read_top5=float(read[top].sum()))
    return rec


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--dataset", default="toolcall_ctx2_unseen")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--nodes-per-label", type=int, default=100)
    ap.add_argument("--model", action="append", required=True, help="label=path; repeatable")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--answer-tokens", action="store_true",
                    help="one graph per answer token, KD loss over all answer tokens, correctness by greedy decoding")
    ap.add_argument("--decision-tokens", action="store_true",
                    help="tool calls: graphs and KD loss only at the tool-name and argument-value tokens")
    ap.add_argument("--graph-rows", choices=["all", "last"], default="last")
    ap.add_argument("--decision-name-tokens", choices=["choice", "all"], default="choice",
                    help="which tool-name tokens get a graph (graph_kd --decision-name-tokens); runs before 2026-12-05 used all")
    ap.add_argument("--graph-row-targets", type=int, default=0,
                    help="target neurons per scored supernode, 0 = every member (graph_kd --graph-row-targets)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature of the graph target (its salient logits and their weights); pass the training run's --temperature to score the target that run was trained on")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                    help="weights the scored models are loaded with; float32 for students trained with --dtype float32 (bf16 rounds most of their training away)")
    ap.add_argument("--output-node-positions", choices=["all", "last"], default="all",
                    help="where the output node's neurons are taken from (graph_kd --output-node-positions)")
    ap.add_argument("--dump-graphs", action="store_true",
                    help="save every cut's teacher and student supernode adjacency, and the neurons of the output node "
                         "and of the last token's node, to graph_dump_<tag>.pt for edge-level analysis")
    args = ap.parse_args()

    set_bos_mode("on")
    dev = torch.device("cuda")
    _, test = load_data(args.dataset)
    every = sorted(test.items())
    rows = args.graph_rows
    items = every[::max(1, len(every) // args.n)][: args.n]
    K = args.nodes_per_label
    cfg = GT.GraphAuxConfig(
        graph_dtype=torch.bfloat16, top_k_logits=0.95, temperature=args.temperature, teacher_graph_batch_size=16,
        student_graph_batch_size=32, nodes_per_label=K, graph_loss_type="jsd", dataset_name=args.dataset,
        graph_rows=rows, restrict_target_rows=rows == "last", row_targets=args.graph_row_targets,
        output_positions=args.output_node_positions)

    # Nothing is trained here, so every graph is built detached: without this the student's rows keep
    # their autograd graph, which does not fit in memory for --graph-rows all.
    plain_build = GT.create_graph

    def detached_build(adapter, prompt, **kw):
        kw.update(build_create_graph=False, detach_result=True)
        return plain_build(adapter, prompt, **kw)

    GT.create_graph = detached_build

    # --dump-graphs: the (layer, position, neuron) of the two scored nodes' members, of every graph built
    made: list = []
    if args.dump_graphs:
        build = GT.create_graph

        def spy_build(adapter, prompt, **kw):
            res = build(adapter, prompt, **kw)
            loc = res.graph.neuron_locations.detach().cpu()
            labs = [(lab[0] if lab else "") for lab in (res.supergraph.supernode_labels or [])]
            keep = sorted(last_row_supernodes([[lab] for lab in labs]))
            made.append({("output" if labs[i] == OUTPUT_NODE_LABEL else "last"):
                         loc[torch.tensor(list(res.supergraph.supernodes[i]), dtype=torch.long)].to(torch.int32)
                         for i in keep})
            return res

        GT.create_graph = spy_build
    dump = {"args": vars(args), "cuts": [], "models": {}}

    teacher, tok = load_model(args.teacher)
    teacher.eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    t_ad = HFLlamaGraphAdapter(teacher, tok, dev)
    generate = args.answer_tokens or args.decision_tokens
    text_answers = dataset_answer_type(args.dataset) in ("text", "call")

    def answer_input(prompt, answer):
        """Token ids of prompt + gold answer, the first answer position, and the number of answer tokens."""
        b = collate_fn([PromptAnswerDataset(args.dataset, {prompt: answer}, tok)[0]], pad_id=tok.eos_token_id)
        n = len(tok(str(answer), add_special_tokens=False)["input_ids"])
        return b["input_ids"].to(dev), int(b["response_mask"][0].nonzero()[0]), n

    if args.decision_tokens:
        cuts = [decision_token_cuts(tok, [p], [a], args.decision_name_tokens) for p, a in items]
    else:
        cuts = []
        for p, a in items:
            cp, ca = answer_token_cuts(tok, [p], [a]) if args.answer_tokens else ([p], [a])
            n = len(tok(str(a), add_special_tokens=False)["input_ids"]) if args.answer_tokens else 1
            cuts.append((cp, ca, list(range(n))))
    entries, t_logp, t0 = [], [], time.perf_counter()
    for index, ((prompt, answer), (cut_p, cut_a, ks)) in enumerate(zip(items, cuts)):
        ent = []
        for cp, ca in zip(cut_p, cut_a):
            t_sg, logit_ids, dla = GT._compute_teacher_target(cp, ca, t_ad, cfg, dev)
            ent.append(GT._teacher_target_entry(t_sg, logit_ids, dla, answer=ca))
            if args.dump_graphs:
                dump["cuts"].append({
                    "problem": index, "prompt": cp, "answer": str(ca),
                    "labels": [(lab[0] if lab else "") for lab in t_sg.supernode_labels],
                    "W_T": t_sg.supernode_adjacency_matrix.detach().float().cpu(), "members": made.pop()})
                made.clear()
        entries.append(ent)
        ids, first, _ = answer_input(prompt, answer)
        with torch.no_grad():
            t_logp.append(teacher(ids).logits[0, [first - 1 + k for k in ks]].float().log_softmax(-1).cpu())
    print(f"teacher targets for {len(entries)} problems ({sum(len(e) for e in entries)} graphs) "
          f"in {time.perf_counter() - t0:.0f}s", flush=True)
    del t_ad, teacher
    gc.collect()
    torch.cuda.empty_cache()

    out = {"teacher": args.teacher, "dataset": args.dataset, "n": len(items), "answer_tokens": args.answer_tokens,
           "decision_tokens": args.decision_tokens, "graphs": sum(len(c[0]) for c in cuts),
           "nodes_per_label": K, "graph_rows": rows, "temperature": args.temperature,
           "decision_name_tokens": args.decision_name_tokens, "graph_row_targets": args.graph_row_targets,
           "dtype": args.dtype, "models": {}}
    # --graph-rows all: keep each graph's per-row distances (the trainer's loss returns only their mean)
    seen_rows: list = []
    if rows == "all" or args.dump_graphs:
        trainer_loss = GT.compute_graph_loss

        def spy(W_T, W_S, mapping, teacher_ids, student_ids, **kw):
            loss, info = trainer_loss(W_T, W_S, mapping, teacher_ids, student_ids, **kw)
            with torch.no_grad():
                seen_rows.append((row_jsd(W_T, W_S.detach()).cpu(), W_T.detach().float().cpu(),
                                  W_S.detach().float().cpu()))
            return loss, info

        GT.compute_graph_loss = spy
    for spec in args.model:
        label, path = spec.split("=", 1)
        model, _ = load_student(path, args.dtype)
        model.train()
        ad = HFLlamaGraphAdapter(model, tok, dev)
        losses, hits, preds, kls, groups = [], [], [], [], []
        t0 = time.perf_counter()
        for (prompt, answer), ent, (cut_p, cut_a, ks), tl in zip(items, entries, cuts, t_logp):
            cut_losses = []
            for entry, cp, ca in zip(ent, cut_p, cut_a):
                t_sg, logit_ids, dla = GT._teacher_target_from_entry(entry, dev)
                loss, _ = GT.compute_prompt_graph_loss(
                    prompt=cp, student_adapter=ad, config=cfg, teacher_supergraph=t_sg,
                    logit_token_ids=logit_ids, teacher_dla_logits=dla, answer=ca)
                cut_losses.append(float(loss.detach()))
                if seen_rows:
                    per_row, w_t, w_s = seen_rows.pop()
                    seen_rows.clear()
                    if rows == "all":
                        if abs(float(per_row.mean()) - cut_losses[-1]) > 1e-3:
                            print(f"  per-row mean {float(per_row.mean()):.5f} != loss {cut_losses[-1]:.5f}", flush=True)
                        groups.append(row_groups(per_row, w_t, [(lab[0] if lab else "") for lab in t_sg.supernode_labels]))
                    if args.dump_graphs:
                        dump["models"].setdefault(label, {"graphs": []})["graphs"].append(
                            {"W_S": w_s, "loss": cut_losses[-1], "members": made.pop() if made else None})
                        made.clear()
                model.zero_grad(set_to_none=True)
                del loss, t_sg
            losses.append(sum(cut_losses) / len(cut_losses))
            ids, first, n = answer_input(prompt, answer)
            with torch.no_grad(), student_autocast():
                logits = model(ids).logits[0, [first - 1 + k for k in ks]].float()
            tl = tl.to(dev)
            kls.append(float((tl.exp() * (tl - logits.log_softmax(-1))).sum(-1).mean()))
            if generate:
                # eval mode: in train mode generate() keeps no KV cache under gradient checkpointing and
                # decodes every token after the first from that token alone (Qwen: "50" became "5、")
                model.eval()
                with torch.no_grad(), student_autocast():
                    gen = model.generate(ids[:, :first], max_new_tokens=n + 3, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                model.train()
                text = tok.decode(gen[0, first:], skip_special_tokens=True)
                if text_answers:
                    preds.append(text.strip().split("\n")[0])
                    hits.append(extract_text_answer(text) == normalize_answer_text(str(answer)))
                else:
                    m_ = re.match(r"\s*(-?\d+)", text)
                    preds.append(m_.group(1) if m_ else text)
                    hits.append(preds[-1] == str(answer).strip())
            else:
                top = int(logits[0].argmax())
                hits.append(top == int(ids[0, first]))
                preds.append(tok.decode([top]))
        right = [l for l, h in zip(losses, hits) if h]
        wrong = [l for l, h in zip(losses, hits) if not h]
        mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
        rec = {"path": path, "accuracy": mean([float(h) for h in hits]),
               "graph_loss": mean(losses), "graph_loss_right": mean(right), "graph_loss_wrong": mean(wrong),
               "auc_wrong": auc(wrong, right),
               "auc_wrong_kl": auc([k for k, h in zip(kls, hits) if not h], [k for k, h in zip(kls, hits) if h]),
               "kl": kls, "losses": losses, "hits": hits, "preds": preds,
               "prompts": [p for p, _ in items], "answers": [str(a) for _, a in items]}
        out["models"][label] = rec
        if args.dump_graphs:
            dump["models"].setdefault(label, {"graphs": []}).update(hits=[bool(h) for h in hits], kl=kls, path=path)
        print(f"{label:10s} acc {rec['accuracy']:.3f} | graph loss {rec['graph_loss']:.4f} | right {rec['graph_loss_right']:.4f} "
              f"| wrong {rec['graph_loss_wrong']:.4f} | AUC wrong {rec['auc_wrong']:.2f} (KD loss: {rec['auc_wrong_kl']:.2f}) "
              f"| {time.perf_counter() - t0:.0f}s",
              flush=True)
        if groups:
            rec["rows"] = groups
            keys = ("scored", "output", "last", "other", "other_weighted", "other_top5", "read_other", "read_top5")
            rec["row_means"] = {k: mean([g[k] for g in groups if k in g]) for k in keys}
            r = rec["row_means"]
            print(f"{'':10s} rows: scored {r['scored']:.4f} (output {r['output']:.4f}, last token {r['last']:.4f}) | "
                  f"other rows {r['other']:.4f}, weighted by what the scored rows read {r['other_weighted']:.4f}, "
                  f"the 5 most read {r['other_top5']:.4f} | scored rows read {r['read_other']:.2f} of their share from "
                  f"other nodes, {r['read_top5']:.2f} from those 5", flush=True)
        del ad, model
        gc.collect()
        torch.cuda.empty_cache()

    path = os.path.join(DIR_ROOT, f"FINAL_RESULTS/{args.dataset}/graph_distance_{args.tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")
    if args.dump_graphs:
        dump_path = os.path.join(os.path.dirname(path), f"graph_dump_{args.tag}.pt")
        torch.save(dump, dump_path)
        print(f"wrote {dump_path} ({len(dump['cuts'])} graphs, {len(dump['models'])} models)")


if __name__ == "__main__":
    main()

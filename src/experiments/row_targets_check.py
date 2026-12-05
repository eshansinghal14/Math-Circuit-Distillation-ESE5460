"""How few target neurons per supernode still give the same graph rows, and what do the unscored rows hold?

No training. On held-out decision-token cuts the teacher and each listed student build their graphs as graph_kd
does (the student's nodes chosen against the teacher's logit targets and reference logits, on that student), and
each supernode's row is then aggregated from its top m members only, for several m (graph_kd --graph-row-targets).

A. The two rows every run so far scored (output node, last token), attributed for all --nodes-per-label members.
   For each m in --m:
     - "row shift": JSD between a model's m-target row and its full row (how much the row itself changes);
     - the teacher-student graph loss at m next to the one at the full node, and their correlation over cuts
       (does a cheaper row still rank models and cuts the same way).
   A small m is usable when the row shift is well below the teacher-student loss.
B. Every supernode row (--graph-rows all) with the top --m-all members as targets, on --n-all problems:
   the teacher-student JSD of the two last rows against the other rows, by where the row's token sits, the share
   of the all-rows loss the two last rows carry, and the row shift for smaller m.

Also prints seconds per graph for each setting (no gradient; the training graph costs about twice as much).

    cd src && python -u -m experiments.row_targets_check --teacher <sft teacher> --temperature 2 \\
        --model untrained=Qwen/Qwen2.5-0.5B-Instruct --model kd=<ckpt> --model grad=<ckpt>
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import DIR_ROOT, load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student  # noqa: E402
import graph_loss.training as GT  # noqa: E402
from graph_loss.create_graph import create_graph  # noqa: E402
from graph_loss.graph import aggregate_supernode_adjacency, last_row_supernodes  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402

EPS = 1e-8


def row_jsd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row JSD of two adjacencies' |rows| as distributions over the columns (loss.edge_similarity, 'jsd')."""
    t, s = a.float().abs(), b.float().abs()
    t = t / t.sum(1, keepdim=True).clamp(min=EPS)
    s = s / s.sum(1, keepdim=True).clamp(min=EPS)
    m = 0.5 * (t + s)
    lt, ls, lm = (t + EPS).log(), (s + EPS).log(), (m + EPS).log()
    return 0.5 * ((t * (lt - lm)).sum(1) + (s * (ls - lm)).sum(1))


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for pos, i in enumerate(order):
        r[i] = float(pos)
    return r


def corr(a: list[float], b: list[float]) -> tuple[float, float]:
    """(Pearson, Spearman); nan when either side is constant."""
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan"), float("nan")
    return st.correlation(a, b), st.correlation(ranks(a), ranks(b))


def mean(v) -> float:
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--dataset", default="toolcall_ctx2_unseen")
    ap.add_argument("--model", action="append", required=True, help="label=path; repeatable (students)")
    ap.add_argument("--n", type=int, default=40, help="test problems for part A")
    ap.add_argument("--n-all", type=int, default=10, help="test problems for part B (every row)")
    ap.add_argument("--nodes-per-label", type=int, default=100)
    ap.add_argument("--m", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--m-all", type=int, default=20, help="targets per supernode when every row is attributed")
    ap.add_argument("--temperature", type=float, default=1.0, help="the training run's --temperature")
    ap.add_argument("--decision-name-tokens", choices=["choice", "all"], default="choice")
    ap.add_argument("--graph-batch-size", type=int, default=32)
    ap.add_argument("--tag", default="default")
    args = ap.parse_args()

    set_bos_mode("on")
    dev = torch.device("cuda")
    K = args.nodes_per_label
    _, test = load_data(args.dataset)
    every = sorted(test.items())
    items = every[::max(1, len(every) // args.n)][: args.n]

    teacher, tok = load_model(args.teacher)
    models = {"teacher": teacher}
    for spec in args.model:
        label, path = spec.split("=", 1)
        models[label] = load_student(path, "bfloat16")[0]
    adapters = {}
    for label, model in models.items():
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        adapters[label] = HFLlamaGraphAdapter(model, tok, dev)
    students = [label for label in models if label != "teacher"]

    seconds: dict[str, list[float]] = {}

    def build(label: str, prompt: str, rows: str, row_targets: int, logit_ids=None, dla=None, timer: str | None = None):
        """One model's graph; the teacher chooses its own targets, a student takes the teacher's."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.enable_grad():
            res = create_graph(
                adapters[label], prompt, nodes_per_label=K, attribution_targets=logit_ids, dla_model_logits=dla,
                top_k_logits=0.95, temperature=args.temperature, batch_size=args.graph_batch_size,
                dtype=None if label == "teacher" else torch.bfloat16,
                build_create_graph=False, detach_result=True, target_rows=rows, row_targets=row_targets)
        torch.cuda.synchronize()
        if timer:
            seconds.setdefault(f"{timer} | {label}", []).append(time.perf_counter() - t0)
        return res

    def rows_at(res, m: int, scored: set[int]) -> torch.Tensor:
        """The scored supernodes' rows (in index order) aggregated from each node's top m members."""
        sn = res.supergraph.supernodes
        W = aggregate_supernode_adjacency(
            res.graph, sn, row_members=[members[:m] if t in scored else [] for t, members in enumerate(sn)])
        return W[sorted(scored)].float().cpu()

    def teacher_side(prompt: str, rows: str, row_targets: int, timer: str):
        res = build("teacher", prompt, rows, row_targets, timer=timer)
        # The reference logits a student sees in training are the cached top entries (round trip as the cache does).
        entry = GT._teacher_target_entry(res.supergraph, res.logit_token_ids, res.target_position_logits)
        _, logit_ids, dla = GT._teacher_target_from_entry(entry, dev)
        return res, logit_ids, dla

    cuts = []
    for prompt, answer in items:
        cut_p, _, ks = decision_token_cuts(tok, [prompt], [answer], args.decision_name_tokens)
        cuts.append(list(zip(cut_p, ks)))
    flat = [c for per in cuts for c in per]
    flat_all = [c for per in cuts[: args.n_all] for c in per]
    print(f"{len(items)} problems, {len(flat)} cuts (part A); {len(flat_all)} cuts with every row (part B); "
          f"tau {args.temperature:g}, {K} members per node", flush=True)

    # ── A: the two scored rows, every member a target ───────────────────────────────────────────
    ms = sorted(set(args.m) | {K})
    shift = {label: {m: [] for m in ms} for label in models}       # JSD(row at m, row at K), per cut
    loss = {label: {m: [] for m in ms} for label in students}      # teacher-student loss at m, per cut
    t0 = time.perf_counter()
    for i, (cp, _) in enumerate(flat):
        t_res, logit_ids, dla = teacher_side(cp, "last", 0, "2 rows, all members")
        scored = last_row_supernodes(t_res.supergraph.supernode_labels)
        t_rows = {m: rows_at(t_res, m, scored) for m in ms}
        full = t_res.supergraph.supernode_adjacency_matrix[sorted(scored)].float().cpu()
        assert torch.allclose(t_rows[K], full, atol=1e-5), "row_members with every member must reproduce the default rows"
        for m in ms:
            shift["teacher"][m].append(float(row_jsd(t_rows[m], t_rows[K]).mean()))
        for label in students:
            s_res = build(label, cp, "last", 0, logit_ids, dla, timer="2 rows, all members")
            if [l[0] for l in s_res.supergraph.supernode_labels] != [l[0] for l in t_res.supergraph.supernode_labels]:
                raise RuntimeError(f"labels differ for {cp!r}")
            s_rows = {m: rows_at(s_res, m, scored) for m in ms}
            for m in ms:
                shift[label][m].append(float(row_jsd(s_rows[m], s_rows[K]).mean()))
                loss[label][m].append(float(row_jsd(t_rows[m], s_rows[m]).mean()))
            del s_res
        del t_res
        if (i + 1) % 20 == 0:
            print(f"  A: {i + 1}/{len(flat)} cuts, {time.perf_counter() - t0:.0f}s", flush=True)

    print("\nA. output-node and last-token rows: top m members as targets, against all "
          f"{K}  ({len(flat)} cuts)")
    print(f"{'model':10s} {'m':>4s} {'row shift':>10s} {'T-S loss':>9s} {'at full':>8s} {'pearson':>8s} {'spearman':>9s}")
    for label in models:
        for m in ms:
            if label == "teacher":
                print(f"{label:10s} {m:>4d} {mean(shift[label][m]):>10.4f}")
                continue
            pr, sr = corr(loss[label][m], loss[label][K])
            print(f"{label:10s} {m:>4d} {mean(shift[label][m]):>10.4f} {mean(loss[label][m]):>9.4f} "
                  f"{mean(loss[label][K]):>8.4f} {pr:>8.2f} {sr:>9.2f}")
    if len(students) > 1:
        print("mean T-S loss by model at each m (is the order of the models kept?)")
        for m in ms:
            print(f"  m={m:<4d} " + "  ".join(f"{label} {mean(loss[label][m]):.4f}" for label in students))

    # ── B: every row, top m_all members as targets ──────────────────────────────────────────────
    M = args.m_all
    ms_all = sorted({m for m in args.m if m < M} | {M})
    per_row = {label: [] for label in students}   # (relative position of the row's token, is a last row, JSD)
    shift_all = {label: {m: [] for m in ms_all} for label in models}
    n_rows = []
    t0 = time.perf_counter()
    for i, (cp, _) in enumerate(flat_all):
        t_res, logit_ids, dla = teacher_side(cp, "all", M, f"all rows, {M} targets")
        labels = t_res.supergraph.supernode_labels
        every_row = set(range(len(labels)))
        last = last_row_supernodes(labels)
        n_rows.append(len(labels))
        t_rows = {m: rows_at(t_res, m, every_row) for m in ms_all}
        for m in ms_all:
            shift_all["teacher"][m].append(float(row_jsd(t_rows[m], t_rows[M]).mean()))
        for label in students:
            s_res = build(label, cp, "all", M, logit_ids, dla, timer=f"all rows, {M} targets")
            s_rows = {m: rows_at(s_res, m, every_row) for m in ms_all}
            for m in ms_all:
                shift_all[label][m].append(float(row_jsd(s_rows[m], s_rows[M]).mean()))
            d = row_jsd(t_rows[M], s_rows[M]).tolist()
            # Position nodes come first in position order, the output node last.
            n_pos = len(labels) - 1
            per_row[label].append([((r / max(n_pos - 1, 1)) if r < n_pos else -1.0, r in last, d[r])
                                   for r in range(len(labels))])
            del s_res
        if i == 0:   # the cheap graph, for the cost of graphing more decision tokens per step
            for m in (10, M):
                build("teacher", cp, "last", m, timer=f"2 rows, {m} targets")
                for label in students[:1]:
                    build(label, cp, "last", m, logit_ids, dla, timer=f"2 rows, {m} targets")
        del t_res
        if (i + 1) % 5 == 0:
            print(f"  B: {i + 1}/{len(flat_all)} cuts, {time.perf_counter() - t0:.0f}s", flush=True)

    print(f"\nB. every supernode row, top {M} members as targets  ({len(flat_all)} cuts, "
          f"{mean(n_rows):.0f} rows per graph)")
    print(f"{'model':10s} {'last 2 rows':>11s} {'other rows':>11s} {'all rows':>9s} {'last-2 share':>12s} "
          f"{'others<0.002':>12s}   other rows by token position (first / middle / last third)")
    summary_b = {}
    for label in students:
        last_v = [d for cut in per_row[label] for _, is_last, d in cut if is_last]
        other = [(pos, d) for cut in per_row[label] for pos, is_last, d in cut if not is_last]
        other_v = [d for _, d in other]
        all_mean = mean(mean(d for _, _, d in cut) for cut in per_row[label])
        share = mean(sum(d for _, is_last, d in cut if is_last) / max(sum(d for _, _, d in cut), EPS)
                     for cut in per_row[label])
        thirds = [mean(d for pos, d in other if lo <= pos < hi) for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))]
        small = mean(float(d < 0.002) for d in other_v)
        summary_b[label] = {"last_rows": mean(last_v), "other_rows": mean(other_v), "all_rows": all_mean,
                            "last_rows_share_of_loss": share, "other_rows_below_0.002": small, "thirds": thirds}
        print(f"{label:10s} {mean(last_v):>11.4f} {mean(other_v):>11.4f} {all_mean:>9.4f} {share:>12.1%} "
              f"{small:>12.1%}   " + " / ".join(f"{x:.4f}" for x in thirds))
    print(f"row shift over every row, against m={M}:")
    for label in models:
        print(f"  {label:10s} " + "  ".join(f"m={m} {mean(shift_all[label][m]):.4f}" for m in ms_all if m < M))

    print("\nseconds per graph (no gradient):")
    for key in sorted(seconds):
        print(f"  {key:45s} {st.median(seconds[key]):.2f}s  (n={len(seconds[key])})")

    out = {"teacher": args.teacher, "dataset": args.dataset, "temperature": args.temperature,
           "nodes_per_label": K, "decision_name_tokens": args.decision_name_tokens,
           "cuts_a": len(flat), "cuts_b": len(flat_all), "m": ms, "m_all": M,
           "row_shift": shift, "loss": loss, "row_shift_all_rows": shift_all, "per_row": per_row,
           "summary_b": summary_b, "rows_per_graph": n_rows,
           "seconds": {k: st.median(v) for k, v in seconds.items()},
           "models": {spec.split("=", 1)[0]: spec.split("=", 1)[1] for spec in args.model}}
    path = os.path.join(DIR_ROOT, f"FINAL_RESULTS/{args.dataset}/row_targets_check_{args.tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

"""Does Meta Circuit Distillation's target carry teacher information in the student's feature basis?

    cd src && python -u experiments/mcd_feature_alignment.py --teacher <sft teacher> --student <student> \
        --dataset clutrr --train-limit 100 --seed 2 --out <json> [--transcoder-steps 1000]

MCD (training/mcd.py) compares teacher feature i with student feature i, but the two transcoder
dictionaries are trained separately, so nothing makes index i mean the same thing in both. This trains
the transcoders exactly as a --mcd-weight run does, on the same stories, and measures on those stories:

1. Index correspondence: Pearson correlation of teacher feature i with student feature i over the same
   tokens (the tokenizers are shared within each pair, so positions line up), against the best match
   j for each teacher feature (an upper reference: what an aligned basis would allow).
2. Edge overlap: at every answer token, the teacher's top-k edges (i, j) against the student's own top-k
   edges, as a fraction of the k; and the same against a random index permutation of the student.
3. Target informativeness: the MCD loss of the student against the real teacher target and against
   targets whose feature indices are randomly permuted. If the real target is no closer than the
   permuted ones, the loss asks the student for an arbitrary pattern -- a scrambled graph.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import PromptAnswerDataset, collate_fn, load_data, load_model, seed_all, set_bos_mode  # noqa: E402
from training.utils import load_student, subset_train_data  # noqa: E402
from training.mcd import MCDConfig, MCDTerm, attribution_loss, capture_mlp_io, cycle_batches  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def first_features(term: MCDTerm, side: str, batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    model = term.student if side == "student" else term.teacher
    layer = term.layers[side][0]
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    with torch.no_grad(), capture_mlp_io(model, [layer], outputs=False) as io, term.autocast():
        model(ids, attention_mask=mask)
    feats = term.transcoders[side]["first"].encode(io[(layer, "in")].float())
    return feats, mask.bool()


def pearson_columns(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[m] correlation of column i of a with column i of b (rows = tokens)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-12)


def best_match(a: torch.Tensor, b: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """[m] for each column of a, the largest |correlation| with any column of b."""
    a = (a - a.mean(0)) / (a - a.mean(0)).norm(dim=0).clamp_min(1e-12)
    b = (b - b.mean(0)) / (b - b.mean(0)).norm(dim=0).clamp_min(1e-12)
    out = []
    for i in range(0, a.shape[1], chunk):
        out.append((a[:, i:i + chunk].T @ b).abs().max(dim=1).values)
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--dataset", default="clutrr")
    ap.add_argument("--train-limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--transcoder-steps", type=int, default=1000)
    ap.add_argument("--n-permutations", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    set_bos_mode("on")
    seed_all(args.seed)
    device = torch.device("cuda")
    student, tok = load_student(args.student, "float32")
    student = student.to(device).eval()
    teacher, _ = load_model(args.teacher)
    teacher = teacher.to(device).eval()
    train, _ = load_data(args.dataset, test_limit=1)
    train = subset_train_data(train, args.train_limit, args.seed)
    ds = PromptAnswerDataset(args.dataset, train, tok)
    collate = lambda ex: collate_fn(ex, pad_id=tok.eos_token_id)  # noqa: E731
    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed + 7919))

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16)

    cfg = MCDConfig(transcoder_steps=args.transcoder_steps)
    term = MCDTerm(student, teacher, cycle_batches(loader), cfg, device, autocast=autocast, seed=args.seed)
    term.setup()

    # Features of every token of every training story, teacher and student at the same positions.
    t_all, s_all, losses = [], [], {"real": [], "permuted": []}
    overlaps = {"teacher_vs_student": [], "teacher_vs_permuted_student": []}
    m = cfg.n_features
    gen = torch.Generator(device=device).manual_seed(args.seed)
    perms = [torch.randperm(m, generator=gen, device=device) for _ in range(args.n_permutations)]
    eval_loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate)
    for batch in eval_loader:
        tf, mask = first_features(term, "teacher", batch, device)
        sf, _ = first_features(term, "student", batch, device)
        t_all.append(tf[mask])
        s_all.append(sf[mask])
        answer = batch["response_mask"].to(device).bool()
        ct, cs = term.cross["teacher"], term.cross["student"]
        losses["real"].append(float(attribution_loss(tf, sf, ct, cs, answer, cfg, gen)))
        for p in perms:
            # The teacher's edges with feature indices relabelled: the same distribution of values,
            # pointing at arbitrary (i, j) of the student.
            tf_p, ct_p = tf[..., p], ct[p][:, p]
            losses["permuted"].append(float(attribution_loss(tf_p, sf, ct_p, cs, answer, cfg, gen)))
        for b in range(tf.shape[0]):
            for t in answer[b].nonzero(as_tuple=True)[0].tolist():
                t_top = torch.topk((tf[b, t].unsqueeze(1) * ct).reshape(-1), cfg.top_k).indices
                s_top = torch.topk((sf[b, t].unsqueeze(1) * cs).reshape(-1), cfg.top_k).indices
                p = perms[0]
                s_perm = (sf[b, t][p].unsqueeze(1) * cs[p][:, p]).reshape(-1)
                sp_top = torch.topk(s_perm, cfg.top_k).indices
                overlaps["teacher_vs_student"].append(
                    len(set(t_top.tolist()) & set(s_top.tolist())) / cfg.top_k)
                overlaps["teacher_vs_permuted_student"].append(
                    len(set(t_top.tolist()) & set(sp_top.tolist())) / cfg.top_k)
    t_all = torch.cat(t_all)
    s_all = torch.cat(s_all)
    same = pearson_columns(t_all, s_all)
    best = best_match(t_all, s_all)

    def summary(x: torch.Tensor) -> dict:
        x = x.float().cpu()
        return {"mean": float(x.mean()), "median": float(x.median()), "abs_mean": float(x.abs().mean()),
                "frac_abs_gt_0.3": float((x.abs() > 0.3).float().mean())}

    mean = lambda v: sum(v) / max(1, len(v))  # noqa: E731
    out = {
        "args": vars(args),
        "transcoders": term.log,
        "tokens": int(t_all.shape[0]),
        "index_correlation": summary(same),
        "best_match_correlation": summary(best),
        "edge_overlap_topk": {k: mean(v) for k, v in overlaps.items()},
        "mcd_loss": {"real_target": mean(losses["real"]), "permuted_target": mean(losses["permuted"]),
                     "real_over_permuted": mean(losses["real"]) / max(1e-30, mean(losses["permuted"]))},
    }
    print(json.dumps(out, indent=1))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

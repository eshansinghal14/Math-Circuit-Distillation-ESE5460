"""Which prompt tokens does the KD gradient reach at a decision token? To compare with the teacher graph's routing.

For each cut (a prompt + the gold call up to one decision token, as graph_kd's decision_token_cuts builds them) and
each listed student: the KD loss at the decision position, KL(teacher || student) at temperature 1, is
backpropagated to the student's residual stream, and three per-token gradient measures are kept:
    emb    ||dKL/de_p||, the gradient at the input embedding of token p
    gxa    |dKL/de_p . e_p|, gradient x input at the embedding
    resid  sum over layers of ||dKL/dh_{l,p}||, the gradient at every layer's output at position p (where the
           parameter update acts: a weight's gradient sums per-position outer products of these)
experiments/toolcall_routing_content.py's token kinds then say how much of it lands on the facts the answer is
looked up from versus the distractor facts.

    cd src && python -u -m experiments.kd_grad_tokens --teacher <sft teacher> --cuts cuts.json --out out.json \\
        --model untrained=Qwen/Qwen2.5-0.5B-Instruct --model kd100=<checkpoint>
cuts.json: [{"prompt": <cut prompt>, "answer": <rest of the call>}, ...]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import bos_in_eval, load_model, set_bos_mode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="label=path; repeatable")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    set_bos_mode("on")
    dev = torch.device(args.device)
    cuts = json.load(open(args.cuts))
    if args.limit:
        cuts = cuts[: args.limit]

    def ids_of(tok, prompt):
        return tok(prompt, return_tensors="pt", add_special_tokens=bos_in_eval())["input_ids"].to(dev)

    teacher, tok = load_model(args.teacher)
    teacher.to(dev).eval()
    t_logp = []
    with torch.no_grad():
        for c in cuts:
            t_logp.append(teacher(ids_of(tok, c["prompt"])).logits[0, -1].float().log_softmax(-1).cpu())
    del teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out = {"teacher": args.teacher, "cuts": cuts, "models": {}}
    for spec in args.model:
        label, path = spec.split("=", 1)
        model, _ = load_model(path)
        model.to(dev).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        layers = model.model.layers
        recs, t0 = [], time.perf_counter()
        for c, tl in zip(cuts, t_logp):
            ids = ids_of(tok, c["prompt"])
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            acts = []
            hooks = [L.register_forward_hook(lambda m, i, o: acts.append(o[0] if isinstance(o, tuple) else o))
                     for L in layers]
            logits = model(inputs_embeds=emb).logits[0, -1].float()
            for h in hooks:
                h.remove()
            for a in acts:
                a.retain_grad()
            tl = tl.to(dev)
            kl = (tl.exp() * (tl - logits.log_softmax(-1))).sum()
            kl.backward()
            g = emb.grad[0].float()
            recs.append({
                "kl": float(kl),
                "emb": g.norm(dim=-1).tolist(),
                "gxa": (g * emb[0].detach().float()).sum(-1).abs().tolist(),
                "resid": torch.stack([a.grad[0].float().norm(dim=-1) for a in acts]).sum(0).tolist(),
                "tokens": [tok.decode([int(t)]) for t in ids[0]],
            })
            del acts, emb, logits, kl
        out["models"][label] = recs
        print(f"{label:10s} {len(recs)} cuts, mean KL {sum(r['kl'] for r in recs) / len(recs):.4f}, "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

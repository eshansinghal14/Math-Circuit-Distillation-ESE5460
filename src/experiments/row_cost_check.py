"""Cost and gradient fidelity of a student graph by how many row members are attributed and replayed (GPU).

Companion of row_drift_check.py (which measures the rows themselves). Run from src/:

    python -m experiments.row_cost_check --teacher <teacher>         --students init=Qwen/Qwen2.5-0.5B-Instruct s100=<ckpt> s600=<ckpt> [--parts first cost one chunk grad]

Parts: ``first`` the exact first pass by its chunk; ``cost`` time per graph by members attributed and rows
replayed; ``one`` the sampled members replayed as one chunk, with and without the shared-forward replay
(``--pick longest`` measures the longest cuts); ``chunk`` where one replay chunk's time goes; ``grad`` the
float32 parameter gradient of each variant against the exact graph's, at the weights of --grad-states.
Results of 2026-12-05: docs/RESEARCH_NOTES.md 4.11.
"""
import argparse
import random
import statistics as st
import time

import torch

from experiments.row_drift_check import load_student


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--students", nargs="+", required=True)
    ap.add_argument("--n-cuts", type=int, default=12)
    ap.add_argument("--n-grad", type=int, default=4)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--grad-states", nargs="+", default=["s100", "s600"])
    ap.add_argument("--parts", nargs="+", default=["first", "cost", "chunk", "grad"])
    ap.add_argument("--pick", default="random", choices=["random", "longest"])
    args = ap.parse_args()
    from utils import load_data, load_model, set_bos_mode
    from training.utils import subset_train_data
    import graph_loss.training as GT
    import graph_loss.create_graph as CG
    import graph_loss.attribution.attribute as AT
    from graph_loss.attribution.attribute import setup_attribution
    from graph_loss.hf_adapter import HFLlamaGraphAdapter
    from training.graph_kd import decision_token_cuts

    set_bos_mode("on")
    dev = torch.device("cuda")
    bf16 = torch.bfloat16
    train, _ = load_data("toolcall_ctx2", test_limit=10)
    sub = subset_train_data(train, 100, 1)

    def cfg(**kw):
        base = dict(graph_dtype=bf16, top_k_logits=0.95, temperature=2.0, teacher_graph_batch_size=8,
                    student_graph_batch_size=16, nodes_per_label=100, graph_loss_type="jsd",
                    dataset_name="toolcall_ctx2", graph_rows="last", restrict_target_rows=True,
                    full_graph_gradient=True, full_graph_gradient_replay=True, gc_every_prompt=False)
        base.update(kw)
        return GT.GraphAuxConfig(**base)

    teacher, tok = load_model(args.teacher, dtype=bf16)
    teacher.eval().requires_grad_(False)
    cut_p, cut_a, _ = decision_token_cuts(tok, list(sub.keys()), list(sub.values()))
    ad_t = HFLlamaGraphAdapter(teacher, tok, dev)
    lengths = [int(ad_t.ensure_tokenized(p).numel()) for p in cut_p]
    if args.pick == "longest":
        idx = sorted(range(len(cut_p)), key=lambda i: -lengths[i])[:args.n_cuts]
    else:
        idx = sorted(random.Random(0).sample(range(len(cut_p)), min(args.n_cuts, len(cut_p))))
    print(f"{len(cut_p)} cuts, tokens min {min(lengths)} median {sorted(lengths)[len(lengths) // 2]} max {max(lengths)}; "
          f"measured cuts ({args.pick}): {sorted(lengths[i] for i in idx)}", flush=True)
    cuts = [(cut_p[i], cut_a[i]) for i in idx]
    targets = [GT._compute_teacher_target(p, a, ad_t, cfg(), dev) for p, a in cuts]
    del teacher, ad_t
    torch.cuda.empty_cache()
    students = dict(s.split("=", 1) for s in args.students)
    first = next(iter(students))
    model = load_student(students[first], dev)
    model.eval().requires_grad_(True)
    ad = HFLlamaGraphAdapter(model, tok, dev)
    memberships = [CG.choose_membership(ad, p, nodes_per_label=100, attribution_targets=t[1], dla_model_logits=t[2],
                                        top_k_logits=0.95, temperature=2.0, dtype=bf16)[0]
                   for (p, _), t in zip(cuts, targets)]
    cache = {p: mem for (p, _), mem in zip(cuts, memberships)}
    params = [p for p in model.parameters()]
    pairs = list(zip(cuts, targets))

    def run(c, p, tgt):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=ad, config=c, teacher_supergraph=tgt[0],
                                               logit_token_ids=tgt[1], teacher_dla_logits=tgt[2])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        return float(loss.detach()), t1 - t0, time.perf_counter() - t1

    def timing(label, **kw):
        c = cfg(membership_adapter=ad, membership_cache=cache, **kw)
        for (p, _), tgt in pairs[:2]:
            run(c, p, tgt)
            model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        tb = tk = 0.0
        for (p, _), tgt in pairs:
            _, a, b = run(c, p, tgt)
            tb, tk = tb + a, tk + b
            model.zero_grad(set_to_none=True)
        k = len(pairs)
        print(f"{label:>44s} | total {(tb + tk) / k:.3f} | build {tb / k:.3f} | backward {tk / k:.3f} | "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    if "first" in args.parts:
        print(f"\nfirst pass of the exact graph (200 targets) by its chunk; replay on 16 rows ({len(pairs)} cuts)")
        for fp in (None, 64, 128, 256):
            timing(f"exact, 16 rows replayed, first-pass chunk {fp or 32}", replay_rows=16,
                   student_first_pass_batch_size=fp)
    if "cost" in args.parts:
        print("\ncost by members attributed (first pass) and rows replayed; first-pass chunk 128")
        fpk = dict(student_first_pass_batch_size=128)
        for label, kw in (
            ("exact, 32 replayed", dict(replay_rows=32)), ("exact, 16 replayed", dict(replay_rows=16)),
            ("exact, 8 replayed", dict(replay_rows=8)),
            ("sample 25,50, 16 replayed", dict(row_sample=(25, 50), replay_rows=16)),
            ("sample 16,48, 16 replayed", dict(row_sample=(16, 48), replay_rows=16)),
            ("sample 16,48, 32 replayed", dict(row_sample=(16, 48), replay_rows=32)),
            ("sample 12,36, 16 replayed", dict(row_sample=(12, 36), replay_rows=16)),
            ("sample 8,24, all 32 replayed", dict(row_sample=(8, 24))),
            ("sample 8,24, 16 replayed", dict(row_sample=(8, 24), replay_rows=16)),
            ("sample 4,12, all 16 replayed", dict(row_sample=(4, 12))),
        ):
            timing(label, **fpk, **kw)
        for chunk in (20, 24):
            timing(f"sample 8,24, all 32 replayed, replay chunk {chunk}", row_sample=(8, 24),
                   student_graph_batch_size=chunk, **fpk)

    if "one" in args.parts:
        print("\nthe sampled members replayed in one chunk instead of two (replay chunk = targets)")
        anchors: dict = {}
        for label, kw, shared in (
            ("sample 8,24, chunk 16 (two chunks)", dict(row_sample=(8, 24)), False),
            ("sample 8,24, chunk 32 (one chunk)", dict(row_sample=(8, 24), student_graph_batch_size=32), False),
            ("sample 8,24, chunk 32, shared replay", dict(row_sample=(8, 24), student_graph_batch_size=32), True),
            ("sample 6,18, chunk 24 (one chunk)", dict(row_sample=(6, 18), student_graph_batch_size=24), False),
            ("sample 4,12, chunk 16 (one chunk)", dict(row_sample=(4, 12)), False),
            ("anchored 8,24, chunk 32, re-anchor every 4",
             dict(row_sample=(8, 24), student_graph_batch_size=32, row_anchor=True, row_anchor_refresh=4,
                  row_anchor_cache=anchors), False),
            ("anchored 4,12, chunk 16, re-anchor every 4",
             dict(row_sample=(4, 12), row_anchor=True, row_anchor_refresh=4, row_anchor_cache=anchors), False),
            ("sample 12,36, chunk 48 (one chunk)", dict(row_sample=(12, 36), student_graph_batch_size=48), False),
        ):
            AT.set_shared_replay(shared)
            anchors.clear()
            c = cfg(membership_adapter=ad, membership_cache=cache, **kw)
            for (p, _), tgt in pairs[:2]:
                run(c, p, tgt)
                model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            tb = tk = 0.0
            reps = 4                                  # four visits of every cut, so anchors age as in training
            for _ in range(reps):
                for (p, _), tgt in pairs:
                    _, a, b = run(c, p, tgt)
                    tb, tk = tb + a, tk + b
                    model.zero_grad(set_to_none=True)
            k = reps * len(pairs)
            print(f"{label:>44s} | total {(tb + tk) / k:.3f} | build {tb / k:.3f} | backward {tk / k:.3f} | "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        AT.set_shared_replay(False)

    if "chunk" in args.parts:
        print("\nwhere one replay chunk's time goes (ms; bf16 autocast, mean of the cuts)")
        gen = torch.Generator().manual_seed(0)
        for B in (4, 8, 16):
            acc = {}
            for (p, _), _tgt in pairs:
                ids = ad.ensure_tokenized(p)
                mem = cache[p]
                locations = torch.unique(torch.cat([locs for _, locs in mem]), dim=0)
                index = {tuple(loc): i for i, loc in enumerate(locations.tolist())}
                last = [index[tuple(loc)] for loc in mem[-1][1].tolist()] + [index[tuple(loc)] for loc in mem[-2][1].tolist()]
                rows = [last[i] for i in torch.randperm(len(last), generator=gen)[:B].tolist()]

                def lap(key, t0):
                    torch.cuda.synchronize()
                    acc[key] = acc.get(key, 0.0) + time.perf_counter() - t0
                    return time.perf_counter()

                torch.cuda.synchronize()
                t = time.perf_counter()
                ctx = setup_attribution(ad, ids, locations, bf16)
                t = lap("setup", t)
                rows = ctx.work_order(rows)
                loc = ctx.neuron_locations[torch.tensor(rows, device=dev)].tolist()
                G = torch.randn(B, ctx.source_count, device=dev)
                n_tok = min(ctx.n_tokens, max(2, max(q for _, q, _ in loc) + 1))
                last_layer = max(layer for layer, _, _ in loc)
                t = lap("-", t)
                mlp_in, mlp_out, embed = ctx._expanded_forward(B, math_attention=True, n_tokens=n_tok, last_layer=last_layer)
                t = lap("copies: forward", t)
                terms = [(mlp_in[layer][b, q].to(ctx.target_encoders.dtype) * ctx.target_encoders[r].detach()).sum()
                         for b, (r, (layer, q, _)) in enumerate(zip(rows, loc))]
                grads = torch.autograd.grad(torch.stack(terms).sum(), [mlp_out[i] for i in range(last_layer)] + [embed],
                                            retain_graph=True, create_graph=True, allow_unused=True)
                grads = tuple(grads[:last_layer]) + (None,) * (ad.n_layers - last_layer) + (grads[last_layer],)
                t = lap("copies: backward keeping its graph", t)
                scores = ctx._source_scores_from_grads(grads, B)
                t = lap("copies: edges from gradients", t)
                pg = torch.autograd.grad((scores * G.to(scores.dtype)).sum(), params, retain_graph=True, allow_unused=True)
                t = lap("copies: double backward to the weights", t)
                del pg, scores, grads, terms, mlp_in, mlp_out, embed
                out = ctx.compute_rows_shared_graph(rows)
                t = lap("shared: forward + batched backward + edges", t)
                pg = torch.autograd.grad((out * G.to(out.dtype)).sum(), params, retain_graph=True, allow_unused=True)
                t = lap("shared: double backward to the weights", t)
                del pg, out
                # the part every chunk repeats: back through the context's own forward (source vectors)
                sv = (ctx.source_vectors * torch.randn_like(ctx.source_vectors)).sum()
                torch.cuda.synchronize()
                t = time.perf_counter()
                pg = torch.autograd.grad(sv, params, retain_graph=True, allow_unused=True)
                t = lap("context: backward through the source vectors alone", t)
                del pg, ctx
            k = len(pairs)
            print(f"  {B:>2d} targets: " + " | ".join(f"{key} {1000 * v / k:.0f}" for key, v in acc.items() if key != "-"),
                  flush=True)

    if "grad" in args.parts:
        base = dict(graph_dtype=None, student_graph_batch_size=8, membership_adapter=ad, membership_cache=cache,
                    student_first_pass_batch_size=64)

        def grads_of(c, p, tgt):
            model.zero_grad(set_to_none=True)
            loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=ad, config=c, teacher_supergraph=tgt[0],
                                                   logit_token_ids=tgt[1], teacher_dla_logits=tgt[2])
            loss.backward()
            return float(loss.detach()), [None if q.grad is None else q.grad.detach().clone() for q in params]

        def dot(a, b):
            return float(sum((x * y).sum(dtype=torch.float64) for x, y in zip(a, b) if x is not None and y is not None))

        from transformers import AutoModelForCausalLM
        for state in args.grad_states:
            model.load_state_dict(AutoModelForCausalLM.from_pretrained(students[state], torch_dtype=torch.float32).state_dict())
            torch.cuda.empty_cache()
            fresh: dict = {}       # anchors taken at these very weights: the row estimate is then exact
            tests = [("exact, 32 replayed", dict(replay_rows=32)), ("exact, 16 replayed", dict(replay_rows=16)),
                     ("exact, 8 replayed", dict(replay_rows=8)),
                     ("sample 25,50, 16 replayed", dict(row_sample=(25, 50), replay_rows=16)),
                     ("sample 16,48, 16 replayed", dict(row_sample=(16, 48), replay_rows=16)),
                     ("sample 16,48, 32 replayed", dict(row_sample=(16, 48), replay_rows=32)),
                     ("sample 8,24, all 32 replayed", dict(row_sample=(8, 24))),
                     ("sample 4,12, all 16 replayed", dict(row_sample=(4, 12))),
                     ("exact rows, spread 8,24 replayed", dict(row_sample=(8, 24), row_anchor=True, row_anchor_cache=fresh)),
                     ("exact rows, spread 4,12 replayed", dict(row_sample=(4, 12), row_anchor=True, row_anchor_cache=fresh)),
                     ("exact rows, spread 2,6 replayed", dict(row_sample=(2, 6), row_anchor=True, row_anchor_cache=fresh))]
            acc = {label: {"cos": [], "mean_cos": [], "norm": [], "loss": []} for label, _ in tests}
            exact_loss = []
            for (p, _), tgt in pairs[:args.n_grad]:
                l_ref, g_ref = grads_of(cfg(**base), p, tgt)
                exact_loss.append(l_ref)
                nn_ref = dot(g_ref, g_ref) ** 0.5
                for label, kw in tests:
                    c = cfg(**base, **kw)
                    total = None
                    for _ in range(args.draws):
                        l_s, g_s = grads_of(c, p, tgt)
                        nn_s = dot(g_s, g_s) ** 0.5
                        acc[label]["cos"].append(dot(g_s, g_ref) / max(nn_s * nn_ref, 1e-30))
                        acc[label]["norm"].append(nn_s / nn_ref)
                        acc[label]["loss"].append(l_s)
                        total = g_s if total is None else [x if y is None else (y if x is None else x + y)
                                                           for x, y in zip(total, g_s)]
                        del g_s
                    acc[label]["mean_cos"].append(dot(total, g_ref) / max(dot(total, total) ** 0.5 * nn_ref, 1e-30))
                    del total
                del g_ref
                torch.cuda.empty_cache()
            print(f"\nparameter gradient against the exact graph's, float32, weights of {state} ({args.n_grad} cuts, "
                  f"{args.draws} draws); exact loss {st.mean(exact_loss):.4f}")
            print(f"{'graph':>34s} | {'cos, one draw':>13s} {'cos, mean of draws':>18s} {'|g| / |g exact|':>15s} {'loss':>7s}")
            for label, _ in tests:
                a = acc[label]
                print(f"{label:>34s} | {st.mean(a['cos']):>13.3f} {st.mean(a['mean_cos']):>18.3f} "
                      f"{st.mean(a['norm']):>15.2f} {st.mean(a['loss']):>7.4f}", flush=True)
    print("COST2_DONE", flush=True)


if __name__ == "__main__":
    main()

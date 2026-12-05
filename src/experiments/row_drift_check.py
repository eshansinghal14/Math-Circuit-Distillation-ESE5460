"""How few target neurons can a supernode row use? Member rows across training, and a graph's cost by members.

Run from src/ on a GPU:

    python -m experiments.row_drift_check --teacher <sft teacher> --students init=Qwen/Qwen2.5-0.5B-Instruct \
        s100=/content/snap/fp32_step100 s600=/content/snap/fp32_step600 --out /content/row_drift.pt

A scored supernode's row is the frac_external-weighted mean, over its 100 members, of each member's own
inbound distribution over the source supernodes. Each member costs one backward pass (and one row of the
double backward), so a row built from m members costs m / 100 of the exact one.

1. Teacher targets and pinned student memberships of ``--n-cuts`` training cuts, built as the trainer builds them.
2. Per student checkpoint, every scored-node member's own term of its node's row (weight and distribution),
   from the exact first pass. Saved to ``--out``; ``--simulate`` reads it back on a CPU.
3. The same weights attributed twice, all members at once and a few at a time: how much of a member's term
   is rounding (the floor under any estimator that subtracts a stored copy).
4. One training graph (build, loss, backward) timed by members attributed per node, stage by stage.
5. The parameter gradient of a sampled graph against the exact graph's, in float32 (bf16 rounding alone moves
   a replayed gradient), at the weights of ``--grad-at`` with anchors taken at the first student.
6. Estimators of the current exact row from m members (``simulate``):
     spread   m members spread over (position, layer), random start; the row is their weighted mean
     anchor   the exact row stored at an earlier checkpoint, plus the change of those m members since
              then scaled by 100 / m (a difference estimator: unbiased for any anchor, and its error
              comes from how differently the members drifted, not from how different they are)
"""

from __future__ import annotations

import argparse
import random
import statistics as st
import sys
import time

import torch

sys.path.insert(0, ".")

EPS = 1e-8


def norm(r):
    return r / r.sum(-1, keepdim=True).clamp(min=EPS)


def jsd(t, s):
    t, s = norm(t), norm(s)
    m = 0.5 * (t + s)
    return 0.5 * ((t * ((t + EPS).log() - (m + EPS).log())).sum(-1) + (s * ((s + EPS).log() - (m + EPS).log())).sum(-1))


def loss_grad(t, s):
    """d JSD(t, s) / d(unnormalised student row), up to the row's scale."""
    t, s = norm(t), norm(s)
    g = 0.5 * ((s + EPS).log() - (0.5 * (t + s) + EPS).log())
    return g - (s * g).sum(-1, keepdim=True)


def systematic(order, m, draws, gen):
    """``m`` of ``order`` at equal spacing with a random start: every stretch of the order is represented."""
    n = order.numel()
    start = torch.rand(draws, 1, generator=gen) * (n / m)
    return order[(start + torch.arange(m).unsqueeze(0) * (n / m)).floor().long().clamp(max=n - 1)]


# ─────────────────────────────────────────────────────────────────────────────
# GPU part
# ─────────────────────────────────────────────────────────────────────────────

def load_student(path, device):
    """Float32 weights, as the trainer holds them (its forward runs under bf16 autocast)."""
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)


def member_terms(adjacency, supernodes, n_neurons, node, rows=None):
    """``(weight [m], distribution [m, K])`` of ``rows`` (default: every member) of ``node``, as
    graph.aggregate_supernode_adjacency computes them: the node's row is sum(w * dist) / sum(w)."""
    from graph_loss.graph import normalize_matrix
    members = supernodes[node] if rows is None else rows
    block = normalize_matrix(adjacency[members])
    cols = [s for s, sn in enumerate(supernodes) for _ in sn]
    idx = [j for sn in supernodes for j in sn]
    mm = block.new_zeros(n_neurons, len(supernodes))
    mm.index_put_((torch.tensor(idx, device=block.device), torch.tensor(cols, device=block.device)),
                  block.new_ones(len(idx)), accumulate=True)
    total = block.sum(1)
    internal = block[:, supernodes[node]].sum(1)
    fe = (total - internal) / total.clamp(min=1e-10)
    return fe, block[:, :n_neurons] @ mm


def gpu_part(args):
    from utils import load_data, load_model, set_bos_mode
    from training.utils import subset_train_data
    import graph_loss.training as GT
    import graph_loss.create_graph as CG
    import graph_loss.attribution.attribute as AT
    from graph_loss.attribution.attribute import attribute_edges, setup_attribution
    from graph_loss.graph import OUTPUT_NODE_LABEL, scored_supernodes
    from graph_loss.hf_adapter import HFLlamaGraphAdapter
    from training.graph_kd import decision_token_cuts

    set_bos_mode("on")
    dev = torch.device("cuda")
    bf16 = torch.bfloat16
    train, _ = load_data("toolcall_ctx2", test_limit=10)
    sub = subset_train_data(train, 100, 1)

    def cfg(**kw):
        base = dict(graph_dtype=bf16, top_k_logits=0.95, temperature=args.temperature, teacher_graph_batch_size=8,
                    student_graph_batch_size=16, nodes_per_label=100, graph_loss_type="jsd",
                    dataset_name="toolcall_ctx2", graph_rows="last", restrict_target_rows=True,
                    full_graph_gradient=True, full_graph_gradient_replay=True, gc_every_prompt=False)
        base.update(kw)
        return GT.GraphAuxConfig(**base)

    teacher, tok = load_model(args.teacher, dtype=bf16)
    teacher.eval().requires_grad_(False)
    cut_p, cut_a, _ = decision_token_cuts(tok, list(sub.keys()), list(sub.values()))
    idx = sorted(random.Random(0).sample(range(len(cut_p)), min(args.n_cuts, len(cut_p))))
    cuts = [(cut_p[i], cut_a[i]) for i in idx]
    ad_t = HFLlamaGraphAdapter(teacher, tok, dev)
    t0 = time.perf_counter()
    targets = [GT._compute_teacher_target(p, a, ad_t, cfg(), dev) for p, a in cuts]
    print(f"{len(cuts)} of {len(cut_p)} cuts; teacher targets {(time.perf_counter() - t0) / len(cuts):.2f} s each", flush=True)
    del teacher, ad_t
    torch.cuda.empty_cache()

    students = [s.split("=", 1) for s in args.students]
    out = {"cuts": [p for p, _ in cuts], "models": {}, "teacher_rows": [], "meta": {}}
    memberships = None
    for name, path in students:
        model = load_student(path, dev)
        model.eval().requires_grad_(False)
        ad = HFLlamaGraphAdapter(model, tok, dev)
        if memberships is None:   # pinned on the first student listed (the untrained one), as in training
            memberships = [CG.choose_membership(ad, p, nodes_per_label=100, attribution_targets=t[1],
                                                dla_model_logits=t[2], top_k_logits=0.95,
                                                temperature=args.temperature, dtype=bf16)[0]
                           for (p, _), t in zip(cuts, targets)]
        per_cut = []
        t0 = time.perf_counter()
        for c, ((p, _), tgt, mem) in enumerate(zip(cuts, targets, memberships)):
            with torch.enable_grad():
                res = CG.create_graph(ad, p, membership=mem, target_rows="last", batch_size=16, dtype=bf16,
                                      build_create_graph=False, detach_result=True, temperature=args.temperature)
            sn, labels = res.supergraph.supernodes, [l[0] for l in res.supergraph.supernode_labels]
            n = res.graph.n_neurons
            nodes = {}
            for t in sorted(scored_supernodes(res.supergraph.supernode_labels, "last")):
                fe, dist = member_terms(res.graph.adjacency_matrix, sn, n, t)
                loc = res.graph.neuron_locations[torch.tensor(sn[t], device=dev)]
                nodes[t] = {"w": fe.double().cpu(), "dist": dist.double().cpu(), "layer": loc[:, 0].cpu(),
                            "pos": loc[:, 1].cpu(), "kind": "output" if labels[t] == OUTPUT_NODE_LABEL else "position",
                            "row": res.supergraph.supernode_adjacency_matrix[t].double().cpu()}
            per_cut.append(nodes)
            if name == students[0][0]:
                out["teacher_rows"].append({t: tgt[0].supernode_adjacency_matrix[t].double().cpu() for t in nodes})
                if c == 0:
                    out["meta"] = {"n_neurons": n, "K": len(sn), "n_tokens": int(res.graph.n_tokens)}
        out["models"][name] = per_cut
        print(f"{name}: exact member terms of {len(cuts)} cuts, {(time.perf_counter() - t0) / len(cuts):.2f} s each "
              f"({out['meta']})", flush=True)

        if name == students[0][0]:
            # 3. rounding: the same weights, members attributed a few at a time instead of all at once
            gen = torch.Generator().manual_seed(0)
            rel, dj = [], []
            for c in range(min(8, len(cuts))):
                p, mem = cuts[c][0], memberships[c]
                ids = ad.ensure_tokenized(p)
                locations = torch.unique(torch.cat([locs for _, locs in mem]), dim=0)
                index = {tuple(loc): i for i, loc in enumerate(locations.tolist())}
                sn = [[index[tuple(loc)] for loc in locs.tolist()] for _, locs in mem]
                for t, node in per_cut[c].items():
                    pick = torch.randperm(len(sn[t]), generator=gen)[:8].tolist()
                    rows = [sn[t][i] for i in pick]
                    with torch.enable_grad():
                        ctx = setup_attribution(ad, ids, locations, bf16)
                        g = attribute_edges(ctx, batch_size=16, target_rows=rows, detach_result=True)
                    fe, dist = member_terms(g.adjacency_matrix, sn, len(index), t, rows=rows)
                    a = (fe.unsqueeze(1) * dist).double().cpu()
                    b = node["w"][pick].unsqueeze(1) * node["dist"][pick]
                    rel += ((a - b).abs().sum(1) / b.abs().sum(1).clamp(min=1e-12)).tolist()
                    dj += jsd(a, b).tolist()
            print(f"rounding ({name}, same weights, 8 members attributed alone against all 100 at once): a member's "
                  f"term differs by {st.mean(rel):.4f} of its mass (max {max(rel):.4f}), JSD {st.mean(dj):.2e}",
                  flush=True)
        del model, ad
        torch.cuda.empty_cache()
    torch.save(out, args.out)
    print(f"saved {args.out}", flush=True)

    # 4. cost of one training graph by members attributed per node
    model = load_student(students[0][1], dev)
    model.eval().requires_grad_(True)
    ad = HFLlamaGraphAdapter(model, tok, dev)
    cache = {p: mem for (p, _), mem in zip(cuts, memberships)}
    stages = {}

    def timed(fn, key):
        def wrapper(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = fn(*a, **k)
            torch.cuda.synchronize()
            stages[key] = stages.get(key, 0.0) + time.perf_counter() - t
            return r
        return wrapper

    plain_fns = (CG.setup_attribution, CG.attribute_edges, CG.aggregate_supernode_adjacency)
    CG.setup_attribution = timed(CG.setup_attribution, "setup")
    CG.attribute_edges = timed(CG.attribute_edges, "first pass")
    CG.aggregate_supernode_adjacency = timed(CG.aggregate_supernode_adjacency, "aggregate")
    n_time = min(args.n_time, len(cuts))
    anchors: dict = {}
    variants = [("exact, every row replayed", {}, 0), ("exact, 32 rows replayed", dict(replay_rows=32), 0)]
    variants += [(f"sample {a},{b}", dict(row_sample=(a, b)), 0)
                 for a, b in ((16, 32), (8, 24), (8, 16), (4, 12), (4, 8), (2, 6))]
    variants += [(f"anchored {a},{b}", dict(row_sample=(a, b), row_anchor=True, row_anchor_cache=anchors), 0)
                 for a, b in ((8, 24), (4, 12), (4, 8), (2, 6), (2, 2))]
    # the replay from one forward per chunk (third entry: its chunk size; 0 = a forward copy per target)
    for chunk in (16, 32, 64):
        variants += [(f"exact, shared x{chunk}", {}, chunk),
                     (f"sample 8,24, shared x{chunk}", dict(row_sample=(8, 24)), chunk),
                     (f"anchored 4,12, shared x{chunk}",
                      dict(row_sample=(4, 12), row_anchor=True, row_anchor_cache=anchors), chunk),
                     (f"anchored 2,6, shared x{chunk}",
                      dict(row_sample=(2, 6), row_anchor=True, row_anchor_cache=anchors), chunk)]
    print(f"\ncost of one student graph, mean of {n_time} cuts (float32 weights, bf16 autocast, replay chunk 16):")
    print(f"{'graph':>28s} | {'total':>6s} | {'build':>6s} {'setup':>6s} {'1st pass':>8s} {'aggreg.':>7s} "
          f"{'other':>6s} | {'backward':>8s} | {'peak GB':>7s} | {'loss':>7s}")
    for label, kw, shared_chunk in variants:
        AT.set_shared_replay(shared_chunk > 0)
        c = cfg(membership_adapter=ad, membership_cache=cache, **kw,
                **({"student_graph_batch_size": shared_chunk} if shared_chunk else {}))
        for warm in (True, False):
            stages.clear()
            torch.cuda.reset_peak_memory_stats()
            tb = tk = ls = 0.0
            # the warm-up of an anchored graph visits every timed cut, so the timed pass builds no anchor
            todo = list(zip(cuts, targets))[:(n_time if (not warm or "row_anchor" in kw) else 2)]
            for (p, _), tgt in todo:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=ad, config=c, teacher_supergraph=tgt[0],
                                                       logit_token_ids=tgt[1], teacher_dla_logits=tgt[2])
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize()
                tb += t1 - t0
                tk += time.perf_counter() - t1
                ls += float(loss)
                model.zero_grad(set_to_none=True)
        k = float(n_time)
        st_ = {key: v / k for key, v in stages.items()}
        other = tb / k - sum(st_.values())
        print(f"{label:>28s} | {(tb + tk) / k:>6.3f} | {tb / k:>6.3f} {st_.get('setup', 0):>6.3f} "
              f"{st_.get('first pass', 0):>8.3f} {st_.get('aggregate', 0):>7.3f} {other:>6.3f} | {tk / k:>8.3f} | "
              f"{torch.cuda.max_memory_allocated() / 2**30:>7.1f} | {ls / k:>7.4f}", flush=True)
    CG.setup_attribution, CG.attribute_edges, CG.aggregate_supernode_adjacency = plain_fns
    print(f"shared replay still on: {AT._SHARED_REPLAY['ok']}", flush=True)
    AT.set_shared_replay(False)

    # 5. the parameter gradient of a sampled graph against the exact graph's, all in float32
    at = dict(students).get(args.grad_at) or students[-1][1]
    params = [p for p in model.parameters()]
    n_grad = min(args.n_grad, len(cuts))
    anchors32: dict = {}
    base = dict(graph_dtype=None, student_graph_batch_size=8, membership_adapter=ad, membership_cache=cache)
    for (p, _), tgt in list(zip(cuts, targets))[:n_grad]:        # anchors at the first student's weights
        GT.compute_prompt_graph_loss(prompt=p, student_adapter=ad, teacher_supergraph=tgt[0], logit_token_ids=tgt[1],
                                     teacher_dla_logits=tgt[2],
                                     config=cfg(row_sample=(1, 1), row_anchor=True, row_anchor_cache=anchors32, **base))
        model.zero_grad(set_to_none=True)
    if at != students[0][1]:
        from transformers import AutoModelForCausalLM
        model.load_state_dict(AutoModelForCausalLM.from_pretrained(at, torch_dtype=torch.float32).state_dict())
    torch.cuda.empty_cache()

    def grads_of(c, p, tgt):
        model.zero_grad(set_to_none=True)
        loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=ad, config=c, teacher_supergraph=tgt[0],
                                               logit_token_ids=tgt[1], teacher_dla_logits=tgt[2])
        loss.backward()
        return float(loss), [None if q.grad is None else q.grad.detach().clone() for q in params]

    def dot(a, b):
        return float(sum((x * y).sum(dtype=torch.float64) for x, y in zip(a, b) if x is not None and y is not None))

    tests = [("exact, shared replay", dict(shared=True)),
             ("exact, 32 rows replayed", dict(replay_rows=32)), ("exact, 16 rows replayed", dict(replay_rows=16))]
    tests += [(f"sample {a},{b}", dict(row_sample=(a, b))) for a, b in ((16, 32), (8, 24), (4, 12), (2, 6))]
    tests += [(f"anchored {a},{b}", dict(row_sample=(a, b), row_anchor=True, row_anchor_cache=anchors32))
              for a, b in ((8, 24), (4, 12), (2, 6), (2, 2))]
    acc = {label: {"cos": [], "mean_cos": [], "norm": [], "loss": []} for label, _ in tests}
    exact_loss = []
    for (p, _), tgt in list(zip(cuts, targets))[:n_grad]:
        l_ref, g_ref = grads_of(cfg(**base), p, tgt)
        exact_loss.append(l_ref)
        nn_ref = dot(g_ref, g_ref) ** 0.5
        for label, kw in tests:
            kw = dict(kw)
            AT.set_shared_replay(bool(kw.pop("shared", False)))
            c = cfg(**base, **kw)
            total = None
            for _ in range(1 if label.startswith("exact, shared") else args.grad_draws):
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
            AT.set_shared_replay(False)
        del g_ref
        torch.cuda.empty_cache()
    print(f"\nparameter gradient against the exact graph's (float32, weights of {args.grad_at or students[-1][0]}, "
          f"anchors at {students[0][0]}; {n_grad} cuts, {args.grad_draws} draws each); exact loss "
          f"{st.mean(exact_loss):.4f}")
    print(f"{'graph':>26s} | {'cos, one draw':>13s} {'cos, mean of draws':>18s} {'|g| / |g exact|':>15s} {'loss':>7s}")
    for label, _ in tests:
        a = acc[label]
        print(f"{label:>26s} | {st.mean(a['cos']):>13.3f} {st.mean(a['mean_cos']):>18.3f} {st.mean(a['norm']):>15.2f} "
              f"{st.mean(a['loss']):>7.4f}", flush=True)
    print("GPU_PART_DONE", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Estimator simulation (CPU)
# ─────────────────────────────────────────────────────────────────────────────

def simulate(args):
    d = torch.load(args.out, weights_only=False)
    names = list(d["models"].keys())
    n_cuts = len(d["cuts"])
    gen = torch.Generator().manual_seed(0)
    draws = args.draws
    print(f"\n{n_cuts} cuts; models {names}; graph {d['meta']}")
    for kind in ("position", "output"):
        print(f"\n=== {kind} node row")
        rows = {nm: [] for nm in names}     # (cut, node, exact numerator, terms [members, K], order, teacher row)
        for nm in names:
            for c in range(n_cuts):
                for t, node in d["models"][nm][c].items():
                    if node["kind"] != kind:
                        continue
                    terms = node["w"].unsqueeze(1) * node["dist"]
                    order = torch.argsort(node["pos"] * 1000 + node["layer"], stable=True)
                    rows[nm].append((terms, order, d["teacher_rows"][c][t]))
        base = names[0]
        print("  exact row against the teacher: " + ", ".join(
            f"{nm} {st.mean(float(jsd(tr, terms.sum(0))) for terms, _, tr in rows[nm]):.4f}" for nm in names))
        het = st.mean(float(jsd(terms.sum(0, keepdim=True), norm(terms)).mean()) for terms, _, _ in rows[base])
        print(f"  a member's own distribution is JSD {het:.3f} from its node's row ({base})")
        for a, b in [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]:
            move = st.mean(float(jsd(ra[0].sum(0), rb[0].sum(0))) for ra, rb in zip(rows[a], rows[b]))
            mem = st.mean(float(jsd(ra[0], rb[0]).mean()) for ra, rb in zip(rows[a], rows[b]))
            print(f"  {a} -> {b}: the exact row moves by JSD {move:.4f}; one member's own distribution by {mem:.4f}")
        print(f"  {'estimator':28s} {'m':>3s} | {'JSD to exact':>12s} {'p90':>7s} {'cos':>6s} {'top5':>5s} | "
              f"{'loss x':>6s} {'dL cos':>6s} | {'negative mass':>13s}")
        pairs = [(None, nm) for nm in names[1:]] + [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        for anchor, cur in pairs:
            label = f"spread, at {cur}" if anchor is None else f"anchor {anchor}, at {cur}"
            for m in args.members:
                js, cs, t5, dl, neg, ln, ld = [], [], [], [], [], 0.0, 0.0
                for r, (terms, order, tr) in enumerate(rows[cur]):
                    n = terms.shape[0]
                    if m > n:
                        continue
                    pick = systematic(order, m, draws, gen)                       # [draws, m]
                    exact = terms.sum(0, keepdim=True)
                    if anchor is None:
                        est = terms[pick].sum(1)
                    else:
                        t0 = rows[anchor][r][0]
                        est = t0.sum(0, keepdim=True) + (n / m) * (terms[pick] - t0[pick]).sum(1)
                        neg.append(float((est.clamp(max=0).abs().sum(1) / est.abs().sum(1).clamp(min=1e-12)).mean()))
                        est = est.clamp(min=0)
                    dj = jsd(exact, est)
                    js += dj.tolist()
                    cs.append(float(torch.nn.functional.cosine_similarity(norm(est), norm(exact), dim=-1).mean()))
                    top_e = set(torch.topk(exact[0], 5).indices.tolist())
                    t5.append(st.mean(len(top_e & set(torch.topk(e, 5).indices.tolist())) / 5 for e in est))
                    dl.append(float(torch.nn.functional.cosine_similarity(
                        loss_grad(tr.unsqueeze(0), est), loss_grad(tr.unsqueeze(0), exact), dim=-1).mean()))
                    ln += float(jsd(tr.unsqueeze(0), est).mean())
                    ld += float(jsd(tr.unsqueeze(0), exact))
                if not js:
                    continue
                js.sort()
                print(f"  {label:28s} {m:>3d} | {st.mean(js):>12.5f} {js[int(0.9 * len(js))]:>7.5f} {st.mean(cs):>6.3f} "
                      f"{st.mean(t5):>5.2f} | {ln / ld:>6.2f} {st.mean(dl):>6.3f} | "
                      + (f"{st.mean(neg):>13.4f}" if neg else f"{'':>13s}"), flush=True)
    print("SIMULATE_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher")
    ap.add_argument("--students", nargs="+", default=[], help="name=path, the untrained student first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cuts", type=int, default=40)
    ap.add_argument("--n-time", type=int, default=12)
    ap.add_argument("--n-grad", type=int, default=5, help="cuts of the gradient comparison")
    ap.add_argument("--grad-draws", type=int, default=5)
    ap.add_argument("--grad-at", default=None, help="student name whose weights the gradient comparison runs at")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--members", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16, 24, 32, 50])
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--simulate", action="store_true", help="only the estimator simulation, from --out (no GPU)")
    args = ap.parse_args()
    if not args.simulate:
        gpu_part(args)
    simulate(args)


if __name__ == "__main__":
    main()

"""Which rows should a sampled replay pick? Run from the code dir on the GPU.

For a few training cuts (untrained student) the parameter gradient of every attributed row is taken on its own
(one double backward per row), reduced to every 64th coordinate, and the rows' Gram matrix K = <g_i, g_j> is kept.
Every sampling scheme is then simulated on K: an estimate with row weights w has <est, full> = w'K1 and
|est|^2 = w'Kw, so no further passes are needed.
"""
import argparse
import random
import sys

import torch

sys.path.insert(0, ".")
from utils import load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student, subset_train_data  # noqa: E402
import graph_loss.training as GT  # noqa: E402
import graph_loss.attribution.attribute as AT  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402

STRIDE = 64
STORE = []


def capture(ctx, adjacency, *, batch_size, target_rows, replay_rows=0):
    neuron_rows = sorted({int(r) for r in target_rows})
    params = [p for p in ctx.adapter.model.parameters() if p.requires_grad]

    def replay(grad):
        with torch.enable_grad():
            idx = torch.tensor(neuron_rows, device=grad.device, dtype=torch.long)
            G = grad[idx]
            A = adjacency.detach()[idx]
            sk = []
            for r, row in enumerate(neuron_rows):
                out = ctx.compute_neuron_rows([row], create_graph=True)
                gs = torch.autograd.grad((out * G[r:r + 1].to(out.dtype)).sum(), params, retain_graph=True,
                                         allow_unused=True)
                sk.append(torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()[::STRIDE].float()
                                     for g, p in zip(gs, params)]))
                del gs, out
            g = torch.stack(sk)
            STORE.append(dict(K=(g @ g.T).double().cpu(), Gn=G.float().norm(dim=1).double().cpu(),
                              An=A.float().norm(dim=1).double().cpu(),
                              G1=G.float().abs().sum(1).double().cpu(), layer=ctx_layers(ctx, neuron_rows)))
            del g, sk

    anchor = torch.zeros((), device=adjacency.device, requires_grad=True)
    return AT._ReplayRows.apply(adjacency.detach(), anchor, replay)


def ctx_layers(ctx, rows):
    for name in ("locations", "neuron_locations", "locs"):
        loc = getattr(ctx, name, None)
        if loc is not None:
            loc = torch.as_tensor(loc)
            return loc[torch.tensor(rows), 0].double().cpu()
    return torch.zeros(len(rows), dtype=torch.double)


def inclusion(p, m):
    """Inclusion probabilities of a fixed-size-m sample in proportion to p, capped at 1."""
    pi = torch.minimum(m * p / p.sum(), torch.ones_like(p))
    for _ in range(50):
        capped = pi >= 1
        rest = m - int(capped.sum())
        if rest <= 0 or (~capped).sum() == 0:
            break
        new = torch.where(capped, torch.ones_like(p), rest * p / p[~capped].sum())
        new = torch.minimum(new, torch.ones_like(p))
        if torch.allclose(new, pi):
            break
        pi = new
    return pi


def systematic(pi):
    """One fixed-size sample without replacement with the given inclusion probabilities; weights 1/pi."""
    n = pi.numel()
    order = torch.randperm(n)
    c = torch.cumsum(pi[order], 0)
    u = torch.rand(()) + torch.arange(int(round(float(c[-1]))), dtype=pi.dtype)
    pick = order[torch.searchsorted(c, u.clamp(max=float(c[-1]) - 1e-9))]
    w = torch.zeros(n, dtype=pi.dtype)
    w[pick] = 1.0 / pi[pick]
    return w


def simulate(stores, R=600):
    ms = (8, 16, 32, 64)
    acc = {}
    for s in stores:
        K, n = s["K"], s["K"].shape[0]
        one = torch.ones(n, dtype=K.dtype)
        K1, full2 = K @ one, float(one @ K @ one)
        gnorm = K.diagonal().clamp(min=0).sqrt()
        uni = torch.full((n,), 1.0 / n, dtype=K.dtype)

        def mix(q):
            return 0.5 * uni + 0.5 * q / q.sum()
        proxies = {"uniform": uni, "|G|": mix(s["Gn"]), "|G||A|": mix(s["Gn"] * s["An"]),
                   "|G||A| pure": s["Gn"] * s["An"] / (s["Gn"] * s["An"]).sum(),
                   "oracle |g_i|": gnorm / gnorm.sum()}
        for m in ms:
            for name, p in proxies.items():
                # with replacement
                W = torch.zeros(R, n, dtype=K.dtype)
                draws = torch.multinomial(p.float(), m * R, replacement=True).view(R, m)
                W.scatter_add_(1, draws, (1.0 / (m * p))[draws])
                # without replacement, fixed size
                pi = inclusion(p, m)
                W2 = torch.stack([systematic(pi) for _ in range(R)])
                for tag, Wt in ((f"{name}, with replacement", W), (f"{name}, without replacement", W2)):
                    dot = Wt @ K1
                    n2 = ((Wt @ K) * Wt).sum(1).clamp(min=1e-30)
                    cos = dot / (n2 * full2).sqrt()
                    mse = (n2 - 2 * dot + full2) / full2
                    bias = float(dot.mean() / full2)
                    acc.setdefault((tag, m), []).append((float(cos.mean()), float(mse.mean()), bias))
    print(f"\n{'scheme':38s} " + " ".join(f"{'m=' + str(m):>22s}" for m in ms))
    print(f"{'':38s} " + " ".join(f"{'cos   relMSE  <e,f>/f2':>22s}" for _ in ms))
    names = []
    for (tag, _m) in acc:
        if tag not in names:
            names.append(tag)
    for tag in names:
        cells = []
        for m in ms:
            v = acc[(tag, m)]
            cells.append(f"{sum(x[0] for x in v) / len(v):5.3f} {sum(x[1] for x in v) / len(v):7.2f} "
                         f"{sum(x[2] for x in v) / len(v):6.2f}")
        print(f"{tag:38s} " + " ".join(f"{c:>22s}" for c in cells))
    print("\nstructure of the per-row gradients")
    for i, s in enumerate(stores):
        K, n = s["K"], s["K"].shape[0]
        gn = K.diagonal().clamp(min=0).sqrt()
        C = K / (gn[:, None] * gn[None, :]).clamp(min=1e-30)
        off = (C.sum() - C.diagonal().sum()) / (n * (n - 1))
        ev = torch.linalg.eigvalsh(K).flip(0).clamp(min=0)
        share = (ev / ev.sum())

        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-30))
        top = torch.sort(gn ** 2, descending=True).values
        print(f"  cut {i + 1}: {n} rows | |sum g|^2 / sum |g|^2 = {float(K.sum() / K.diagonal().sum()):.2f} | mean pairwise "
              f"cos {float(off):+.3f} | top eigenvalue shares {', '.join(f'{float(x):.2f}' for x in share[:5])} | "
              f"rows holding half of sum |g|^2: {int((torch.cumsum(top, 0) < 0.5 * top.sum()).sum()) + 1} | "
              f"corr(|g_i|, |G_i|) {corr(gn, s['Gn']):.2f}, corr(|g_i|, |G_i||A_i|) {corr(gn, s['Gn'] * s['An']):.2f}, "
              f"corr(|g_i|, layer) {corr(gn, s['layer']):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-cuts", type=int, default=4)
    ap.add_argument("--out", default="/content/row_grad_K.pt")
    args = ap.parse_args()
    set_bos_mode("on")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    train, _ = load_data("toolcall_ctx2", test_limit=10)
    sub = subset_train_data(train, 100, 1)
    teacher, tok = load_model(args.teacher)
    teacher.eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    t_ad = HFLlamaGraphAdapter(teacher, tok, dev)
    student, _ = load_student(args.student, "bfloat16")
    student.train()
    s_ad = HFLlamaGraphAdapter(student, tok, dev)
    cut_p, cut_a, _ = decision_token_cuts(tok, list(sub.keys()), list(sub.values()))
    idx = sorted(random.Random(0).sample(range(len(cut_p)), args.n_cuts))
    cfg = GT.GraphAuxConfig(
        graph_dtype=torch.bfloat16, top_k_logits=0.95, temperature=2.0, teacher_graph_batch_size=8,
        student_graph_batch_size=16, nodes_per_label=100, graph_loss_type="jsd", dataset_name="toolcall_ctx2",
        graph_rows="last", restrict_target_rows=True, full_graph_gradient=True, full_graph_gradient_replay=True)
    AT._replay_adjacency = capture
    for n, i in enumerate(idx):
        p, a = cut_p[i], cut_a[i]
        sg, ids, dla = GT._compute_teacher_target(p, a, t_ad, cfg, dev)
        student.zero_grad(set_to_none=True)
        loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=s_ad, config=cfg, teacher_supergraph=sg,
                                               logit_token_ids=ids, teacher_dla_logits=dla, answer=a)
        loss.backward()
        print(f"cut {n + 1}/{len(idx)}: loss {float(loss):.4f}, {STORE[-1]['K'].shape[0]} rows", flush=True)
    torch.save(STORE, args.out)
    simulate(STORE)
    print("ROWSIM_DONE")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--simulate":
        torch.manual_seed(0)
        simulate(torch.load(sys.argv[2], weights_only=False))
    else:
        main()

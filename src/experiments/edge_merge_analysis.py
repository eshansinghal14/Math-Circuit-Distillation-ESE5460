"""Offline: how close are cheaper ways of merging neuron edges into supernode edges to the rows the trainer uses?

Reads the dumps of edge_dump.py (exact neuron-level rows A [targets, sources] of the two scored supernodes, per
model and cut). Every variant below is computed from A alone. A signed combination of target rows is exactly what
one backward pass from the combined target returns (backprop is linear in the target), and a signed sum over a
supernode's source members is what one forward-mode pass along the supernode's combined write returns, so no new
passes are needed to know what each cheaper scheme would produce.

Per variant: passes per supernode row, how far its row is from the current row of the same model (JSD), and
whether the teacher-student distance it gives still separates untrained / KD / GRAD students and ranks cuts like
the current loss does.
"""
import statistics as st
import sys

import torch

D = sys.argv[1] if len(sys.argv) > 1 else "/content/edge_dump"
EPS = 1e-8
torch.manual_seed(0)


def dist(R):
    R = R.float().abs()
    return R / R.sum(-1, keepdim=True).clamp(min=EPS)


def jsd(a, b):
    t, s = dist(a), dist(b)
    m = 0.5 * (t + s)
    lt, ls, lm = (t + EPS).log(), (s + EPS).log(), (m + EPS).log()
    return 0.5 * ((t * (lt - lm)).sum(-1) + (s * (ls - lm)).sum(-1))


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for pos, i in enumerate(order):
        r[i] = float(pos)
    return r


def spearman(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan")
    return st.correlation(ranks(a), ranks(b))


PROBES = (1, 2, 4, 8, 16, 32)
SUBS = (10, 20, 50)


def variants(e):
    """{name: [2, K] rows of the two scored supernodes}."""
    A, n, sn = e["A"].double(), e["n_neurons"], e["supernodes"]
    K = len(sn)
    pos = {i: r for r, i in enumerate(e["targets"])}
    mem = torch.zeros(n, K, dtype=torch.double)
    for S, members in enumerate(sn):
        for i in members:
            mem[i, S] += 1
    out = {}

    def add(name, row):
        out.setdefault(name, []).append(row.float())

    for t in e["scored"]:
        r = torch.tensor([pos[i] for i in sn[t]])
        At = A[r]
        m = At.shape[0]
        dl = e["dlogit_dact"][r].double()
        act = e["act"][r].double()
        absA = At.abs()
        Z = absA.sum(1, keepdim=True).clamp(min=1e-12)
        an = absA / Z
        own = torch.tensor(sn[t])
        fe = 1 - an[:, own].sum(1) / an.sum(1).clamp(min=1e-12)

        def cur(idx):
            return (fe[idx, None] * (an[idx][:, :n] @ mem)).sum(0) / fe[idx].sum().clamp(min=1e-12)

        every = torch.arange(m)
        add("cur", cur(every))
        # --- signed over the target members (one backward pass per row), |.| per source neuron
        w = (fe / Z.squeeze(1))
        sg_out, sg_act = torch.sign(dl), torch.sign(act)
        for name, coef in (("tgt_sum", torch.ones(m, dtype=torch.double)), ("tgt_sign_out", sg_out),
                           ("tgt_sign_act", sg_act), ("tgt_mediated", dl), ("tgt_sign_out_w", sg_out * w),
                           ("tgt_w", w)):
            add(name, (coef[:, None] * At).sum(0)[:n].abs() @ mem)
        # --- signed over each source supernode's members (one forward-mode pass per source supernode, all rows)
        B = At[:, :n] @ mem
        b = B.abs()
        Zp = (b.sum(1) + absA[:, n:].sum(1)).clamp(min=1e-12)
        fe_p = 1 - b[:, t] / Zp
        add("src_sum", (fe_p[:, None] * b / Zp[:, None]).sum(0) / fe_p.sum().clamp(min=1e-12))
        # --- signed over both (one pass per row)
        add("both_sum", B.sum(0).abs())
        add("both_sign_out", (sg_out[:, None] * B).sum(0).abs())
        add("both_mediated", (dl[:, None] * B).sum(0).abs())
        add("both_sign_out_w", ((sg_out * w)[:, None] * B).sum(0).abs())
        # --- squared edges, exact and from k random-sign target combinations
        sq = (At ** 2).sum(0)[:n]
        add("sq", sq @ mem)
        add("l2", sq.sqrt() @ mem)
        sqw = ((w[:, None] * At) ** 2).sum(0)[:n]
        add("sq_w", sqw @ mem)
        add("l2_w", sqw.sqrt() @ mem)
        add("l1_unnorm", absA.sum(0)[:n] @ mem)
        for k in PROBES:
            R = (torch.randint(0, 2, (k, m)) * 2 - 1).double()
            est = ((R @ At) ** 2).mean(0)[:n]
            add(f"sq_probe{k}", est @ mem)
            add(f"l2_probe{k}", est.sqrt() @ mem)
            estw = ((R @ (w[:, None] * At)) ** 2).mean(0)[:n]
            add(f"l2_w_probe{k}", estw.sqrt() @ mem)
            Cq = torch.distributions.Cauchy(0.0, 1.0).sample((k, m)).double()
            add(f"cur_cauchy{k}", (Cq @ (w[:, None] * At)).abs().median(0).values[:n] @ mem)
        # --- fewer target members
        layer = e["locations"][torch.tensor(sn[t]), 0]
        by_layer = torch.argsort(layer, stable=True)
        for s in SUBS:
            add(f"top{s}", cur(every[:s]))
            add(f"rand{s}", cur(torch.randperm(m)[:s]))
            off = int(torch.randint(0, m // s, (1,)))
            add(f"strat{s}", cur(by_layer[off::m // s][:s]))
    return {k: torch.stack(v) for k, v in out.items()}


# what the teacher's (cached, exact) side is for each student-side estimator
def teacher_of(name):
    for prefix, exact in (("sq_probe", "sq"), ("l2_w_probe", "l2_w"), ("l2_probe", "l2"), ("cur_cauchy", "cur"),
                          ("rand", "cur"), ("strat", "cur")):
        if name.startswith(prefix):
            return exact
    return name


PASSES = {"cur": "100", "tgt_sum": "1", "tgt_sign_out": "1", "tgt_sign_act": "1", "tgt_mediated": "1",
          "tgt_sign_out_w": "1*", "tgt_w": "1*", "src_sum": "K fwd", "both_sum": "1", "both_sign_out": "1",
          "both_mediated": "1", "both_sign_out_w": "1*", "sq": "100", "l2": "100", "sq_w": "100", "l2_w": "100",
          "l1_unnorm": "100"}
for k in PROBES:
    PASSES.update({f"sq_probe{k}": str(k), f"l2_probe{k}": str(k), f"l2_w_probe{k}": f"{k}*", f"cur_cauchy{k}": f"{k}*"})
for s in SUBS:
    PASSES.update({f"top{s}": str(s), f"rand{s}": str(s), f"strat{s}": str(s)})

models = ["teacher", "untrained", "kd", "grad"]
dumps = {m: torch.load(f"{D}/{m}.pt", weights_only=False) for m in models}
n_cuts = len(dumps["teacher"])
rows = {m: [variants(e) for e in dumps[m]] for m in models}
# self-check: the 'cur' formula reproduces the rows the trainer's own aggregation produced
err = max(float((rows[m][c]["cur"] - dumps[m][c]["W"]).abs().max()) for m in models for c in range(n_cuts))
print(f"{n_cuts} cuts; max |recomputed current row - trainer's row| = {err:.2e}")
names = list(rows["teacher"][0])
students = models[1:]
cur_ts = {s: [float(jsd(rows["teacher"][c]["cur"], rows[s][c]["cur"]).mean()) for c in range(n_cuts)] for s in students}
print(f"\n{'variant':16s} {'passes':>6s} | {'row vs current (JSD)':>22s} | {'teacher-student loss':>26s} | {'rank corr':>9s} | {'untr>grad':>9s} {'kd>grad':>8s}")
print(f"{'':16s} {'/row':>6s} | {'teacher':>10s} {'students':>11s} | {'untr':>8s} {'kd':>8s} {'grad':>8s} | {'w/ cur':>9s} |")
table = []
for v in names:
    fid_t = st.mean(float(jsd(rows["teacher"][c][v], rows["teacher"][c]["cur"]).mean()) for c in range(n_cuts))
    fid_s = st.mean(float(jsd(rows[s][c][v], rows[s][c]["cur"]).mean()) for s in students for c in range(n_cuts))
    tv = teacher_of(v)
    ts = {s: [float(jsd(rows["teacher"][c][tv], rows[s][c][v]).mean()) for c in range(n_cuts)] for s in students}
    corr = st.mean(spearman(ts[s], cur_ts[s]) for s in students)
    ug = st.mean(float(a > b) for a, b in zip(ts["untrained"], ts["grad"]))
    kg = st.mean(float(a > b) for a, b in zip(ts["kd"], ts["grad"]))
    table.append((v, fid_t, fid_s, ts, corr, ug, kg))
for v, fid_t, fid_s, ts, corr, ug, kg in table:
    print(f"{v:16s} {PASSES.get(v, '?'):>6s} | {fid_t:>10.4f} {fid_s:>11.4f} | {st.mean(ts['untrained']):>8.4f} "
          f"{st.mean(ts['kd']):>8.4f} {st.mean(ts['grad']):>8.4f} | {corr:>9.2f} | {ug:>9.0%} {kg:>8.0%}")
print("\npasses: backward passes per supernode row on the student ('*' = needs each member's cached weight fe/Z; "
      "'K fwd' = one forward-mode pass per source supernode, shared by every row).")

# how much cancels when members are summed with sign
coh_t, coh_s = [], []
for m in models:
    for e in dumps[m]:
        A, n, sn = e["A"].double(), e["n_neurons"], e["supernodes"]
        pos = {i: r for r, i in enumerate(e["targets"])}
        mem = torch.zeros(n, len(sn), dtype=torch.double)
        for S, members in enumerate(sn):
            for i in members:
                mem[i, S] += 1
        for t in e["scored"]:
            At = A[torch.tensor([pos[i] for i in sn[t]])][:, :n]
            coh_t.append(float(At.sum(0).abs().sum() / At.abs().sum()))
            coh_s.append(float((At @ mem).abs().sum() / (At.abs() @ mem).sum()))
print(f"share of |edge| mass left after a signed sum: over a row's 100 target members {st.mean(coh_t):.2f}; "
      f"over a source supernode's members {st.mean(coh_s):.2f}")

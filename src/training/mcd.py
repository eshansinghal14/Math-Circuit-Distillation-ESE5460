"""Meta Circuit Distillation (MCD) as a baseline auxiliary term beside KD.

A port of the circuit loss of Luo, Wang, He and Wei, "Circuit-Level Knowledge Distillation
for Large Language Models" (NeurIPS 2026). Reference code:
github.com/luoyashuo/meta_circuit_distillation, commit 2fcdac0 (Apache-2.0): src/losses.py
(``sliced_wasserstein_distance``, ``AttributionLoss``), src/transcoder_model.py
(``TranscoderSAE``), src/models.py (``update_cross_layer_contrib_cache``,
``_compute_attribution_loss``), src/trainer.py (warm-up, student transcoder retraining) and
configs/sft_mcd/mcd_qwen3_1_7b_qwen3_8b.yaml (the values used as defaults here).

What the reference code computes, and this module reproduces:

* Transcoders on the MLP of the FIRST and the LAST layer, one set for the teacher and one for
  the student, each mapping the MLP's input to its output: ``encode(x) = x W_enc + b_enc``
  (linear, no nonlinearity and no sparsity; L1 coefficient 0), ``decode(f) = f W_dec + b_dec``,
  trained on squared error divided by the target's L2 norm. Both use the same number of
  features m (4096), and feature i of the teacher is compared with feature i of the student:
  nothing aligns the two dictionaries.
* A cross-layer matrix per model, ``C = W_dec(first) @ W_enc(last)`` ([m, m]), detached.
* At every answer token t: the teacher's edges ``z_first[t, i] * C_T[i, j]``, the top-k of the
  m*m values (k = 64, by value, not magnitude); the student's edges at the SAME (i, j) indices;
  a softmax over the k values of each (temperature 1); then the sliced Wasserstein distance of
  the reference, run on the two [1, k] vectors. With one sample per side the sort is the
  identity, so it is ``mean_p |theta_p . (p_T - p_S)|`` over random unit directions theta_p
  (8 per draw, 4 draws). The per-sample sum over tokens is divided by the sample's answer
  length and then again by the batch's answer-token count, as in the reference.
* The loss weight is 1e5, ramped linearly over the first 100 steps. The gradient reaches the
  student only through its first-layer features, i.e. through the embeddings, the first
  layer's attention and its norms: the transcoders are frozen during training and C is a
  constant.
* Teacher transcoders are trained once. Student transcoders are trained before the run and
  retrained every 500 steps for 256 steps (continuing from their current weights) while the
  student is frozen.

Adapted to this pipeline: the term sits beside KD (the reference's default is CE alone; its
config allows KD alongside), and the transcoders are trained on this run's training set
(the reference trains them on its distillation data). The reference trains them for one
epoch of 20k samples with 4-sample accumulation, about 5000 optimizer steps; with 100 training
stories an epoch is 25 steps, so the step count is a flag here and the reconstruction
(fraction of variance unexplained) is logged so the transcoders can be checked.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MCDConfig:
    weight: float = 1e5              # attribution.alpha
    top_k: int = 64                  # attribution.top_k
    temperature: float = 1.0         # attribution.temperature
    n_projections: int = 8           # attribution.num_projections
    n_swd_iterations: int = 4        # attribution.num_swd_iterations
    warmup_steps: int = 100          # training.attribution_warmup_steps
    n_features: int = 4096           # transcoder.n_features
    transcoder_lr: float = 2e-3      # transcoder.transcoder_lr
    transcoder_accum: int = 4        # transcoder.gradient_accumulation_steps
    transcoder_steps: int = 1000     # stage-1 optimizer steps (reference: 1 epoch of its data)
    retrain_every: int = 500         # stage2_retrain_student_interval
    retrain_steps: int = 256         # stage2_retrain_transcoder_train_step
    max_answer_len: int = 512        # the reference's per-sample truncation


class Transcoder(nn.Module):
    """The reference ``TranscoderSAE`` with its defaults (tied bias, no top-k, no resampling).

    Dead-feature resampling is left out: with a linear encoder and no sparsity penalty no
    feature is ever "dead" in the reference's sense (its resample interval, 25k steps, is also
    never reached in a run of this length).
    """

    def __init__(self, d_in: int, n_features: int, device, generator: Optional[torch.Generator] = None) -> None:
        super().__init__()
        self.W_enc = nn.Parameter(nn.init.kaiming_uniform_(
            torch.empty(d_in, n_features, dtype=torch.float32, device=device), generator=generator))
        self.W_dec = nn.Parameter(nn.init.kaiming_uniform_(
            torch.empty(n_features, d_in, dtype=torch.float32, device=device), generator=generator))
        self.b_enc = nn.Parameter(torch.zeros(n_features, dtype=torch.float32, device=device))
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32, device=device))
        with torch.no_grad():
            self.W_dec.copy_(self.W_dec / self.W_dec.norm(dim=-1, keepdim=True))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W_enc + self.b_enc

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Squared error over the target's L2 norm (not squared), averaged: the reference's mse_loss."""
        err = (self.decode(self.encode(x)) - y).pow(2)
        return (err / (y.norm(p=2, dim=1, keepdim=True) + 1e-8)).mean()

    @torch.no_grad()
    def fvu(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Fraction of the target's variance the reconstruction leaves unexplained."""
        resid = (self.decode(self.encode(x)) - y).pow(2).sum()
        total = (y - y.mean(0, keepdim=True)).pow(2).sum()
        return float(resid / total.clamp_min(1e-12))


@contextlib.contextmanager
def capture_mlp_io(model, layer_idxs: List[int], outputs: bool):
    """Record the MLP input (and output) of the listed layers during the forward passes inside the block."""
    store: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    for i in layer_idxs:
        mlp = model.model.layers[i].mlp

        def _pre(module, args, i=i):
            store[(i, "in")] = args[0]

        handles.append(mlp.register_forward_pre_hook(_pre))
        if outputs:
            def _out(module, args, out, i=i):
                store[(i, "out")] = out

            handles.append(mlp.register_forward_hook(_out))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def sliced_wasserstein_distance(true_distribution: torch.Tensor, generated_distribution: torch.Tensor,
                                num_projections: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """The reference's single-pass SWD: random unit directions, project, sort over the batch, mean |diff|."""
    dim = true_distribution.size(1)
    theta = torch.randn(dim, num_projections, device=true_distribution.device, dtype=true_distribution.dtype,
                        generator=generator)
    theta = F.normalize(theta, p=2, dim=0)
    sorted_real, _ = torch.sort(true_distribution @ theta, dim=0)
    sorted_fake, _ = torch.sort(generated_distribution @ theta, dim=0)
    return torch.mean(torch.abs(sorted_real - sorted_fake))


def _edge_distribution(values: torch.Tensor, temperature: float) -> torch.Tensor:
    dist = F.softmax(values / temperature, dim=-1) + 1e-8
    return dist / dist.sum()


def attribution_loss(teacher_first: torch.Tensor, student_first: torch.Tensor,
                     teacher_cross: torch.Tensor, student_cross: torch.Tensor,
                     answer_mask: torch.Tensor, cfg: MCDConfig,
                     generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """The reference ``AttributionLoss._compute_attribution_loss_from_features``.

    ``*_first`` are first-layer transcoder features ``[B, T, m]`` (the student's carry the
    gradient); ``*_cross`` the ``[m, m]`` cross-layer matrices; ``answer_mask`` ``[B, T]``.
    The student's edges are read at the teacher's top-k (i, j) directly, ``z_S[i] * C_S[i, j]``,
    which is the reference's ``(z_S[:, None] * C_S).flatten()[idx]`` without the [m, m] product.
    """
    m = teacher_cross.shape[0]
    device = student_first.device
    total = torch.zeros((), device=device)
    n_tokens = 0
    s_cross_flat = student_cross.reshape(-1)
    for b in range(teacher_first.shape[0]):
        pos = answer_mask[b].nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        t_feat = teacher_first[b, pos]
        s_feat = student_first[b, pos]
        answer_len = min(int(pos.numel()), cfg.max_answer_len)
        top_k = min(cfg.top_k, m * m) if cfg.top_k > 0 else m * m
        sample = torch.zeros((), device=device)
        for t in range(answer_len):
            with torch.no_grad():
                t_edges = (t_feat[t].unsqueeze(1) * teacher_cross).reshape(-1)
                t_top, idx = torch.topk(t_edges, k=top_k)
                del t_edges
            s_top = s_feat[t][idx // m] * s_cross_flat[idx]
            p_t = _edge_distribution(t_top, cfg.temperature).unsqueeze(0)
            p_s = _edge_distribution(s_top, cfg.temperature).unsqueeze(0)
            swd = torch.stack([sliced_wasserstein_distance(p_t, p_s, cfg.n_projections, generator)
                               for _ in range(cfg.n_swd_iterations)]).mean()
            sample = sample + swd
        sample = sample / answer_len
        if torch.isfinite(sample):
            total = total + sample
            n_tokens += int(pos.numel())
    return total / n_tokens if n_tokens else total


class MCDTerm:
    """Transcoders, cross-layer matrices and the training-time loss for one student/teacher pair."""

    def __init__(self, student, teacher, batches: Iterator[dict], cfg: MCDConfig, device,
                 autocast=contextlib.nullcontext, seed: int = 0) -> None:
        # MCD's own random draws (transcoder init, SWD directions) come from this generator, so the
        # global RNG -- and with it the KD batch order -- is the same as in the KD run of this seed.
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.cfg = cfg
        self.student = student
        self.teacher = teacher
        self.device = device
        self.autocast = autocast
        self.batches = batches
        self.layers = {
            "student": [0, int(student.config.num_hidden_layers) - 1],
            "teacher": [0, int(teacher.config.num_hidden_layers) - 1],
        }
        self.transcoders = {
            side: {name: Transcoder(int(model.config.hidden_size), cfg.n_features, device, self.generator)
                   for name in ("first", "last")}
            for side, model in (("student", student), ("teacher", teacher))
        }
        for side in self.transcoders:
            for tc in self.transcoders[side].values():
                tc.requires_grad_(False)
        self.optimizers = {
            side: {name: torch.optim.AdamW(tc.parameters(), lr=cfg.transcoder_lr)
                   for name, tc in self.transcoders[side].items()}
            for side in self.transcoders
        }
        self.cross: Dict[str, torch.Tensor] = {}
        self.log: List[dict] = []

    # ── transcoder training ─────────────────────────────────────────────────
    def _mlp_io(self, side: str, batch: dict) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """First- and last-layer MLP (input, output) at the batch's non-padding tokens, float32, no grad."""
        model = self.student if side == "student" else self.teacher
        ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device).bool()
        first, last = self.layers[side]
        with torch.no_grad(), capture_mlp_io(model, [first, last], outputs=True) as io, self.autocast():
            model(ids, attention_mask=mask.long())
        return {name: (io[(layer, "in")][mask].float(), io[(layer, "out")][mask].float())
                for name, layer in (("first", first), ("last", last))}

    def train_transcoders(self, side: str, steps: int, step: int) -> None:
        """``steps`` optimizer steps of ``transcoder_accum`` sequences each, on both of this side's transcoders."""
        model = self.student if side == "student" else self.teacher
        was_training = model.training
        model.eval()
        tcs, opts = self.transcoders[side], self.optimizers[side]
        for tc in tcs.values():
            tc.requires_grad_(True)
        start = time.time()
        held: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None
        losses = {name: 0.0 for name in tcs}
        for k in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for _ in range(self.cfg.transcoder_accum):
                io = self._mlp_io(side, next(self.batches))
                held = io
                for name, tc in tcs.items():
                    loss = tc.loss(*io[name]) / self.cfg.transcoder_accum
                    loss.backward()
                    if k == steps - 1:
                        losses[name] += float(loss)
            for opt in opts.values():
                opt.step()
        for tc in tcs.values():
            tc.requires_grad_(False)
        model.train(was_training)
        entry = {"step": step, "side": side, "steps": steps, "seconds": round(time.time() - start, 1)}
        if held is not None:
            for name, tc in tcs.items():
                entry[f"{name}_fvu"] = tc.fvu(*held[name])
                entry[f"{name}_loss"] = losses[name]
        self.log.append(entry)
        print("[mcd] transcoders " + " | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                for k, v in entry.items()))
        self.cross[side] = (tcs["first"].W_dec @ tcs["last"].W_enc).detach().clone()

    def setup(self) -> None:
        self.train_transcoders("teacher", self.cfg.transcoder_steps, 0)
        self.train_transcoders("student", self.cfg.transcoder_steps, 0)

    def maybe_retrain(self, train_step: int) -> None:
        if self.cfg.retrain_every > 0 and train_step > 0 and train_step % self.cfg.retrain_every == 0:
            self.train_transcoders("student", self.cfg.retrain_steps, train_step)

    # ── training-time loss ──────────────────────────────────────────────────
    def capture(self, model):
        """Wrap a forward pass to record its first-layer MLP input (with gradient on the student)."""
        side = "student" if model is self.student else "teacher"
        return capture_mlp_io(model, [self.layers[side][0]], outputs=False)

    def warmup_factor(self, train_step: int) -> float:
        w = self.cfg.warmup_steps
        return 1.0 if w <= 0 else min(1.0, train_step / w)

    def loss(self, student_io: dict, teacher_io: dict, answer_mask: torch.Tensor) -> torch.Tensor:
        """The unweighted attribution loss of one batch (differentiable in the student)."""
        s_in = student_io[(self.layers["student"][0], "in")]
        if not s_in.requires_grad:
            raise RuntimeError("MCD: the student's first-layer MLP input carries no gradient "
                               "(a checkpointed or no-grad forward); the circuit loss would not train")
        s_first = self.transcoders["student"]["first"].encode(s_in.float())
        with torch.no_grad():
            t_first = self.transcoders["teacher"]["first"].encode(
                teacher_io[(self.layers["teacher"][0], "in")].float())
        return attribution_loss(t_first, s_first, self.cross["teacher"], self.cross["student"],
                                answer_mask.bool(), self.cfg, self.generator)


def cycle_batches(loader) -> Iterator[dict]:
    """Endless batches from a loader (give it its own generator so its shuffling leaves the global RNG alone)."""
    while True:
        yield from loader

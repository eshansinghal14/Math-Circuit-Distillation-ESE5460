"""Neuron scores for choosing a graph's members, and the edge attribution between the chosen neurons.

Two steps, each one forward pass of the model:

    scores = score_neurons(adapter, input_ids, dtype)             # every MLP neuron, no pool
    ctx = setup_attribution(adapter, input_ids, locations, dtype)  # the chosen neurons only
    graph = attribute_edges(ctx, batch_size=16, target_rows=rows)

``graph_loss.create_graph`` runs both and groups the neurons into supernodes.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from graph_loss.attribution.context import HFAttributionContext
from graph_loss.freeze import without_gradient_checkpointing
from graph_loss.graph import Graph

if TYPE_CHECKING:
    from graph_loss.hf_adapter import HFLlamaGraphAdapter

# Output tokens the output-node score compares a neuron's direct logit effect on.
OUTPUT_NODE_VOCAB = 100
# Cap on the elements of one [positions, d_mlp, OUTPUT_NODE_VOCAB] block while scoring.
_OUTPUT_SCORE_ELEMENTS = 48_000_000


def salient_logit_ids(logits: torch.Tensor, top_k_logits: float | None, temperature: float = 1.0) -> torch.Tensor:
    """Ids of the fewest top logits whose probability reaches ``top_k_logits``, at most 10, most likely first."""
    probs = torch.softmax(logits.detach().float() / max(float(temperature), 1e-6), dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    if top_k_logits is None:
        k = 1
    else:
        k = int((torch.cumsum(sorted_probs, dim=-1) < top_k_logits).sum().item()) + 1
    return sorted_idx[: min(k, 10, probs.numel())]


@dataclass
class NeuronScores:
    """Scores of every MLP neuron of a prompt, each ``[n_layers, n_pos, d_mlp]`` float32, detached.

    ``influence``: |gradient x activation| of the attributed prediction with respect
    to the neuron's write. ``output``: how closely the neuron's direct effect on the
    logits matches the reference output distribution (higher is closer). A BOS
    position scores 0 and -inf. ``logit_ids`` are the tokens of the attributed
    prediction and ``logits`` the model's own logits at the target position.
    """

    influence: torch.Tensor
    output: torch.Tensor
    logit_ids: torch.Tensor
    logits: torch.Tensor


def _output_scores(
    acts: torch.Tensor, out_rows: torch.Tensor, W_U_top: torch.Tensor, target_probs: torch.Tensor,
) -> torch.Tensor:
    """``[n_pos, d_mlp]`` output-node score of one layer: ``-KL(Q || P)``.

    ``Q`` is the reference distribution over its top tokens (``target_probs``,
    renormalised) and ``P`` the softmax over the same tokens of the neuron's direct
    logit effect, ``activation * (w_out . W_U)``. Since the write vector of neuron
    ``j`` at position ``p`` is ``acts[p, j] * out_rows[j]``, the projection through
    the unembedding is taken once per neuron and scaled by the activation, so no
    write vector is materialised and every neuron can be scored.
    """
    proj = (out_rows.to(W_U_top.dtype) @ W_U_top).float()            # [d_mlp, k]
    acts = acts.float()
    nonzero = target_probs > 0
    q = target_probs[nonzero]
    q_log_q = (q * q.log()).sum()
    scores = torch.empty(acts.shape, dtype=torch.float32, device=acts.device)
    step = max(1, _OUTPUT_SCORE_ELEMENTS // max(1, proj.numel()))
    for start in range(0, acts.shape[0], step):
        dla = acts[start:start + step].unsqueeze(-1) * proj.unsqueeze(0)   # [positions, d_mlp, k]
        log_p = torch.softmax(dla, dim=-1)[..., nonzero].clamp(min=1e-10).log()
        scores[start:start + step] = (q * log_p).sum(dim=-1) - q_log_q
    return scores


def score_neurons(
    adapter: "HFLlamaGraphAdapter",
    input_ids: torch.Tensor,
    dtype: torch.dtype | None,
    *,
    target_position: int = -1,
    target_ids: torch.Tensor | None = None,
    ref_logits: torch.Tensor | None = None,
    top_k_logits: float | None = 0.95,
    temperature: float = 1.0,
) -> NeuronScores:
    """Score every MLP neuron at every position, with one forward and one backward pass.

    The attributed prediction is the probability-weighted sum of the salient logits
    at ``target_position`` minus the mean logit (so a direction that raises every
    logit alike scores nothing). ``ref_logits`` supplies the probabilities, the
    salient set when ``target_ids`` is None (:func:`salient_logit_ids`) and the
    reference distribution of the output score; it defaults to the model's own
    logits. The trainer gives the student the teacher's logit ids and reference
    logits, so both models are scored against the same tokens with the same weights.

    Runs on a detached embedding and returns detached scores, so nothing here
    touches the autograd graph a student's training gradient flows through.
    """
    input_batch = input_ids.unsqueeze(0)
    mlp_inputs: dict[int, torch.Tensor] = {}
    mlp_outputs: dict[int, torch.Tensor] = {}
    handles = []

    def embed_hook(_module, _inputs, output):
        return output.detach().requires_grad_(True)

    handles.append(adapter.embed_tokens.register_forward_hook(embed_hook))
    for layer_idx, layer in enumerate(adapter.layers):
        def _pre(m, inputs, *, idx=layer_idx):
            mlp_inputs[idx] = inputs[0].detach()

        def _out(m, _inputs, output, *, idx=layer_idx):
            mlp_outputs[idx] = output

        handles.append(layer.mlp.register_forward_pre_hook(_pre))
        handles.append(layer.mlp.register_forward_hook(_out))
    try:
        with torch.enable_grad(), without_gradient_checkpointing(adapter.model), adapter.autocast_context(dtype):
            logits = adapter.model(
                input_ids=input_batch,
                attention_mask=torch.ones_like(input_batch, device=adapter.device),
                use_cache=False,
            ).logits[0, target_position].float()
            ref = (ref_logits if ref_logits is not None else logits).detach().float().to(logits.device)
            probs = torch.softmax(ref / max(float(temperature), 1e-6), dim=-1)
            if target_ids is None:
                ids = salient_logit_ids(ref, top_k_logits, temperature)
            else:
                ids = target_ids.to(device=logits.device, dtype=torch.long).reshape(-1)
            w = probs[ids]
            w = w / w.sum().clamp(min=1e-12)
            target = (w * logits[ids]).sum() - logits.mean()
            grads = torch.autograd.grad(target, [mlp_outputs[i] for i in range(adapter.n_layers)], allow_unused=True)
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        # Reference distribution of the output node: the top tokens of the (untempered) reference logits.
        ref_probs = torch.softmax(ref, dim=-1)
        top_probs, top_ids = torch.topk(ref_probs, min(OUTPUT_NODE_VOCAB, ref_probs.numel()))
        W_U = adapter.W_U
        W_U_top = W_U[:, top_ids.to(W_U.device)]
        target_probs = (top_probs / top_probs.sum()).to(W_U.device)
        influence, output = [], []
        for layer_idx in range(adapter.n_layers):
            acts, out_rows = adapter.layer_activations(layer_idx, mlp_inputs[layer_idx][0])
            grad = grads[layer_idx]
            if grad is None:
                influence.append(torch.zeros(acts.shape, dtype=torch.float32, device=acts.device))
            else:
                g = grad[0].detach().to(device=out_rows.device, dtype=out_rows.dtype)
                influence.append((acts.abs() * (g @ out_rows.T).abs()).float())
            scores = _output_scores(acts, out_rows, W_U_top, target_probs)
            if adapter.mask_first_position:
                scores[0] = float("-inf")
            output.append(scores)
    return NeuronScores(
        influence=torch.stack(influence), output=torch.stack(output),
        logit_ids=ids.detach(), logits=logits.detach(),
    )


def setup_attribution(
    adapter: "HFLlamaGraphAdapter",
    input_ids: torch.Tensor,
    locations: torch.Tensor,
    dtype: torch.dtype | None,
    *,
    freeze_attention: bool = False,
    freeze_rms_norm: bool = False,
) -> HFAttributionContext:
    """One forward pass, then the target encoders and source vectors of exactly ``locations``.

    ``locations`` is ``[n, 3]`` rows of (layer, position, neuron), sorted by layer;
    the context keeps that order.

    Runs in the ambient grad mode and keeps nothing on the CPU: on the student the
    source vectors are the graph loss's route back to the weights, so this forward
    must stay attached. ``freeze_attention`` / ``freeze_rms_norm`` are stored on the
    context and applied only to the edge-attribution forwards. They are
    backward-only, so they cannot change a value produced here, and freezing this
    forward would only cut the training gradient.
    """
    locations = locations.to(device=adapter.device, dtype=torch.long)
    if locations.numel() and bool((locations[1:, 0] < locations[:-1, 0]).any()):
        raise ValueError("setup_attribution needs locations sorted by layer")
    input_batch = input_ids.unsqueeze(0)
    mlp_inputs: dict[int, torch.Tensor] = {}
    embed_out: torch.Tensor | None = None
    handles = []

    def embed_hook(_module, _inputs, output):
        nonlocal embed_out
        embed_out = output
        return output

    handles.append(adapter.embed_tokens.register_forward_hook(embed_hook))
    for layer_idx, layer in enumerate(adapter.layers):
        def _pre(m, inputs, *, idx=layer_idx):
            mlp_inputs[idx] = inputs[0]

        handles.append(layer.mlp.register_forward_pre_hook(_pre))
    try:
        with without_gradient_checkpointing(adapter.model), adapter.autocast_context(dtype):
            adapter.model(
                input_ids=input_batch,
                attention_mask=torch.ones_like(input_batch, device=adapter.device),
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()
    if embed_out is None:
        raise RuntimeError("Embedding hook did not fire.")
    if len(mlp_inputs) != adapter.n_layers:
        raise RuntimeError(f"Expected {adapter.n_layers} MLP input captures, got {len(mlp_inputs)}.")

    target_encoders, source_vectors = [], []
    for layer_idx in range(adapter.n_layers):
        in_layer = locations[locations[:, 0] == layer_idx]
        if in_layer.numel() == 0:
            continue
        _, layer_te, layer_sv = adapter.layer_member_vectors(
            layer_idx, mlp_inputs[layer_idx].squeeze(0), in_layer[:, 1] * adapter.d_mlp + in_layer[:, 2])
        target_encoders.append(layer_te)
        source_vectors.append(layer_sv)
    return HFAttributionContext(
        adapter=adapter,
        input_ids=input_ids,
        neuron_locations=locations,
        target_encoders=torch.cat(target_encoders, dim=0),
        source_vectors=torch.cat(source_vectors, dim=0),
        embed_out=embed_out,
        dtype=dtype,
        freeze_attention=freeze_attention,
        freeze_rms_norm=freeze_rms_norm,
    )


class _ReplayRows(torch.autograd.Function):
    """Identity on a detached adjacency whose backward replays the attribution (see _replay_adjacency).

    ``anchor`` is a scalar that requires grad: without an input that does, autograd
    would never call ``backward``.
    """

    @staticmethod
    def forward(fctx, adjacency, anchor, replay):
        fctx.replay = replay
        return adjacency.clone()

    @staticmethod
    def backward(fctx, grad):
        replay, fctx.replay = fctx.replay, None  # drop the closure (and its context) once used
        replay(grad)
        return None, None, None


# Whether the shared-forward first pass works on this torch (see attribute_edges).
_SHARED_FORWARD = {"ok": True}

# The replay's double backward from one forward of the sequence (HFAttributionContext.
# compute_rows_shared_graph) instead of a copy per target: "use" switches it on, "ok" is cleared for the
# rest of the process when this torch cannot batch a backward that keeps its graph.
_SHARED_REPLAY = {"use": False, "ok": True}


def set_shared_replay(use: bool) -> None:
    """Replay the full graph gradient from one forward per chunk (same gradient, fewer forward copies)."""
    _SHARED_REPLAY["use"] = bool(use)

# Draws the rows of a sampled replay. Its own generator, so sampling rows does not move the
# trainer's random stream (which picks the prompts a step graphs).
_REPLAY_SAMPLER = torch.Generator(device="cpu")
_REPLAY_SAMPLER.manual_seed(0)


def sample_replay_rows(n_rows: int, n_samples: int) -> tuple[torch.Tensor, float]:
    """``(kept row indices, weight)`` for an unbiased estimate of ``sum_i <g_i, row_i>`` from few rows.

    ``n_samples`` of the rows, uniformly without replacement, each weighing ``n_rows / n_samples``.
    Measured on per-row parameter gradients (2026-12-05), sampling in proportion to ``|dL/dA|`` of a
    row was worse than uniform, and in proportion to the row's true gradient norm only a little better.
    """
    kept = torch.randperm(n_rows, generator=_REPLAY_SAMPLER)[:n_samples].sort().values
    return kept, n_rows / float(kept.numel())


def _replay_adjacency(
    ctx: HFAttributionContext,
    adjacency: torch.Tensor,
    *,
    batch_size: int,
    target_rows: Sequence[int] | None,
    replay_rows: int = 0,
) -> torch.Tensor:
    """The full graph gradient at the memory of one row chunk.

    With ``create_graph=True`` every chunk's double-backward graph (an expanded
    forward of ``batch_size`` copies plus its backward) stays alive until the loss
    is backpropagated, so memory grows with the number of attributed rows. Here the
    rows were computed without it, the adjacency is returned detached behind an
    identity, and that identity's backward receives ``G = dL/dA`` and, chunk by
    chunk, recomputes the rows with ``create_graph=True`` and backpropagates
    ``sum(rows * G[rows])`` at once (``retain_graph`` keeps the context's own
    forward, which every chunk reads through the source vectors). By the chain rule
    the parameter gradients are the ones the retained graph gives; a row the loss
    does not read (``G`` zero) is skipped, which changes nothing.

    Chunks start at ``batch_size`` rows and halve, for the rest of the prompt, when
    one runs out of memory (the double backward's peak grows with rows x prompt
    length, so one batch size is either slow on short prompts or too big for long
    ones). Each chunk's gradient is taken with ``torch.autograd.grad`` and added to
    ``.grad`` only once it is complete, so a chunk that fails leaves nothing behind
    and its retry at half size adds exactly the same total.

    ``replay_rows`` > 0 replays only that many sampled rows (:func:`sample_replay_rows`), weighted so
    the parameter gradient is an unbiased estimate of the full one. The adjacency, and so the loss and
    ``dL/dA``, are still exact: only the double backward, most of a graph's cost, is subsampled.

    Rows are replayed in the context's work order (by layer, then position), so each chunk's forward
    stops at the highest layer and last position its own targets read.
    """
    neuron_rows = list(range(ctx.n_neurons)) if target_rows is None else sorted({int(r) for r in target_rows})
    params = [p for p in ctx.adapter.model.parameters() if p.requires_grad]
    oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)

    def chunk_grads(rows, g):
        """The parameter gradients of sum(rows * g), or None when the chunk ran out of memory."""
        try:
            if _SHARED_REPLAY["use"] and _SHARED_REPLAY["ok"]:
                try:
                    out = ctx.compute_rows_shared_graph(rows)
                    return torch.autograd.grad((out * g.to(out.dtype)).sum(), params, retain_graph=True,
                                               allow_unused=True)
                except oom:
                    raise
                except (RuntimeError, NotImplementedError) as exc:
                    _SHARED_REPLAY["ok"] = False
                    warnings.warn(f"shared-forward replay failed ({type(exc).__name__}: {str(exc)[:200]}); "
                                  "replaying with a forward copy per target from here on", stacklevel=2)
            out = ctx.compute_neuron_rows(rows, create_graph=True)
            return torch.autograd.grad((out * g.to(out.dtype)).sum(), params, retain_graph=True, allow_unused=True)
        except oom:
            return None

    def replay(grad: torch.Tensor) -> None:
        if not neuron_rows:
            return
        with torch.enable_grad():
            g_rows = grad[torch.tensor(neuron_rows, device=grad.device, dtype=torch.long)]
            # rows the loss reads; chunked from batch_size down, halving on OOM
            keep = torch.nonzero(g_rows.ne(0).any(dim=1)).flatten().tolist()
            rows = [neuron_rows[i] for i in keep]
            g_rows = g_rows[keep]
            if replay_rows and len(rows) > replay_rows:
                kept, weight = sample_replay_rows(len(rows), replay_rows)
                rows = [rows[i] for i in kept.tolist()]
                g_rows = g_rows[kept.to(g_rows.device)] * weight
            place = {r: i for i, r in enumerate(rows)}
            rows = ctx.work_order(rows)
            g_rows = g_rows[torch.tensor([place[r] for r in rows], device=g_rows.device, dtype=torch.long)]
            step, i = max(1, batch_size), 0
            while i < len(rows):
                grads = chunk_grads(rows[i:i + step], g_rows[i:i + step])
                if grads is None:
                    if step == 1:
                        raise RuntimeError("full graph gradient replay: one row does not fit in memory")
                    step = max(1, step // 2)
                    torch.cuda.empty_cache()
                    continue
                for p, gp in zip(params, grads):
                    if gp is None:
                        continue
                    if p.grad is None:
                        p.grad = gp
                    else:
                        p.grad.add_(gp)
                del grads
                i += step

    anchor = torch.zeros((), device=adjacency.device, requires_grad=True)
    return _ReplayRows.apply(adjacency.detach(), anchor, replay)


def attribute_edges(
    ctx: HFAttributionContext,
    *,
    batch_size: int = 512,
    create_graph: bool | str = False,
    detach_result: bool | None = None,
    target_rows: Sequence[int] | None = None,
    replay_rows: int = 0,
    first_pass_batch_size: int | None = None,
    shared_forward: bool = True,
    verbose: bool = False,
) -> Graph:
    """The inbound edges of the context's neurons: a ``[n_neurons, n_neurons + n_tokens]`` adjacency.

    Row ``i`` holds neuron ``i``'s edge from every member neuron and every token
    embedding. An edge is a total effect: the gradient runs through attention,
    norms and later MLPs.

    ``target_rows``: neuron indices whose rows are attributed; every other neuron
    keeps a zero row (it is still a source column). A supernode row depends only
    on its own members' rows, so when few supernodes are scored this removes most
    of the backward passes.

    ``create_graph``: False gives edges whose only gradient path is the source
    neurons' write vectors; True also differentiates through the attribution
    (double backward); ``"replay"`` gives the same gradient as True at the memory
    of one row chunk (:func:`_replay_adjacency`), on ``replay_rows`` sampled rows when that is set.

    ``first_pass_batch_size``: row chunk of the plain pass that fills the adjacency (default
    ``batch_size``, and at least 32 with ``shared_forward``). It keeps no double-backward graph, so
    it fits several times the replay's chunk; it halves on out-of-memory.

    ``shared_forward`` (default): a pass nothing is backpropagated through - a detached graph, or
    the first pass of a replay - forwards the sequence once and batches only the backward over the
    targets (``HFAttributionContext.compute_rows_shared``). Same edges, about half the time. If this
    torch cannot batch the backward, the pass falls back, for the rest of the process, to a forward
    copy per target.
    """
    adapter = ctx.adapter
    replay = create_graph == "replay"
    if detach_result is None:
        detach_result = not create_graph
    if replay:
        create_graph = False
    math_attention = bool(create_graph) or replay

    n_neurons = ctx.n_neurons
    wanted = ctx.work_order(range(n_neurons) if target_rows is None else {int(r) for r in target_rows})
    step = max(1, batch_size if (first_pass_batch_size is None or create_graph) else first_pass_batch_size)
    oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    # nothing is backpropagated through this pass itself: the graph is detached, or replayed later
    plain = not create_graph and (replay or detach_result)
    chunks, start = [], 0
    if plain and shared_forward and _SHARED_FORWARD["ok"] and wanted:
        try:
            chunks.append(ctx.compute_rows_shared(
                wanted, batch_size=max(step, 32) if first_pass_batch_size is None else step))
            start = len(wanted)
        except oom:
            raise
        except (RuntimeError, NotImplementedError) as exc:
            _SHARED_FORWARD["ok"] = False
            warnings.warn(f"shared-forward attribution failed ({type(exc).__name__}: {str(exc)[:200]}); "
                          "using a forward copy per target from here on", stacklevel=2)
    while start < len(wanted):
        if verbose:
            print(f"    [graph] neuron rows {start}:{start + step} of {len(wanted)} attributed ({n_neurons} members)")
        try:
            chunk = ctx.compute_neuron_rows(wanted[start:start + step], create_graph=create_graph,
                                            math_attention=math_attention, detach=plain)
        except oom:
            if step == 1 or create_graph:
                raise
            step = max(1, step // 2)
            torch.cuda.empty_cache()
            continue
        chunks.append(chunk)
        start += step
    adjacency = torch.zeros(n_neurons, ctx.source_count, dtype=ctx.source_vectors.dtype, device=adapter.device)
    if chunks:
        # index_copy (out of place) so the student's rows stay in the autograd graph
        adjacency = adjacency.index_copy(
            0, torch.tensor(wanted, device=adapter.device, dtype=torch.long),
            torch.cat(chunks, dim=0).to(adjacency.dtype))
    if replay:
        adjacency = _replay_adjacency(ctx, adjacency, batch_size=batch_size, target_rows=target_rows,
                                      replay_rows=replay_rows)
    if detach_result:
        adjacency = adjacency.detach()
    return Graph(input_tokens=ctx.input_ids, neuron_locations=ctx.neuron_locations, adjacency_matrix=adjacency)

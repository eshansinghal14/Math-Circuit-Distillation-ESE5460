"""The neurons a graph is built over, and the gradient passes that give their inbound edges."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

from graph_loss.freeze import frozen_graph_edges, without_gradient_checkpointing

if TYPE_CHECKING:
    from graph_loss.hf_adapter import HFLlamaGraphAdapter


def _math_attention():
    """Route scaled_dot_product_attention to the math kernel: flash / memory-efficient
    attention have no double backward, which create_graph=True needs."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(SDPBackend.MATH)
    except ImportError:  # torch < 2.3
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)


class _StopForward(Exception):
    """Ends a forward once the last layer a chunk of targets reads has been captured."""


class HFAttributionContext:
    """The member neurons of one prompt's graph, from one forward pass (``setup_attribution``).

    ``neuron_locations`` is ``[n, 3]`` rows of (layer, position, neuron);
    ``target_encoders`` and ``source_vectors`` are ``[n, d_model]``. The sources
    of the graph are these neurons followed by the token embeddings.
    """

    def __init__(
        self,
        adapter: "HFLlamaGraphAdapter",
        input_ids: torch.Tensor,
        neuron_locations: torch.Tensor,
        target_encoders: torch.Tensor,
        source_vectors: torch.Tensor,
        embed_out: torch.Tensor,
        dtype: torch.dtype | None = None,
        freeze_attention: bool = False,
        freeze_rms_norm: bool = False,
    ):
        self.adapter = adapter
        self.input_ids = input_ids
        self.neuron_locations = neuron_locations
        self.target_encoders = target_encoders
        self.source_vectors = source_vectors
        self.embed_out = embed_out
        self.dtype = dtype
        # Stop-gradient the attention pattern / RMSNorm denominator during edge
        # attribution only (graph_loss.freeze).
        self.freeze_attention = freeze_attention
        self.freeze_rms_norm = freeze_rms_norm

    @property
    def n_neurons(self) -> int:
        return int(self.neuron_locations.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.input_ids.numel())

    @property
    def source_count(self) -> int:
        return self.n_neurons + self.n_tokens

    def _expanded_forward(self, batch_len: int, math_attention: bool = False, *,
                          n_tokens: int | None = None, last_layer: int | None = None):
        """A forward of ``batch_len`` copies of the sequence, one per target neuron.

        Returns ``(mlp_inputs, mlp_outputs, embed)``; the embedding and every MLP
        output require grad, so ``torch.autograd.grad`` can differentiate a target
        back to each of them.

        ``n_tokens`` forwards only the first that many tokens and ``last_layer`` stops
        once that layer's MLP input is captured (layers above it, the final norm and
        the unembedding are not run). A target at (layer L, position p) reads only
        layers below L and, attention being causal, positions up to p, so both leave
        its edges unchanged; the captures then cover ``last_layer + 1`` inputs and
        ``last_layer`` outputs of ``n_tokens`` positions.
        """
        adapter = self.adapter
        n_tokens = self.n_tokens if n_tokens is None else int(n_tokens)
        mlp_inputs: dict[int, torch.Tensor] = {}
        mlp_outputs: dict[int, torch.Tensor] = {}
        embed_out: torch.Tensor | None = None
        handles = []

        def embed_hook(_module, _inputs, output):
            nonlocal embed_out
            if not output.requires_grad:
                output = output.detach().requires_grad_(True)
            embed_out = output
            return output

        handles.append(adapter.embed_tokens.register_forward_hook(embed_hook))
        for layer_idx, layer in enumerate(adapter.layers):
            def _pre(m, inputs, *, idx=layer_idx):
                mlp_inputs[idx] = inputs[0]
                if idx == last_layer:
                    raise _StopForward

            def _out(m, _inputs, output, *, idx=layer_idx):
                if not output.requires_grad:
                    output = output.detach().requires_grad_(True)
                mlp_outputs[idx] = output
                return output

            handles.append(layer.mlp.register_forward_pre_hook(_pre))
            handles.append(layer.mlp.register_forward_hook(_out))

        try:
            with without_gradient_checkpointing(adapter.model), adapter.autocast_context(self.dtype), \
                    frozen_graph_edges(adapter.model, freeze_attention=self.freeze_attention,
                                       freeze_rms_norm=self.freeze_rms_norm), \
                    (_math_attention() if math_attention else contextlib.nullcontext()):
                try:
                    adapter.model(
                        input_ids=self.input_ids.reshape(1, -1)[:, :n_tokens].expand(batch_len, -1),
                        attention_mask=torch.ones(batch_len, n_tokens, dtype=torch.long, device=adapter.device),
                        use_cache=False,
                    )
                except _StopForward:
                    pass
        finally:
            for h in handles:
                h.remove()

        if embed_out is None:
            raise RuntimeError("Embedding hook did not capture the token embeddings.")
        want_in = adapter.n_layers if last_layer is None else last_layer + 1
        want_out = adapter.n_layers if last_layer is None else last_layer
        if len(mlp_inputs) != want_in or len(mlp_outputs) != want_out:
            raise RuntimeError(
                f"Expected {want_in} MLP inputs and {want_out} outputs, got {len(mlp_inputs)} and "
                f"{len(mlp_outputs)}.")
        return mlp_inputs, mlp_outputs, embed_out

    def _source_scores_from_grads(self, grads: tuple[torch.Tensor | None, ...], batch_len: int,
                                  detach: bool = False) -> torch.Tensor:
        """``[batch_len, source_count]`` edges from the gradients of ``batch_len`` targets.

        ``grads`` holds one entry per MLP layer (the gradient at that layer's
        output; None for a layer no target reads) followed by the gradient at the
        token embeddings. An edge is the gradient at the source's position dotted
        with what the source writes. Gradients of a truncated forward cover the
        first positions only; a source past them has no edge to these targets.

        ``detach`` reads the source vectors detached. Otherwise every chunk keeps its
        ``[targets, sources, d_model]`` products for a backward through the source
        vectors, which a detached graph (the teacher's, or the first pass of a replay)
        never runs: 0.4 GB per 16 targets of a 7000-source graph.
        """
        adapter = self.adapter
        source_vectors = self.source_vectors.detach() if detach else self.source_vectors
        dtype = source_vectors.dtype
        rows = torch.zeros(batch_len, self.source_count, dtype=dtype, device=adapter.device)
        layer_of = self.neuron_locations[:, 0]
        for layer_idx in range(adapter.n_layers):
            grad = grads[layer_idx]
            if grad is None:
                continue
            layer_indices = torch.where(layer_of == layer_idx)[0]
            if layer_indices.numel() == 0:
                continue
            positions = self.neuron_locations[layer_indices, 1]
            if grad.shape[1] < self.n_tokens:
                seen = positions < grad.shape[1]
                layer_indices, positions = layer_indices[seen], positions[seen]
                if layer_indices.numel() == 0:
                    continue
            scores = (grad[:, positions, :].to(dtype) * source_vectors[layer_indices].unsqueeze(0)).sum(dim=-1)
            rows = rows.scatter_add(1, layer_indices.unsqueeze(0).expand(batch_len, -1), scores)

        token_grad = grads[adapter.n_layers]
        if token_grad is not None:
            seen_tokens = token_grad.shape[1]
            token_vectors = (self.embed_out.detach() if detach else self.embed_out).squeeze(0)[:seen_tokens].to(dtype)
            token_scores = (token_grad.to(dtype) * token_vectors.unsqueeze(0)).sum(dim=-1)
            token_indices = torch.arange(self.n_neurons, self.n_neurons + seen_tokens, device=adapter.device,
                                         dtype=torch.long).unsqueeze(0).expand(batch_len, -1)
            rows = rows.scatter_add(1, token_indices, token_scores)
        return rows

    def work_order(self, rows) -> list[int]:
        """``rows`` sorted by (layer, position): neighbours then need about the same part
        of the network, which is what a truncated chunk saves on."""
        rows = [int(r) for r in rows]
        if not rows:
            return rows
        loc = self.neuron_locations[torch.tensor(rows, device=self.neuron_locations.device,
                                                 dtype=torch.long)].tolist()
        return [r for _, r in sorted(zip(((layer, pos) for layer, pos, _ in loc), rows))]

    def compute_rows_shared(self, rows, *, batch_size: int) -> torch.Tensor:
        """``[len(rows), source_count]`` inbound edges of ``rows``, in their order, detached.

        The same edges as :meth:`compute_neuron_rows`, for a graph nothing is
        backpropagated through (the teacher's, or the first pass of a replay), at
        about half the cost: the copies of the sequence that method forwards are all
        identical, so here the sequence is forwarded ONCE and only the backward is
        batched over targets (``is_grads_batched``: a vmap over the backward pass).

        Targets are split by position into a few groups, each with its own forward
        cut at the group's last position and highest layer; within a group they go
        by layer, so a chunk's backward starts at its own highest layer. A chunk
        holds as many targets as cost what ``batch_size`` full-depth, full-length
        ones would (at most 8x as many), and halves on out-of-memory.
        """
        adapter = self.adapter
        rows = [int(r) for r in rows]
        out = torch.zeros(len(rows), self.source_count, dtype=self.source_vectors.dtype, device=adapter.device)
        if not rows:
            return out
        loc = self.neuron_locations[torch.tensor(rows, device=self.neuron_locations.device,
                                                 dtype=torch.long)].tolist()
        n_layers, enc = adapter.n_layers, self.target_encoders
        oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
        by_position = sorted(range(len(rows)), key=lambda i: (loc[i][1], loc[i][0]))
        n_groups = max(1, min(8, len(rows) // 256))
        size = -(-len(rows) // n_groups)
        budget = max(1, batch_size) * n_layers * self.n_tokens      # target x layer x token units per chunk
        for g in range(0, len(by_position), size):
            group = sorted(by_position[g:g + size], key=lambda i: (loc[i][0], loc[i][1]))
            n_tokens = min(self.n_tokens, max(2, max(loc[i][1] for i in group) + 1))
            mlp_in, mlp_out, embed = self._expanded_forward(
                1, math_attention=True, n_tokens=n_tokens, last_layer=max(loc[i][0] for i in group))
            start = 0
            while start < len(group):
                n = min(len(group) - start, 8 * max(1, batch_size))
                while n > 1 and n * (loc[group[start + n - 1]][0] + 1) * n_tokens > budget:
                    n -= 1
                ids = group[start:start + n]
                layers = [loc[i][0] for i in ids]
                positions = torch.tensor([loc[i][1] for i in ids], device=adapter.device, dtype=torch.long)
                members = torch.tensor([rows[i] for i in ids], device=enc.device, dtype=torch.long)
                try:
                    terms, a = [], 0
                    while a < n:                      # consecutive targets of one layer
                        b = a
                        while b < n and layers[b] == layers[a]:
                            b += 1
                        x = mlp_in[layers[a]][0, positions[a:b]].to(enc.dtype)
                        terms.append((x * enc[members[a:b]].detach()).sum(dim=-1))
                        a = b
                    targets = torch.cat(terms)
                    read = layers[-1]                 # MLP outputs these targets read: the layers below
                    grads = torch.autograd.grad(
                        targets, [mlp_out[i] for i in range(read)] + [embed],
                        grad_outputs=torch.eye(n, dtype=targets.dtype, device=targets.device),
                        is_grads_batched=True, retain_graph=True, allow_unused=True)
                    grads = [None if grad is None else grad.squeeze(1) for grad in grads]
                    grads = tuple(grads[:read]) + (None,) * (n_layers - read) + (grads[read],)
                    scores = self._source_scores_from_grads(grads, n, detach=True)
                except oom:
                    if n == 1:
                        raise
                    budget = max(1, budget // 2)
                    del terms
                    torch.cuda.empty_cache()
                    continue
                out[torch.tensor(ids, device=out.device, dtype=torch.long)] = scores.detach()
                del grads, scores, targets, terms
                start += n
            del mlp_in, mlp_out, embed
        return out

    def compute_rows_shared_graph(self, rows) -> torch.Tensor:
        """``[len(rows), source_count]`` inbound edges of ``rows``, in their order, differentiable with
        respect to the model: what ``compute_neuron_rows(rows, create_graph=True)`` returns, from ONE
        forward of the sequence instead of one copy per target.

        The backward is batched over the targets (``is_grads_batched``) and keeps its graph, so a
        later backward through the rows runs the double backward. The copies the other method
        forwards are identical, so their forward, and the part of the double backward that runs
        back through it, are paid once here instead of once per target. The forward stops at the
        highest layer and last position the targets read.
        """
        adapter = self.adapter
        rows = [int(r) for r in rows]
        loc = self.neuron_locations[torch.tensor(rows, device=self.neuron_locations.device,
                                                 dtype=torch.long)].tolist()
        n, n_layers, enc = len(rows), adapter.n_layers, self.target_encoders
        order = sorted(range(n), key=lambda i: (loc[i][0], loc[i][1]))
        layers = [loc[i][0] for i in order]
        positions = torch.tensor([loc[i][1] for i in order], device=adapter.device, dtype=torch.long)
        members = torch.tensor([rows[i] for i in order], device=enc.device, dtype=torch.long)
        n_tokens = min(self.n_tokens, max(2, int(positions.max()) + 1))
        mlp_in, mlp_out, embed = self._expanded_forward(1, math_attention=True, n_tokens=n_tokens,
                                                        last_layer=layers[-1])
        terms, a = [], 0
        while a < n:                                  # consecutive targets of one layer
            b = a
            while b < n and layers[b] == layers[a]:
                b += 1
            x = mlp_in[layers[a]][0, positions[a:b]].to(enc.dtype)
            terms.append((x * enc[members[a:b]].detach()).sum(dim=-1))
            a = b
        targets = torch.cat(terms)
        read = layers[-1]                             # MLP outputs these targets read: the layers below
        grads = torch.autograd.grad(
            targets, [mlp_out[i] for i in range(read)] + [embed],
            grad_outputs=torch.eye(n, dtype=targets.dtype, device=targets.device),
            is_grads_batched=True, create_graph=True, retain_graph=True, allow_unused=True)
        grads = [None if grad is None else grad.squeeze(1) for grad in grads]
        grads = tuple(grads[:read]) + (None,) * (n_layers - read) + (grads[read],)
        scores = self._source_scores_from_grads(grads, n)
        back = [0] * n
        for k, i in enumerate(order):
            back[i] = k
        return scores[torch.tensor(back, device=scores.device, dtype=torch.long)]

    def compute_neuron_rows(self, rows, *, create_graph: bool, math_attention: bool | None = None,
                            truncate: bool = True, detach: bool = False) -> torch.Tensor:
        """``[len(rows), source_count]`` inbound edges of the listed neurons.

        Target ``i`` at (layer, position) is ``<mlp_input[layer][position],
        target_encoder_i>`` on its own copy of the sequence; one backward gives its
        gradient at every MLP output and embedding. ``math_attention`` (default:
        ``create_graph``) runs the forward on the math attention kernel, which a
        double backward needs; a replayed graph's first, non-differentiable pass
        sets it too so its values match the recompute.

        ``truncate`` (default) runs the forward only up to the highest layer and the
        last position these targets sit at (see :meth:`_expanded_forward`); the edges
        are the same, the pass is cheaper the lower and earlier the chunk's targets.
        ``detach`` returns the rows detached without keeping the products a backward
        through the source vectors would need (see :meth:`_source_scores_from_grads`).
        """
        rows = [int(r) for r in rows]
        batch_len = len(rows)
        locations = self.neuron_locations[torch.tensor(rows, device=self.neuron_locations.device,
                                                       dtype=torch.long)].tolist()
        n_layers = self.adapter.n_layers
        last_layer = max(layer for layer, _, _ in locations) if truncate else None
        # Never one token: attention over a single position is an outer product, which torch >= 2.14
        # hands to a Triton kernel that needs a C compiler on the machine.
        n_tokens = min(self.n_tokens, max(2, max(pos for _, pos, _ in locations) + 1)) if truncate else None
        mlp_inputs, mlp_outputs, embed = self._expanded_forward(
            batch_len, math_attention=create_graph if math_attention is None else math_attention,
            n_tokens=n_tokens, last_layer=last_layer)
        terms = []
        for batch_idx, (row_idx, (layer_idx, pos_idx, _)) in enumerate(zip(rows, locations)):
            terms.append(
                (mlp_inputs[layer_idx][batch_idx, pos_idx].to(self.target_encoders.dtype)
                 * self.target_encoders[row_idx].detach()).sum())
        read = n_layers if last_layer is None else last_layer   # MLP outputs captured: layers below the last
        sources = [mlp_outputs[i] for i in range(read)] + [embed]
        grads = torch.autograd.grad(
            torch.stack(terms).sum(), sources,
            retain_graph=create_graph, create_graph=create_graph, allow_unused=True)
        grads = tuple(grads[:read]) + (None,) * (n_layers - read) + (grads[read],)
        scores = self._source_scores_from_grads(grads, batch_len, detach=detach)
        return scores.detach() if detach else scores

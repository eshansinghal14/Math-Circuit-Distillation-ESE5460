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

    def _expanded_forward(self, batch_len: int, math_attention: bool = False):
        """A forward of ``batch_len`` copies of the sequence, one per target neuron.

        Returns ``(mlp_inputs, mlp_outputs, embed)``; the embedding and every MLP
        output require grad, so ``torch.autograd.grad`` can differentiate a target
        back to each of them.
        """
        adapter = self.adapter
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
                adapter.model(
                    input_ids=self.input_ids.expand(batch_len, -1),
                    attention_mask=torch.ones(batch_len, self.input_ids.numel(), dtype=torch.long,
                                              device=adapter.device),
                    use_cache=False,
                )
        finally:
            for h in handles:
                h.remove()

        if embed_out is None:
            raise RuntimeError("Embedding hook did not capture the token embeddings.")
        if len(mlp_inputs) != adapter.n_layers or len(mlp_outputs) != adapter.n_layers:
            raise RuntimeError(
                f"Expected {adapter.n_layers} layer captures, got {len(mlp_inputs)} inputs and "
                f"{len(mlp_outputs)} outputs.")
        return mlp_inputs, mlp_outputs, embed_out

    def _source_scores_from_grads(self, grads: tuple[torch.Tensor | None, ...], batch_len: int) -> torch.Tensor:
        """``[batch_len, source_count]`` edges from the gradients of ``batch_len`` targets.

        ``grads`` holds one entry per MLP layer (the gradient at that layer's
        output) followed by the gradient at the token embeddings. An edge is the
        gradient at the source's position dotted with what the source writes.
        """
        adapter = self.adapter
        dtype = self.source_vectors.dtype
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
            scores = (grad[:, positions, :].to(dtype) * self.source_vectors[layer_indices].unsqueeze(0)).sum(dim=-1)
            rows = rows.scatter_add(1, layer_indices.unsqueeze(0).expand(batch_len, -1), scores)

        token_grad = grads[adapter.n_layers]
        if token_grad is not None:
            token_vectors = self.embed_out.squeeze(0).to(dtype)
            token_scores = (token_grad.to(dtype) * token_vectors.unsqueeze(0)).sum(dim=-1)
            token_indices = torch.arange(self.n_neurons, self.source_count, device=adapter.device,
                                         dtype=torch.long).unsqueeze(0).expand(batch_len, -1)
            rows = rows.scatter_add(1, token_indices, token_scores)
        return rows

    def compute_neuron_rows(self, rows, *, create_graph: bool, math_attention: bool | None = None) -> torch.Tensor:
        """``[len(rows), source_count]`` inbound edges of the listed neurons.

        Target ``i`` at (layer, position) is ``<mlp_input[layer][position],
        target_encoder_i>`` on its own copy of the sequence; one backward gives its
        gradient at every MLP output and embedding. ``math_attention`` (default:
        ``create_graph``) runs the forward on the math attention kernel, which a
        double backward needs; a replayed graph's first, non-differentiable pass
        sets it too so its values match the recompute.
        """
        rows = [int(r) for r in rows]
        batch_len = len(rows)
        mlp_inputs, mlp_outputs, embed = self._expanded_forward(
            batch_len, math_attention=create_graph if math_attention is None else math_attention)
        locations = self.neuron_locations[torch.tensor(rows, device=self.neuron_locations.device,
                                                       dtype=torch.long)].tolist()
        terms = []
        for batch_idx, (row_idx, (layer_idx, pos_idx, _)) in enumerate(zip(rows, locations)):
            terms.append(
                (mlp_inputs[layer_idx][batch_idx, pos_idx].to(self.target_encoders.dtype)
                 * self.target_encoders[row_idx].detach()).sum())
        sources = [mlp_outputs[i] for i in range(self.adapter.n_layers)] + [embed]
        grads = torch.autograd.grad(
            torch.stack(terms).sum(), sources,
            retain_graph=create_graph, create_graph=create_graph, allow_unused=True)
        return self._source_scores_from_grads(grads, batch_len)

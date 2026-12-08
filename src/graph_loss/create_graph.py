"""Graph pipeline for one prompt: choose the supernodes, attribute their edges, aggregate.

    membership, logit_ids, logits = choose_membership(adapter, prompt, nodes_per_label=100)
    result = create_graph(adapter, prompt, membership=membership, target_rows="last")

``create_graph`` without ``membership`` chooses it on the same model first. The
trainer passes a stored membership for the student (pinned membership) and lets
the teacher choose its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graph_loss.attribution.attribute import attribute_edges, score_neurons, setup_attribution
from graph_loss.graph import (
    OUTPUT_NODE_LABEL,
    Graph,
    RowAnchor,
    SuperGraph,
    aggregate_supernode_adjacency,
    scored_supernodes,
    select_membership,
    spread_members,
    supernode_member_terms,
)
from graph_loss.hf_adapter import HFLlamaGraphAdapter

TARGET_ROWS = ("all", "last")

# Draws the members a sampled row is built from (row_sample). Its own generator, so the draw does not
# move the trainer's random stream.
_ROW_SAMPLER = torch.Generator(device="cpu")
_ROW_SAMPLER.manual_seed(0)


@dataclass
class GraphPipelineResult:
    graph: Graph
    supergraph: SuperGraph
    # Tokens of the attributed prediction, when the membership was chosen here.
    logit_token_ids: torch.Tensor | None = None
    # The model's own logits at the target position, when the membership was chosen here.
    target_position_logits: torch.Tensor | None = None
    # Each scored supernode's members' terms of its row (create_graph's ``member_terms``).
    member_terms: dict[int, RowAnchor] | None = None


def choose_membership(
    adapter: HFLlamaGraphAdapter,
    prompt: str | torch.Tensor | list[int],
    *,
    nodes_per_label: int = 100,
    position_bands: int = 1,
    output_positions: str = "all",
    attribution_targets: torch.Tensor | None = None,
    dla_model_logits: torch.Tensor | None = None,
    top_k_logits: float | None = 0.95,
    temperature: float = 1.0,
    dtype: torch.dtype | None = None,
) -> tuple[list[tuple[str, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Score every neuron of ``prompt`` on ``adapter``'s model and group the best into supernodes.

    ``attribution_targets`` (token ids) and ``dla_model_logits`` (a ``[d_vocab]``
    logit vector) fix the prediction the neurons are scored against; the trainer
    passes the teacher's for the student, so both models' nodes are chosen against
    the same tokens with the same weights. Both default to the model's own
    prediction at the last token.

    Returns ``(membership, logit_token_ids, target_position_logits)``; see
    graph.select_membership for the membership.
    """
    input_ids = adapter.ensure_tokenized(prompt)
    scores = score_neurons(
        adapter, input_ids, dtype,
        target_ids=attribution_targets,
        ref_logits=dla_model_logits,
        top_k_logits=top_k_logits,
        temperature=temperature,
    )
    membership = select_membership(scores, adapter.tokenizer, input_ids, nodes_per_label, position_bands,
                                   output_positions)
    return membership, scores.logit_ids, scores.logits


def create_graph(
    adapter: HFLlamaGraphAdapter,
    prompt: str | torch.Tensor | list[int],
    *,
    membership: list[tuple[str, torch.Tensor]] | None = None,
    nodes_per_label: int = 100,
    position_bands: int = 1,
    output_positions: str = "all",
    attribution_targets: torch.Tensor | None = None,
    dla_model_logits: torch.Tensor | None = None,
    top_k_logits: float | None = 0.95,
    temperature: float = 1.0,
    batch_size: int = 512,
    dtype: torch.dtype | None = None,
    build_create_graph: bool | str = False,
    detach_result: bool | None = None,
    supergraph_aggregation: str = "normalised",
    freeze_attention: bool = False,
    freeze_rms_norm: bool = False,
    target_rows: str | tuple = "all",        # "all", "last", or the supernode indices to attribute
    row_targets: int = 0,
    row_sample: tuple[int, int] | None = None,
    row_anchor: dict[int, RowAnchor] | None = None,
    member_terms: bool = False,
    replay_rows: int = 0,
    first_pass_batch_size: int | None = None,
    verbose: bool = False,
) -> GraphPipelineResult:
    """The attribution graph of ``prompt`` over its supernodes' members, and its supernode adjacency.

    ``membership``: the supernodes to build on (pinned membership); None chooses
    them on this model with :func:`choose_membership` (the arguments from
    ``nodes_per_label`` to ``temperature`` apply only then).

    The graph holds the union of the supernodes' members and nothing else: sources
    are those neurons plus the token embeddings.

    ``target_rows``: "all" attributes every member's inbound row; "last" only the
    members of the supernodes --graph-rows last scores (graph.scored_supernodes) and
    leaves the other rows zero.

    ``row_targets``: 0 attributes every member of a scored supernode. m > 0 attributes
    only its top m members (a membership lists them best first) and the supernode's
    row is the average over those m; every member is still a source column. Each
    target costs a backward pass and sources come free, so this sets a graph's cost.

    ``row_sample`` ``(position node, output node)``: attribute that many members of each scored
    supernode, drawn afresh on every call and spread over the node's positions and layers
    (graph.spread_members); the row is their weighted mean, or with ``row_anchor`` the anchored
    estimate of aggregate_supernode_adjacency. A count of 0, or one no smaller than the node, keeps
    every member. ``member_terms`` returns every scored supernode's members' terms (an anchor) in
    the result; it needs every member attributed.

    ``replay_rows`` / ``first_pass_batch_size``: see attribute_edges. The first leaves the graph exact
    and samples the rows its training gradient is replayed on; the second only changes chunking.

    ``build_create_graph``: False, True or "replay", see attribute_edges; when it is
    set, the supernode adjacency is differentiable with respect to the model.
    ``freeze_attention`` / ``freeze_rms_norm`` stop-gradient the attention pattern
    and the RMSNorm denominator during edge attribution (graph_loss.freeze).
    """
    if isinstance(target_rows, str) and target_rows not in TARGET_ROWS:
        raise ValueError(f"target_rows must be one of {TARGET_ROWS}, got {target_rows!r}")
    input_ids = adapter.ensure_tokenized(prompt)
    logit_ids = target_logits = None
    if membership is None:
        membership, logit_ids, target_logits = choose_membership(
            adapter, input_ids,
            nodes_per_label=nodes_per_label, position_bands=position_bands, output_positions=output_positions,
            attribution_targets=attribution_targets, dla_model_logits=dla_model_logits,
            top_k_logits=top_k_logits, temperature=temperature, dtype=dtype,
        )

    # Member neurons, each once, sorted by (layer, position, neuron).
    locations = torch.unique(torch.cat([locs for _, locs in membership]), dim=0)
    index = {tuple(loc): i for i, loc in enumerate(locations.tolist())}
    supernodes = [[index[tuple(loc)] for loc in locs.tolist()] for _, locs in membership]
    supernode_labels = [[label] for label, _ in membership]
    scored = (set(range(len(supernodes))) if target_rows == "all"
              else scored_supernodes(supernode_labels, target_rows))
    row_members = row_subset = None
    if row_sample is not None:
        if row_targets > 0:
            raise ValueError("row_targets and row_sample both choose a row's members; set one")
        if member_terms:
            raise ValueError("member_terms needs every member's row; it cannot be combined with row_sample")
        row_members = [
            spread_members(sn, locations, row_sample[1] if label == OUTPUT_NODE_LABEL else row_sample[0],
                           _ROW_SAMPLER) if t in scored else []
            for t, (sn, (label, _)) in enumerate(zip(supernodes, membership))]
        row_subset = sorted({i for members in row_members for i in members})
    elif row_targets > 0:
        row_members = [sn[:row_targets] if t in scored else [] for t, sn in enumerate(supernodes)]
        row_subset = sorted({i for members in row_members for i in members})
    elif target_rows != "all":
        row_subset = sorted({i for t in scored for i in supernodes[t]})

    ctx = setup_attribution(adapter, input_ids, locations, dtype,
                            freeze_attention=freeze_attention, freeze_rms_norm=freeze_rms_norm)
    graph = attribute_edges(ctx, batch_size=batch_size, create_graph=build_create_graph,
                            detach_result=detach_result, target_rows=row_subset, replay_rows=replay_rows,
                            first_pass_batch_size=first_pass_batch_size, verbose=verbose)
    with torch.set_grad_enabled(graph.adjacency_matrix.requires_grad):
        adjacency = aggregate_supernode_adjacency(graph, supernodes, aggregation=supergraph_aggregation,
                                                  row_members=row_members, row_anchor=row_anchor)
    terms = None
    if member_terms:
        if row_targets > 0 or supergraph_aggregation != "normalised":
            raise ValueError("member_terms needs every member attributed and the normalised aggregation")
        terms = supernode_member_terms(graph, supernodes, scored)
    return GraphPipelineResult(
        graph=graph,
        supergraph=SuperGraph(adjacency, supernodes, supernode_labels),
        logit_token_ids=logit_ids,
        target_position_logits=target_logits,
        member_terms=terms,
    )

"""Graph containers, supernode membership and the supernode adjacency both models are compared on."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from graph_loss.attribution.attribute import NeuronScores

OUTPUT_NODE_LABEL = "dla"
# Where the output node's neurons may sit: anywhere in the prompt, or only at the attributed (last) token.
OUTPUT_NODE_POSITIONS = ("all", "last")


@dataclass
class Graph:
    """Neuron-level attribution graph of one prompt.

    ``adjacency_matrix`` is ``[n_neurons, n_neurons + n_tokens]``: rows are target
    neurons, columns the member neurons followed by the token embeddings.
    ``neuron_locations`` is ``[n_neurons, 3]`` rows of (layer, position, neuron).
    """

    input_tokens: torch.Tensor
    neuron_locations: torch.Tensor
    adjacency_matrix: torch.Tensor

    @property
    def n_neurons(self) -> int:
        return int(self.neuron_locations.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.input_tokens.numel())


class SuperGraph(NamedTuple):
    supernode_adjacency_matrix: torch.Tensor
    supernodes: list[list[int]]
    supernode_labels: list[list[str]] | None = None


# --graph-share-floor; see set_share_floor. 0 is the original construction.
_SHARE_FLOOR = 0.0


def set_share_floor(floor: float) -> None:
    """--graph-share-floor delta for the ``normalised`` aggregation (0, the default: unchanged).

    normalize_matrix divides each neuron's |inbound| row by its own sum, so a neuron
    whose inbound attribution is nearly zero still contributes a full unit of share
    mass, and the gradient of those shares grows like 1 / sum: a pinned member that
    falls quiet makes the loss arbitrarily sharp (tool calls, 2026-11-28: |g_graph|
    1.5 -> 49 in four steps, then KD 0.05 -> 4.0). With delta > 0 each neuron row is
    divided by (sum + delta * mean neuron-row sum of the graph, detached), so a quiet
    neuron's shares shrink smoothly to zero and their gradient is bounded by about
    1 / (delta * mean); frac_external becomes the floored external mass
    (total - internal) instead of the ratio (total - internal) / total, whose
    denominator would cancel the floor. A row with sum >> delta * mean changes by
    O(delta). Module-level like utils.set_bos_mode, so the teacher's target and the
    student's graph go through the same arithmetic; the teacher-target cache key
    records it.
    """
    global _SHARE_FLOOR
    if floor < 0:
        raise ValueError(f"share floor must be >= 0, got {floor}")
    _SHARE_FLOOR = float(floor)


def share_floor() -> float:
    """The active floor; see :func:`set_share_floor`."""
    return _SHARE_FLOOR


def normalize_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """|matrix| with each row divided by its sum. Under --graph-share-floor each row is
    divided by sum + floor * (mean nonzero row sum) instead; see set_share_floor."""
    math_dtype = torch.float32 if matrix.dtype in (torch.float16, torch.bfloat16) else matrix.dtype
    normalized = matrix.to(dtype=math_dtype).abs()
    sums = normalized.sum(dim=1, keepdim=True)
    if _SHARE_FLOOR > 0:
        row_sums = sums.detach()
        nonzero = row_sums[row_sums > 0]
        if nonzero.numel():
            return normalized / (sums + _SHARE_FLOOR * nonzero.mean()).clamp(min=1e-10)
    return normalized / sums.clamp(min=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# Membership: which neurons form each supernode
# ─────────────────────────────────────────────────────────────────────────────

def occurrence_labels(tokenizer, token_ids: list[int], prefix: str) -> list[str | None]:
    """One label per token position (``None`` for a leading BOS): ``<prefix>:<token>``,
    and ``<prefix>:<token>#k`` for the k-th occurrence of a token (k >= 2).

    Teacher and student see the same token sequence, so the labels line up position
    for position.
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    start = 1 if (bos_id is not None and token_ids and token_ids[0] == bos_id) else 0
    seen: dict[str, int] = {}
    labels: list[str | None] = [None] * start
    for token_id in token_ids[start:]:
        try:
            token_str = tokenizer.decode([int(token_id)])
        except Exception:
            token_str = str(token_id)
        seen[token_str] = seen.get(token_str, 0) + 1
        labels.append(f"{prefix}:{token_str}" if seen[token_str] == 1 else f"{prefix}:{token_str}#{seen[token_str]}")
    return labels


def select_membership(
    scores: "NeuronScores",
    tokenizer,
    input_ids: torch.Tensor,
    nodes_per_label: int,
    bands: int = 1,
    output_positions: str = "all",
) -> list[tuple[str, torch.Tensor]]:
    """The supernodes of a prompt as ``[(label, [m, 3] (layer, position, neuron) cpu tensor)]``.

    Chosen from every MLP neuron of the model, with no candidate pool:

    * one **position node** per token position (``pos:<token>``, in position
      order): the ``nodes_per_label`` neurons located at that position, over all
      layers, with the highest influence score. Membership is defined by where a
      neuron sits, which is the same in teacher and student by construction.
      ``bands`` > 1 splits each position into that many equal depth bands (by
      relative layer, so a 24- and a 28-layer model share the bands), labelled
      ``pos:<token>/b<i>``, each with its own ``nodes_per_label`` neurons.
    * the **output node** (``dla``, listed last): the ``nodes_per_label`` neurons
      with the highest output score, i.e. whose direct effect on the logits is
      closest to the reference output distribution. ``output_positions`` "all"
      takes them from anywhere in the prompt; "last" only from the last token, the
      one position whose MLP writes reach the attributed logits directly (a neuron
      at an earlier token is scored on its effect on that token's own logits).

    A neuron can belong to its position node and to the output node. A leading BOS
    gets no node and its neurons are never chosen.
    """
    if output_positions not in OUTPUT_NODE_POSITIONS:
        raise ValueError(f"output_positions must be one of {OUTPUT_NODE_POSITIONS}, got {output_positions!r}")
    influence, output = scores.influence, scores.output
    n_layers, n_pos, d_mlp = influence.shape
    k = int(nodes_per_label)
    bands = max(1, int(bands))
    labels = occurrence_labels(tokenizer, input_ids.detach().cpu().tolist(), "pos")
    positions = [p for p, label in enumerate(labels) if label is not None]
    band_of = (torch.arange(n_layers, device=influence.device) * bands) // n_layers
    by_position = influence.permute(1, 0, 2)                                    # [n_pos, n_layers, d_mlp]

    members: dict[tuple[int, int], torch.Tensor] = {}
    for b in range(bands):
        layers = torch.where(band_of == b)[0]
        if layers.numel() == 0:
            continue
        flat = by_position[:, layers, :].reshape(n_pos, -1)
        top = torch.topk(flat, min(k, flat.shape[1]), dim=1).indices            # [n_pos, k], best first
        layer_of, neuron_of = layers[top // d_mlp], top % d_mlp
        for p in positions:
            members[(p, b)] = torch.stack([layer_of[p], torch.full_like(layer_of[p], p), neuron_of[p]], dim=1).cpu()

    membership: list[tuple[str, torch.Tensor]] = []
    for p in positions:
        for b in range(bands):
            if (p, b) in members:
                membership.append((f"{labels[p]}/b{b}" if bands > 1 else labels[p], members[(p, b)]))

    if output_positions == "last":
        last = n_pos - 1
        top = torch.topk(output[:, last, :].reshape(-1), min(k, n_layers * d_mlp)).indices
        locs = torch.stack([top // d_mlp, torch.full_like(top, last), top % d_mlp], dim=1)
    else:
        top = torch.topk(output.reshape(-1), min(k, output.numel())).indices
        locs = torch.stack([top // (n_pos * d_mlp), (top // d_mlp) % n_pos, top % d_mlp], dim=1)
    membership.append((OUTPUT_NODE_LABEL, locs.cpu()))
    return membership


def last_row_supernodes(supernode_labels) -> set[int]:
    """--graph-rows last: the output node and the node(s) of the final token position.

    Position nodes are listed in position order, so the last one is the position
    the graph attributes from (every depth band of it under ``bands`` > 1).
    """
    labels = [(l[0] if l else "") for l in (supernode_labels or [])]
    keep = {i for i, lab in enumerate(labels) if lab == OUTPUT_NODE_LABEL}
    tok = [i for i, lab in enumerate(labels) if lab.startswith("pos:")]
    if tok:
        base = re.sub(r"/b\d+$", "", labels[tok[-1]])
        keep.update(i for i in tok if re.sub(r"/b\d+$", "", labels[i]) == base)
    return keep


def label_token(label: str) -> str | None:
    """The token string of a position node's label (``pos:<token>``, ``pos:<token>#k``, either
    with ``/b<i>``); None for any other node."""
    if not label.startswith("pos:"):
        return None
    token = re.sub(r"/b\d+$", "", label[len("pos:"):])
    stripped = re.sub(r"#\d+$", "", token)
    return stripped if stripped else token


def filler_tokens_by_frequency(tokenizer, sequences, threshold: float) -> dict[str, float]:
    """Token strings found in at least ``threshold`` of ``sequences`` (lists of token ids, one per
    training example), with that fraction.

    These are the tokens the prompt format repeats in every example (section names, punctuation,
    template words); a token particular to some examples (a tool, an argument, a name, a number)
    stays below the threshold. Strings are decoded one token at a time, as occurrence_labels does.
    """
    counts: dict[str, int] = {}
    n = 0
    for ids in sequences:
        n += 1
        for token_str in {tokenizer.decode([int(t)]) for t in ids}:
            counts[token_str] = counts.get(token_str, 0) + 1
    return {tok: c / n for tok, c in counts.items() if n and c / n >= threshold}


def content_source_columns(supernode_labels, filler_tokens) -> list[int]:
    """Source nodes the last-token rows are compared on under a filler mask: every position node
    whose token is not in ``filler_tokens``, except the last position's own node(s) and the output
    node (a scored row's own position: flow inside one token, not routing between tokens)."""
    labels = [(l[0] if l else "") for l in (supernode_labels or [])]
    own = last_row_supernodes(supernode_labels)
    return [i for i, lab in enumerate(labels)
            if i not in own and label_token(lab) is not None and label_token(lab) not in filler_tokens]


def decision_source_rows(supernode_labels, W_T: torch.Tensor, filler_tokens, k: int) -> list[int]:
    """The ``k`` content source nodes the teacher's decision-token row reads most (--graph-source-rows).

    Their rows are the hop before the decision: for a two-hop lookup the decision row reads the
    request's tokens, and those tokens' rows read the context entry the request points at.
    """
    labels = [(l[0] if l else "") for l in (supernode_labels or [])]
    decision = [i for i in last_row_supernodes(supernode_labels) if labels[i] != OUTPUT_NODE_LABEL]
    cols = content_source_columns(supernode_labels, filler_tokens)
    if k <= 0 or not decision or not cols:
        return []
    W = W_T.detach().float().abs()
    weight = W[decision].sum(dim=0)[cols]
    # A candidate needs a row of its own to compare: weight on at least two content sources other
    # than itself (the first content tokens of a prompt have none or one, a trivial distribution).
    own_row = W[cols][:, cols] > 0
    has_row = (own_row.sum(dim=1) - own_row.diagonal().long()) >= 2
    weight = torch.where(has_row, weight, torch.full_like(weight, -1.0))
    top = [i for i in weight.topk(min(k, len(cols))).indices.tolist() if float(weight[i]) >= 0]
    return sorted(cols[i] for i in top)


def scored_supernodes(supernode_labels, graph_rows) -> set[int]:
    """Indices of the supernodes whose rows a --graph-rows choice scores (an explicit
    collection of indices is returned as it is)."""
    if not isinstance(graph_rows, str):
        return {int(i) for i in graph_rows}
    if graph_rows == "last":
        return last_row_supernodes(supernode_labels)
    raise ValueError(f"no row subset is defined for graph_rows={graph_rows!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Supernode adjacency
# ─────────────────────────────────────────────────────────────────────────────

SUPERGRAPH_AGGREGATIONS = ("normalised", "raw-signed")


class RowAnchor(NamedTuple):
    """Every member's term of one supernode's row at an earlier state of the model (detached).

    ``weights`` ``[members]`` are the members' frac_external and ``terms`` ``[members, K]`` the weight
    times the member's edges summed into each source supernode, in the supernode's member order, so
    the exact row is ``term_sum / weight_sum``. See aggregate_supernode_adjacency's ``row_anchor``.
    """

    weights: torch.Tensor
    terms: torch.Tensor
    weight_sum: torch.Tensor
    term_sum: torch.Tensor


def spread_members(members: list[int], locations: torch.Tensor, m: int, generator: torch.Generator) -> list[int]:
    """``m`` of a supernode's ``members`` (neuron indices into ``locations``), evenly spaced over the
    members sorted by (position, layer), from a random start. Every member is equally likely to be
    drawn (m / len(members)), and every stretch of positions and layers is represented.

    A node's row is a weighted mean of its members' own inbound distributions. Those differ mostly by
    where the member sits (a member sees only the sources at or before its own position), so a spread
    draw is a stratified sample: measured on tool-call graphs (2026-12-05), 16 spread members of an
    output node reproduce its row as well as 35 random ones.
    """
    n = len(members)
    if m <= 0 or m >= n:
        return list(members)
    loc = locations[torch.tensor(members, dtype=torch.long, device=locations.device)].tolist()
    order = sorted(range(n), key=lambda i: (loc[i][1], loc[i][0], loc[i][2]))
    start = float(torch.rand(1, generator=generator)) * (n / m)
    return [members[order[min(n - 1, int(start + k * n / m))]] for k in range(m)]


def _member_matrix(adj_norm: torch.Tensor, supernodes: list[list[int]], n_neurons: int) -> torch.Tensor:
    """``[n_neurons, K]``: entry (j, s) counts neuron j in supernode s, so
    ``block[:, :n_neurons] @ member_matrix`` sums every source supernode's columns at once."""
    cols = [s for s, sn in enumerate(supernodes) for _ in sn]
    idx = [j for sn in supernodes for j in sn]
    member_matrix = adj_norm.new_zeros(n_neurons, len(supernodes))
    member_matrix.index_put_(
        (torch.tensor(idx, device=adj_norm.device, dtype=torch.long),
         torch.tensor(cols, device=adj_norm.device, dtype=torch.long)),
        adj_norm.new_ones(len(idx)), accumulate=True)
    return member_matrix


def _member_terms(adj_norm, member_matrix, target_members, row_of, n_neurons, epsilon):
    """``(frac_external [m], edges into each source supernode [m, K])`` of the members ``row_of``."""
    block = adj_norm[row_of]                              # the row members' inbound rows
    total_input = block.sum(dim=1)
    internal_input = block[:, target_members].sum(dim=1)
    if _SHARE_FLOOR > 0:
        # floored external mass: a quiet member weighs ~0 (set_share_floor)
        frac_external = total_input - internal_input
    else:
        frac_external = (total_input - internal_input) / total_input.clamp(min=epsilon)
    return frac_external, block[:, :n_neurons] @ member_matrix


def supernode_member_terms(
    graph: Graph, supernodes: list[list[int]], nodes, *, epsilon: float = 1e-10,
) -> dict[int, RowAnchor]:
    """A :class:`RowAnchor` for each supernode in ``nodes`` whose members' rows ``graph`` attributes
    (``normalised`` aggregation), with the arithmetic of aggregate_supernode_adjacency."""
    adj_norm = normalize_matrix(graph.adjacency_matrix.detach())
    row_has_mass = (adj_norm != 0).any(dim=1).tolist()
    member_matrix = _member_matrix(adj_norm, supernodes, graph.n_neurons)
    out: dict[int, RowAnchor] = {}
    for t in sorted(nodes):
        members = supernodes[t]
        if not any(row_has_mass[i] for i in members):
            continue
        weights, edges = _member_terms(adj_norm, member_matrix, members, members, graph.n_neurons, epsilon)
        terms = weights.unsqueeze(1) * edges
        out[t] = RowAnchor(weights, terms, weights.sum(dim=0), terms.sum(dim=0))
    return out


def aggregate_supernode_adjacency(
    graph: Graph,
    supernodes: list[list[int]],
    *,
    aggregation: str = "normalised",
    epsilon: float = 1e-10,
    row_members: list[list[int]] | None = None,
    row_anchor: dict[int, RowAnchor] | None = None,
) -> torch.Tensor:
    """The ``K x K`` supernode adjacency for fixed membership; the one arithmetic the
    teacher's target and the student's differentiable graph both go through.

    ``normalised``: each target neuron's |inbound| edges are first divided by their
    sum over *all* sources (member neurons and token embeddings; normalize_matrix),
    then entry (t, s) is the frac_external-weighted mean over t's members of the sum
    over s's members. frac_external is the share of a member's inbound mass that
    comes from outside its own supernode. Every entry is a share of a unit of
    inbound mass; edge sign and the relative strength of rows are discarded.

    ``raw-signed``: entry (t, s) is the mean over t's members of the sum over s's
    members of the raw signed edges; the whole matrix is then divided once by its
    total |mass|, which removes the two models' overall scales and nothing else.

    ``row_members``: per supernode, the members whose inbound rows are averaged into
    its row (create_graph's ``row_targets``: a scored node's top few members; an empty
    list gives a zero row; create_graph's ``row_sample``: a fresh spread draw of its
    members). None averages over every member. The source columns, and the internal
    mass a member's weight discounts, always use the full membership.

    ``row_anchor`` (``normalised`` only): for a supernode listed there whose
    ``row_members`` are a sample of n of its N members, the row is the anchor's exact
    row plus the change of those n members' terms since the anchor, scaled by N / n:
    ``(term_sum + N/n * sum(term_i - anchor_term_i)) / (weight_sum + N/n * sum(w_i -
    anchor_w_i))``. With equally likely members this is unbiased for the exact
    numerator and denominator whatever the anchor's age, and its error comes from
    how differently the members have drifted since the anchor rather than from how
    different they are from each other. The gradient flows through the sampled
    members' terms. Entries the correction drives below zero are clamped.

    Built out of place (torch.stack) so gradient flows through the student's
    adjacency into the model.
    """
    if aggregation not in SUPERGRAPH_AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {SUPERGRAPH_AGGREGATIONS}, got {aggregation!r}")
    adjacency = graph.adjacency_matrix
    num_supernodes = len(supernodes)
    if num_supernodes == 0:
        return torch.zeros((0, 0), device=adjacency.device, dtype=adjacency.dtype)
    n_neurons = graph.n_neurons

    if aggregation == "normalised":
        adj_norm = normalize_matrix(adjacency)
        # Which neurons have an attributed (non-zero) row, read with one host sync for the
        # whole matrix instead of one per target supernode.
        row_has_mass = (adj_norm != 0).any(dim=1).tolist()
        member_matrix = _member_matrix(adj_norm, supernodes, n_neurons)
        rows = []
        for t, target_members in enumerate(supernodes):
            row_of = target_members if row_members is None else row_members[t]
            if not any(row_has_mass[i] for i in row_of):
                # No member has an attributed row (target rows restricted to the scored
                # supernodes): every entry below would be 0 / epsilon = 0.
                rows.append(adj_norm.new_zeros(num_supernodes))
                continue
            frac_external, sum_edges = _member_terms(adj_norm, member_matrix, target_members, row_of,
                                                     n_neurons, epsilon)
            anchor = None if row_anchor is None else row_anchor.get(t)
            if anchor is not None and len(row_of) < len(target_members):
                place = {j: i for i, j in enumerate(target_members)}
                at = torch.tensor([place[j] for j in row_of], device=adj_norm.device, dtype=torch.long)
                scale = len(target_members) / len(row_of)
                terms = frac_external.unsqueeze(1) * sum_edges
                numer = anchor.term_sum + scale * (terms - anchor.terms[at]).sum(dim=0)
                denom = anchor.weight_sum + scale * (frac_external - anchor.weights[at]).sum(dim=0)
                rows.append(numer.clamp(min=0) / denom.clamp(min=epsilon))
                continue
            weight_sum = frac_external.sum(dim=0).clamp(min=epsilon)
            rows.append((frac_external.unsqueeze(1) * sum_edges).sum(dim=0) / weight_sum)
        return torch.stack(rows)

    math_dtype = torch.float32 if adjacency.dtype in (torch.float16, torch.bfloat16) else adjacency.dtype
    A = adjacency.to(dtype=math_dtype)
    rows = []
    for t, target_members in enumerate(supernodes):
        row_of = target_members if row_members is None else row_members[t]
        if not row_of:
            rows.append(A.new_zeros(num_supernodes))
            continue
        A_t = A[row_of]
        rows.append(torch.stack([A_t[:, source_members].sum(dim=1).mean() for source_members in supernodes]))
    W = torch.stack(rows)
    return W / W.abs().sum().clamp(min=epsilon)

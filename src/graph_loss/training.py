"""Training-time graph auxiliary loss: teacher targets, their caches, and the student's loss and backward."""

from __future__ import annotations

import gc
import glob
import hashlib
import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import torch

from utils import bos_mode

from graph_loss.create_graph import choose_membership, create_graph
from graph_loss.graph import (SuperGraph, content_source_columns, decision_source_rows, last_row_supernodes,
                              share_floor)
from graph_loss.hf_adapter import HFLlamaGraphAdapter
from graph_loss.loss import compute_graph_loss

logger = logging.getLogger(__name__)

GRAPH_ROWS = ("all", "last")


@dataclass
class GraphAuxConfig:
    graph_dtype: torch.dtype | None = None
    # Neurons per supernode (each position node and the output node), teacher and student alike.
    nodes_per_label: int = 100
    # Depth bands each position is split into (graph.select_membership).
    position_bands: int = 1
    # Where the output node's neurons may sit: "all" positions or the "last" token only.
    output_positions: str = "all"
    # The attributed prediction: the fewest top logits reaching this probability mass
    # (at most 10), with probabilities taken at this temperature.
    top_k_logits: float | None = 0.95
    temperature: float = 1.0
    # Target neurons per attribution forward (one copy of the sequence each).
    teacher_graph_batch_size: int = 512
    student_graph_batch_size: int = 1
    verbose: bool = False

    graph_loss_type: Literal["jsd", "kld", "mse", "mse-norm", "mse-scale", "rel-mse"] = "jsd"
    # How the K x K supernode adjacency is aggregated from the attribution graph,
    # applied identically to teacher and student (graph.aggregate_supernode_adjacency).
    supergraph_aggregation: Literal["normalised", "raw-signed"] = "normalised"
    # Stop-gradient the attention pattern / RMSNorm denominator when computing
    # edges, for teacher and student alike. See graph_loss.freeze.
    freeze_attention: bool = False
    freeze_rms_norm: bool = False
    dataset_name: str = "local"
    # Control arm: scramble the teacher's target so it carries no information about
    # the teacher's routing while staying the same kind of object. Each row of the
    # K x K supernode adjacency is permuted by a fixed derangement of its columns,
    # one per row index, drawn once per K from scramble_seed and reused for every
    # prompt, so the fake target is consistent and learnable rather than fresh
    # noise. See scramble_teacher_rows.
    scramble_teacher_graph: bool = False
    scramble_seed: int = 0
    scramble_permutations: dict = field(default_factory=dict)
    # Per-prompt cache of the teacher's target (TeacherTargetCache); None
    # recomputes the teacher's graph for every prompt.
    teacher_target_cache: Any = None
    # Which supernode rows the loss scores: 'all', or 'last' (the output node's row
    # and the final position's row).
    graph_rows: str = "all"
    # Attribute only the neurons whose rows graph_rows scores. The scored rows are
    # unchanged; the other supernodes' rows come out zero.
    restrict_target_rows: bool = False
    # Target neurons per scored supernode (0 = every member): only a node's top
    # row_targets members are attributed and averaged into its row; every member is
    # still a source. The same rule on the teacher and the student.
    row_targets: int = 0
    # Student only: members attributed per scored node on each visit, (position node, output node),
    # drawn afresh and spread over the node (create_graph's row_sample); None = every member. The
    # teacher's target stays exact: it is built once per prompt and cached.
    row_sample: tuple[int, int] | None = None
    # With row_sample and pinned membership: estimate each sampled row from the exact row stored at
    # the prompt's first visit plus the sampled members' change since (graph.aggregate_supernode_
    # adjacency's row_anchor), re-anchoring after row_anchor_refresh visits of a prompt (0 = never).
    row_anchor: bool = False
    row_anchor_refresh: int = 0
    row_anchor_cache: dict = field(default_factory=dict)
    # Rows the full graph gradient is replayed on (0 = every attributed row): a sampled, importance-
    # weighted subset gives an unbiased gradient while the graph and its loss stay exact.
    replay_rows: int = 0
    # Row chunk of the student's plain (first) pass; None = student_graph_batch_size.
    student_first_pass_batch_size: int | None = None
    # Teacher edges kept per row by the loss (0 = all).
    graph_edge_topk: int = 0
    # Filler mask (graph_kd --graph-filler-frequency): token strings the prompt format repeats in most
    # training examples. The scored rows are compared only on the other tokens' nodes, without their
    # own position (graph.content_source_columns). None = every source. Applied by the loss, so the
    # teacher's cached targets do not depend on it.
    filler_tokens: frozenset | None = None
    # Power the scored rows' shares are raised to before the distance (1 = off); see --graph-row-power.
    row_power: float = 1.0
    # --graph-source-rows K (with the filler mask and graph_rows "last"): also score the rows of the K
    # content tokens the teacher's decision row reads most (graph.decision_source_rows), under the same
    # mask. The last-token rows keep half of the loss, the source rows share the other half. The
    # teacher's target then holds every row (it decides which rows these are); the student attributes
    # only the scored ones.
    source_rows: int = 0
    # Pinned student membership (graph_kd --pin-student-membership): each prompt's
    # student supernodes are chosen once on a frozen reference copy of the student
    # (membership_adapter) and stored in membership_cache, so the graph loss is a
    # smooth function of the current weights instead of re-choosing its nodes every
    # step. Without it the student's nodes are chosen on its current weights at
    # every visit.
    membership_adapter: Any = None
    membership_cache: Any = None
    # Differentiate through the edge attribution itself (create_graph=True on its
    # backward passes). By default the Jacobian between two neurons is a constant
    # and the graph gradient reaches the weights only through the source neurons'
    # write vectors (activation x W_out row); with this, the residual/attention
    # path that carries the edge is trained too. Costs a double backward.
    full_graph_gradient: bool = False
    # The same gradient recomputed one row chunk at a time inside the backward, so
    # memory no longer grows with the number of attributed rows (implies the above).
    full_graph_gradient_replay: bool = False
    # gc.collect() + torch.cuda.empty_cache() after every prompt's teacher target and
    # student graph (the default, which bounds peak memory on a 22 GB card), or only
    # once per batch. Memory housekeeping only; the numbers are the same either way.
    gc_every_prompt: bool = True

    def __post_init__(self) -> None:
        if self.graph_rows not in GRAPH_ROWS:
            raise ValueError(f"graph_rows must be one of {GRAPH_ROWS}, got {self.graph_rows!r}")
        if self.row_targets < 0:
            raise ValueError(f"row_targets must be >= 0, got {self.row_targets}")


# ─────────────────────────────────────────────────────────────────────────────
# Scrambled-target control
# ─────────────────────────────────────────────────────────────────────────────

def _derangements(k: int, rng: random.Random) -> list[list[int]]:
    """``k`` random derangements of ``range(k)``.

    A derangement has no fixed point, so no entry of a scrambled row stays at its
    true source. ``k < 2`` has no derangement and gets the identity.
    """
    perms: list[list[int]] = []
    for _ in range(k):
        if k < 2:
            perms.append(list(range(k)))
            continue
        while True:
            p = list(range(k))
            rng.shuffle(p)
            if all(p[i] != i for i in range(k)):
                perms.append(p)
                break
    return perms


_SCRAMBLE_LOG_SHAPES = 3


def scramble_teacher_rows(W_T: torch.Tensor, config: GraphAuxConfig) -> torch.Tensor:
    """Permute each row of the teacher's supernode adjacency by a fixed derangement.

    Row ``t`` of ``W_T`` is the teacher's routing profile for supernode ``t``:
    how much of its inbound weight comes from each source supernode. Scrambling
    reassigns those weights to the wrong sources, so the target keeps the
    teacher's numbers and per-row sparsity but says nothing about which
    supernode routes to which. The permutations are drawn once per matrix size
    ``K`` from ``config.scramble_seed`` and cached on the config, so every prompt
    of the same length is scrambled the same way for the whole run.
    """
    if W_T.ndim != 2 or W_T.shape[0] != W_T.shape[1]:
        raise ValueError(f"Expected a square supernode adjacency, got {tuple(W_T.shape)}")
    k = int(W_T.shape[0])
    perms = config.scramble_permutations.get(k)
    if perms is None:
        perms = _derangements(k, random.Random(config.scramble_seed * 1_000_003 + k))
        config.scramble_permutations[k] = perms
        if len(config.scramble_permutations) <= _SCRAMBLE_LOG_SHAPES:
            head = ", ".join(str(int(x)) for x in perms[0][:8])
            print(f"  [graph] scrambled teacher target: {k} x {k} (row 0: {head}, ...)")
    idx = torch.tensor(perms, device=W_T.device, dtype=torch.long)
    return torch.gather(W_T, 1, idx)


# ─────────────────────────────────────────────────────────────────────────────
# Teacher target cache
# ─────────────────────────────────────────────────────────────────────────────
#
# The teacher is frozen, so for a fixed teacher-side configuration its target for
# a prompt (the K x K supernode adjacency, the supernode labels, the logit-target
# ids and the reference logits) never changes. The cache below stores each
# prompt's target once, in one file per configuration. Entries are a few
# kilobytes, so a whole dataset's worth lives in memory and is written back
# atomically, merging with what another process may have added meanwhile. The
# reference logits are kept as their top-256 entries: the consumers use the top
# 100 tokens renormalised (output node) and the probability ratios of the logit
# targets, which the reconstruction reproduces.
#
# Staleness is handled by content, not by code version. The file records the
# digest of the graph_loss source it was written under; when a run opens it
# under different code, TeacherTargetCache.validate recomputes a few of its
# prompts with the current code and compares them with the stored entries. A
# refactor that changes no number keeps the file (and its hours of teacher
# work); a change that alters targets sets the file aside as stale and starts
# afresh. Hashing the code into the key instead threw the cache away on every
# commit that touched graph_loss, which during development is every day.

# 2: members chosen from every neuron (no candidate pool), 2026-12-05. Targets
# written under version 1 used the pool and are never reused.
TEACHER_TARGET_CACHE_VERSION = 2
_TEACHER_DLA_TOPK = 256  # >= attribute.OUTPUT_NODE_VOCAB


def graph_code_digest() -> str:
    """sha1 of every .py under graph_loss/ plus utils.py (tokenisation), so any
    change to how targets are built invalidates cached targets."""
    root = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    files.append(os.path.join(os.path.dirname(root), "utils.py"))
    h = hashlib.sha1()
    for path in files:
        if not os.path.isfile(path):
            continue
        h.update(os.path.relpath(path, os.path.dirname(root)).replace(os.sep, "/").encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def _target_rows(config: GraphAuxConfig) -> str:
    """Which neurons' rows create_graph attributes for this config (the teacher's target)."""
    if config.source_rows > 0:
        return "all"
    if config.restrict_target_rows and config.graph_rows == "last":
        return config.graph_rows
    return "all"


def teacher_target_cache_key(config: GraphAuxConfig, teacher_name: str) -> str:
    """Hash of everything the teacher's target depends on."""
    fields = {
        "version": TEACHER_TARGET_CACHE_VERSION,
        "teacher": teacher_name,
        "dataset": config.dataset_name,
        "nodes_per_label": config.nodes_per_label,
        "position_bands": config.position_bands,
        "output_positions": config.output_positions,
        "top_k_logits": config.top_k_logits,
        "temperature": config.temperature,
        "freeze_attention": config.freeze_attention,
        "freeze_rms_norm": config.freeze_rms_norm,
        "supergraph_aggregation": config.supergraph_aggregation,
        # A restricted target holds only the scored rows, so it is specific to them.
        "target_rows": _target_rows(config),
        "bos_mode": bos_mode(),
        "share_floor": share_floor(),
    }
    if config.row_targets:
        # Left out at 0 so the targets cached before the option existed keep their key.
        fields["row_targets"] = config.row_targets
    return hashlib.sha1(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _load_cache_file(path: str) -> tuple[dict[str, dict], dict[str, Any]]:
    """``(entries, meta)`` from a cache file; a file from before ``__meta__`` existed is all entries."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict) and "entries" in data and "__meta__" in data:
        return dict(data["entries"]), dict(data["__meta__"])
    return dict(data), {}


def _dla_top_ids(dla: dict | None, k: int = 100) -> list[int] | None:
    if dla is None:
        return None
    k = min(k, int(dla["vals"].numel()))
    order = torch.topk(dla["vals"].float(), k).indices
    return sorted(int(i) for i in dla["ids"][order].tolist())


def _entries_match(a: dict, b: dict, *, rtol: float = 1e-2, atol: float = 1e-4) -> str | None:
    """None if two entries describe the same target, else a one-line reason.

    Labels and logit-target ids must agree exactly; the adjacency to a
    tolerance that absorbs GPU non-determinism in the attribution; the
    reference logits must pick the same top-100 tokens.
    """
    if a["labels"] != b["labels"]:
        return f"supernode labels differ: {a['labels']} vs {b['labels']}"
    if not torch.equal(a["logit_ids"], b["logit_ids"]):
        return f"logit-target ids differ: {a['logit_ids'].tolist()} vs {b['logit_ids'].tolist()}"
    if tuple(a["adj"].shape) != tuple(b["adj"].shape):
        return f"adjacency shapes differ: {tuple(a['adj'].shape)} vs {tuple(b['adj'].shape)}"
    if not torch.allclose(a["adj"].float(), b["adj"].float(), rtol=rtol, atol=atol):
        return f"adjacency differs (max |diff| {(a['adj'].float() - b['adj'].float()).abs().max().item():.3g})"
    if _dla_top_ids(a["dla"]) != _dla_top_ids(b["dla"]):
        return "reference logits pick different top tokens"
    return None


class TeacherTargetCache:
    """Per-prompt teacher targets, persisted to one file per teacher-side configuration."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        self.entries: dict[str, dict] = {}
        self.meta: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
        self._dirty = 0
        if path and os.path.isfile(path):
            self.entries, self.meta = _load_cache_file(path)

    def __len__(self) -> int:
        return len(self.entries)

    def validate(
        self,
        compute: Callable[[str, Any], dict],
        *,
        n_probe: int = 2,
        log: Callable[[str], None] = print,
    ) -> bool:
        """Confirm the stored targets are what the current code produces.

        Skipped when the file was written under the current graph_loss source.
        Otherwise ``n_probe`` cached prompts are rebuilt with ``compute(prompt,
        answer)`` and compared entry by entry. On agreement the file is kept and
        stamped with the current digest; on disagreement it is renamed
        ``<path>.stale-<digest>`` and this cache starts empty. Returns whether
        the existing entries were kept.
        """
        current = graph_code_digest()
        stored = self.meta.get("code_digest")
        if not self.entries:
            self.meta["code_digest"] = current
            return True
        if stored == current:
            return True
        prompts = sorted(self.entries)[:n_probe]
        log(f"Teacher target cache was written under different code ({stored or 'unknown'} -> {current}); "
            f"rebuilding {len(prompts)} probe prompt(s) to check it still matches...")
        problems = []
        for prompt in prompts:
            old = self.entries[prompt]
            new = compute(prompt, old.get("answer", "0"))
            reason = _entries_match(old, new)
            if reason is not None:
                problems.append(f"{prompt!r}: {reason}")
        if not problems:
            self.meta["code_digest"] = current
            self._dirty += 1  # persist the new stamp on the next flush
            log(f"  probes match; keeping {len(self.entries)} cached targets")
            return True
        stale = f"{self.path}.stale-{stored or 'unknown'}"
        log("  WARNING: cached teacher targets no longer match the current code; setting the file aside "
            f"as {stale} and starting an empty cache.\n    " + "\n    ".join(problems))
        if self.path and os.path.isfile(self.path):
            os.replace(self.path, stale)
        self.entries = {}
        self.meta = {"code_digest": current}
        self._dirty = 0
        return False

    def get(self, prompt: str) -> dict | None:
        entry = self.entries.get(prompt)
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, prompt: str, entry: dict) -> None:
        self.entries[prompt] = entry
        self._dirty += 1

    def flush(self) -> bool:
        """Write new entries to ``path``, merged with whatever is there now. Returns whether it wrote."""
        if not self.path or self._dirty == 0:
            return False
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        merged: dict[str, dict] = {}
        if os.path.isfile(self.path):
            try:
                merged, _ = _load_cache_file(self.path)
            except Exception as e:  # a half-written file from a crash elsewhere
                logger.warning("could not read %s (%s); overwriting it", self.path, e)
        merged.update(self.entries)
        meta = dict(self.meta)
        meta.setdefault("code_digest", graph_code_digest())
        meta["version"] = TEACHER_TARGET_CACHE_VERSION
        tmp = f"{self.path}.tmp{os.getpid()}"
        torch.save({"__meta__": meta, "entries": merged}, tmp)
        os.replace(tmp, self.path)
        self.entries = merged
        self.meta = meta
        self._dirty = 0
        return True


class MembershipCache:
    """Pinned student memberships (``_pinned_membership``), kept on disk across runs.

    A membership is chosen on the frozen *untrained* student, so it is a pure function
    of the prompt, the student-side graph settings and the teacher's reference
    logits: identical for every seed, lambda and control that share those. Behaves
    as a plain dict until :meth:`attach` gives it a file; entries are loaded only
    when the file was written under the current graph_loss code
    (``graph_code_digest``), otherwise the cache starts empty and the file is
    overwritten on the next flush, since memberships are cheap to rebuild and unlike
    teacher targets have no probe check. The file name includes the GPU name, so a
    cache built on one card type is never reused on another.
    """

    def __init__(self) -> None:
        self.path: str | None = None
        self.entries: dict = {}
        self.meta: dict[str, Any] = {}
        self._dirty = 0

    def attach(self, path: str, log: Callable[[str], None] = print) -> None:
        self.path = path
        current = graph_code_digest()
        self.meta = {"code_digest": current}
        if os.path.isfile(path):
            try:
                data = torch.load(path, map_location="cpu", weights_only=False)
                stored = data.get("__meta__", {}).get("code_digest")
                if stored == current:
                    for k, v in data["entries"].items():
                        self.entries.setdefault(k, v)
                else:
                    log(f"Membership cache {path} was written under other code ({stored} -> {current}); "
                        "starting empty")
            except Exception as e:  # noqa: BLE001 - a half-written file from a crash elsewhere
                log(f"Membership cache {path} unreadable ({e}); starting empty")
        log(f"Membership cache: {path} ({len(self.entries)} prompts cached)")

    def __contains__(self, key) -> bool:
        return key in self.entries

    def __getitem__(self, key):
        return self.entries[key]

    def __setitem__(self, key, value) -> None:
        self.entries[key] = value
        if isinstance(key, str):
            self._dirty += 1

    def __len__(self) -> int:
        return len(self.entries)

    def flush(self) -> bool:
        """Write string-keyed entries to ``path``, merged with whatever is there now."""
        if not self.path or self._dirty == 0:
            return False
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        merged: dict = {}
        if os.path.isfile(self.path):
            try:
                data = torch.load(self.path, map_location="cpu", weights_only=False)
                if data.get("__meta__", {}).get("code_digest") == self.meta.get("code_digest"):
                    merged = dict(data["entries"])
            except Exception:  # noqa: BLE001
                pass
        merged.update({k: v for k, v in self.entries.items() if isinstance(k, str)})
        tmp = f"{self.path}.tmp{os.getpid()}"
        torch.save({"__meta__": self.meta, "entries": merged}, tmp)
        os.replace(tmp, self.path)
        self._dirty = 0
        return True


def membership_cache_key(config: GraphAuxConfig, teacher_key: str, student_name: str) -> str:
    """File stem for a run's pinned memberships: the teacher-target key (the student's
    nodes are chosen against the teacher's logit targets and reference logits) plus
    every student-side setting the membership depends on, plus the GPU."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    fields = {
        "student": student_name,
        "nodes_per_label": config.nodes_per_label,
        "position_bands": config.position_bands,
        "output_positions": config.output_positions,
        "top_k_logits": config.top_k_logits,
        "temperature": config.temperature,
        "dtype": str(config.graph_dtype),
        "gpu": gpu,
    }
    h = hashlib.sha1(repr(sorted(fields.items())).encode("utf-8")).hexdigest()[:10]
    return f"{teacher_key}-m{h}"


def _teacher_target_entry(
    supergraph: SuperGraph,
    logit_token_ids: torch.Tensor,
    dla_logits: torch.Tensor | None,
    answer: Any = None,
) -> dict:
    entry: dict[str, Any] = {
        "answer": None if answer is None else str(answer),
        "adj": supergraph.supernode_adjacency_matrix.detach().cpu().clone(),
        "supernodes": [[int(i) for i in sn] for sn in supergraph.supernodes],
        "labels": [list(lbls) for lbls in (supergraph.supernode_labels or [])],
        "logit_ids": logit_token_ids.detach().cpu().clone(),
        "dla": None,
    }
    if dla_logits is not None:
        k = min(_TEACHER_DLA_TOPK, int(dla_logits.numel()))
        vals, ids = torch.topk(dla_logits.detach().float(), k)
        entry["dla"] = {
            "ids": ids.cpu(), "vals": vals.cpu(),
            "vocab": int(dla_logits.numel()), "dtype": str(dla_logits.dtype).removeprefix("torch."),
        }
    return entry


def _teacher_target_from_entry(
    entry: dict, device: torch.device,
) -> tuple[SuperGraph, torch.Tensor, torch.Tensor | None]:
    supergraph = SuperGraph(
        supernode_adjacency_matrix=entry["adj"].to(device),
        supernodes=[list(sn) for sn in entry["supernodes"]],
        supernode_labels=[list(lbls) for lbls in entry["labels"]],
    )
    logit_ids = entry["logit_ids"].to(device)
    dla = entry["dla"]
    dla_logits: torch.Tensor | None = None
    if dla is not None:
        full = torch.full((dla["vocab"],), float("-inf"), dtype=torch.float32)
        full[dla["ids"]] = dla["vals"]
        dla_logits = full.to(dtype=getattr(torch, dla["dtype"]), device=device)
    return supergraph, logit_ids, dla_logits


# ─────────────────────────────────────────────────────────────────────────────
# Teacher target and student loss for one prompt
# ─────────────────────────────────────────────────────────────────────────────

def _compute_teacher_target(
    prompt: str,
    answer: Any,
    teacher_adapter: HFLlamaGraphAdapter,
    config: GraphAuxConfig,
    device: torch.device,
) -> tuple[SuperGraph, torch.Tensor, torch.Tensor]:
    """The teacher's supergraph, logit-target ids and reference logits for one prompt.

    The graph is built on ``prompt`` and attributes the prediction of its next
    token; ``answer`` is not read (the cache stores it next to the target). The
    reference logits are the teacher's own logits at the last prompt position,
    from the forward its nodes were chosen on.
    """
    with torch.enable_grad():
        result = create_graph(
            teacher_adapter,
            prompt,
            nodes_per_label=config.nodes_per_label,
            position_bands=config.position_bands,
            output_positions=config.output_positions,
            top_k_logits=config.top_k_logits,
            temperature=config.temperature,
            batch_size=config.teacher_graph_batch_size,
            verbose=config.verbose,
            build_create_graph=False,
            detach_result=True,
            supergraph_aggregation=config.supergraph_aggregation,
            freeze_attention=config.freeze_attention,
            freeze_rms_norm=config.freeze_rms_norm,
            target_rows=_target_rows(config),
            row_targets=config.row_targets,
        )
    return result.supergraph, result.logit_token_ids.to(device), result.target_position_logits.to(device)


def _pinned_membership(prompt, config: GraphAuxConfig, logit_token_ids, teacher_dla_logits) -> list:
    """The student's supernode membership for ``prompt``, chosen once on the frozen reference
    student (``config.membership_adapter``) and reused on every later visit."""
    key = prompt if isinstance(prompt, str) else tuple(torch.as_tensor(prompt).reshape(-1).tolist())
    cache = config.membership_cache
    if key not in cache:
        cache[key] = choose_membership(
            config.membership_adapter,
            prompt,
            nodes_per_label=config.nodes_per_label,
            position_bands=config.position_bands,
            output_positions=config.output_positions,
            attribution_targets=logit_token_ids,
            dla_model_logits=teacher_dla_logits,
            top_k_logits=config.top_k_logits,
            temperature=config.temperature,
            dtype=config.graph_dtype,
        )[0]
    return cache[key]


def compute_prompt_graph_loss(
    *,
    prompt: str | torch.Tensor,
    student_adapter: HFLlamaGraphAdapter,
    config: GraphAuxConfig,
    teacher_supergraph: SuperGraph,
    logit_token_ids: torch.Tensor | None,
    teacher_dla_logits: torch.Tensor | None,
    answer: Any = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The graph loss of one prompt: the student's supernode adjacency against the teacher's.

    The student's nodes are chosen against the teacher's logit targets and
    reference logits, on the pinned reference when ``config.membership_adapter`` is
    set and on the student's current weights otherwise. Supernodes are matched by
    label; both models see the same tokens, so the label sets must be equal.
    """
    start = time.perf_counter()
    pinned = None
    if config.membership_adapter is not None:
        pinned = _pinned_membership(prompt, config, logit_token_ids, teacher_dla_logits)
    shared = dict(
        membership=pinned,
        nodes_per_label=config.nodes_per_label,
        position_bands=config.position_bands,
        output_positions=config.output_positions,
        attribution_targets=logit_token_ids,
        dla_model_logits=teacher_dla_logits,
        top_k_logits=config.top_k_logits,
        temperature=config.temperature,
        dtype=config.graph_dtype,
        verbose=config.verbose,
        supergraph_aggregation=config.supergraph_aggregation,
        freeze_attention=config.freeze_attention,
        freeze_rms_norm=config.freeze_rms_norm,
        target_rows=_target_rows(config),
    )
    scored_rows: set[int] | None = None
    if config.source_rows > 0:
        if config.filler_tokens is None or config.graph_rows != "last":
            raise ValueError("source_rows needs the filler mask and graph_rows 'last'")
        last_rows = last_row_supernodes(teacher_supergraph.supernode_labels)
        extra = decision_source_rows(teacher_supergraph.supernode_labels,
                                     teacher_supergraph.supernode_adjacency_matrix, config.filler_tokens,
                                     config.source_rows)
        scored_rows = set(last_rows) | set(extra)
        shared["target_rows"] = tuple(sorted(scored_rows))
    anchor = None
    anchor_age = 0
    if config.row_sample is not None and config.row_anchor:
        if pinned is None:
            raise ValueError("row_anchor needs pinned student membership: an anchor is per member")
        key = prompt if isinstance(prompt, str) else tuple(torch.as_tensor(prompt).reshape(-1).tolist())
        entry = config.row_anchor_cache.get(key)
        if (entry is None or entry["membership"] is not pinned
                or (config.row_anchor_refresh and entry["visits"] >= config.row_anchor_refresh)):
            # every member's term of the scored rows, once, from a detached exact pass
            exact = create_graph(
                student_adapter, prompt, batch_size=config.student_graph_batch_size,
                build_create_graph=False, detach_result=True, member_terms=True,
                first_pass_batch_size=config.student_first_pass_batch_size, **shared)
            entry = {"membership": pinned, "visits": 0, "terms": exact.member_terms}
            config.row_anchor_cache[key] = entry
            del exact
        anchor, anchor_age = entry["terms"], entry["visits"]
        entry["visits"] += 1
    result = create_graph(
        student_adapter,
        prompt,
        batch_size=config.student_graph_batch_size,
        build_create_graph="replay" if config.full_graph_gradient_replay else config.full_graph_gradient,
        detach_result=False,
        row_targets=config.row_targets,
        row_sample=config.row_sample,
        row_anchor=anchor,
        replay_rows=config.replay_rows,
        first_pass_batch_size=config.student_first_pass_batch_size,
        **shared,
    )
    student_supergraph = result.supergraph
    if config.verbose:
        print(f"  [graph] student supergraph: {len(student_supergraph.supernodes)} supernodes, "
              f"{result.graph.n_neurons} neurons in {time.perf_counter() - start:.2f}s")

    student_labels = [labels[0] for labels in student_supergraph.supernode_labels]
    teacher_labels = [labels[0] for labels in (teacher_supergraph.supernode_labels or [])]
    if student_labels != teacher_labels:
        raise RuntimeError(
            f"Teacher and student supernode labels differ for prompt={prompt!r}: they are built from the "
            f"same tokens in the same order, so this is a stale teacher target or membership, or a "
            f"tokenisation mismatch.\n"
            f"  only in teacher: {sorted(set(teacher_labels) - set(student_labels))}\n"
            f"  only in student: {sorted(set(student_labels) - set(teacher_labels))}")
    # Same labels in the same order: supernode i of the teacher is supernode i of the student.
    teacher_ids = student_ids = list(range(len(teacher_labels)))
    mapping = {i: {i} for i in teacher_ids}

    W_S = student_supergraph.supernode_adjacency_matrix
    W_T = teacher_supergraph.supernode_adjacency_matrix.detach().to(device=W_S.device, dtype=W_S.dtype)
    keep_rows = last_row_supernodes(teacher_supergraph.supernode_labels) if config.graph_rows == "last" else None
    loss_kw = dict(similarity=config.graph_loss_type, keep_rows=keep_rows, edge_topk=config.graph_edge_topk)
    if scored_rows is not None:
        extra_rows = scored_rows - keep_rows
        loss_kw["keep_rows"] = scored_rows
        if extra_rows:
            loss_kw["row_weights"] = {**{r: 0.5 / len(keep_rows) for r in keep_rows},
                                      **{r: 0.5 / len(extra_rows) for r in extra_rows}}
    whole_rows_loss: torch.Tensor | None = None
    if config.filler_tokens is not None:
        # The unmasked loss (no gradient), so a masked run stays comparable with the earlier ones.
        with torch.no_grad():
            whole_rows_loss, _ = compute_graph_loss(W_T, W_S.detach(), mapping, teacher_ids, student_ids, **loss_kw)
        loss_kw["keep_cols"] = content_source_columns(teacher_supergraph.supernode_labels, config.filler_tokens)
    if config.row_power != 1.0:      # after the whole-rows reference above, which stays the plain distance
        loss_kw["row_power"] = config.row_power
    real_target_loss: torch.Tensor | None = None
    if config.scramble_teacher_graph:
        # Keep measuring the loss against the real target (no gradient) so a
        # scrambled run shows whether the student drifts from the teacher's routing.
        with torch.no_grad():
            real_target_loss, _ = compute_graph_loss(W_T, W_S.detach(), mapping, teacher_ids, student_ids, **loss_kw)
        W_T = scramble_teacher_rows(W_T, config)

    graph_loss, loss_breakdown = compute_graph_loss(W_T, W_S, mapping, teacher_ids, student_ids, **loss_kw)
    metrics = {
        "teacher_supernodes": len(teacher_ids),
        "student_supernodes": len(student_ids),
        "student_graph_neurons": int(result.graph.n_neurons),
        "aligned_teacher_supernodes": len(mapping),
        "scored_rows": len(keep_rows) if keep_rows is not None else len(teacher_ids),
        **loss_breakdown,
    }
    if anchor is not None:
        metrics["row_anchor_age"] = float(anchor_age)
    if real_target_loss is not None:
        metrics["edge_loss_real_target"] = float(real_target_loss.item())
    if whole_rows_loss is not None:
        metrics["edge_loss_whole_rows"] = float(whole_rows_loss.item())
        metrics["content_sources"] = float(len(loss_kw["keep_cols"]))
    return graph_loss, metrics


# ─────────────────────────────────────────────────────────────────────────────
# A batch of prompts
# ─────────────────────────────────────────────────────────────────────────────

def _teacher_target_or_cached(
    prompt: str,
    answer: Any,
    teacher_adapter: HFLlamaGraphAdapter,
    config: GraphAuxConfig,
    device: torch.device,
) -> tuple[tuple, int]:
    """The teacher target for one prompt, from ``config.teacher_target_cache`` when it
    holds the prompt (second value 1) or computed and stored there (0)."""
    cache = config.teacher_target_cache
    entry = cache.get(prompt) if cache is not None else None
    if entry is not None:
        return _teacher_target_from_entry(entry, device), 1
    target = _compute_teacher_target(prompt, answer, teacher_adapter, config, device)
    if cache is not None:
        cache.put(prompt, _teacher_target_entry(*target, answer=answer))
    return target, 0


def _collect(config: GraphAuxConfig, device: torch.device) -> None:
    if config.gc_every_prompt:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def compute_teacher_targets(
    *,
    prompts: list[str],
    answers: list[Any],
    teacher_adapter: HFLlamaGraphAdapter,
    config: GraphAuxConfig,
    device: torch.device,
) -> tuple[list[tuple], float, int]:
    """Teacher targets for a batch, ahead of :func:`backward_batch_graph_loss`.

    Lets a trainer finish with the teacher (and move it off the GPU) before the
    student's backward passes. Returns the targets aligned with ``prompts``, the
    wall-clock time and the cache hits.
    """
    t_start = time.perf_counter()
    targets: list[tuple] = []
    hits = 0
    for prompt, answer in zip(prompts, answers):
        target, hit = _teacher_target_or_cached(prompt, answer, teacher_adapter, config, device)
        targets.append(target)
        hits += hit
        _collect(config, device)
    return targets, time.perf_counter() - t_start, hits


def backward_batch_graph_loss(
    *,
    prompts: list[str],
    student_adapter: HFLlamaGraphAdapter,
    config: GraphAuxConfig,
    device: torch.device,
    loss_scale: float,
    teacher_adapter: HFLlamaGraphAdapter,
    answers: list[Any],
    on_prompt_done: Callable[[int, int], None] | None = None,
    teacher_targets: list[tuple] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute and backprop the graph loss one prompt at a time.

    Each prompt's graph is built and backpropagated before the next, so peak
    memory is one prompt's. ``teacher_targets`` (from
    :func:`compute_teacher_targets`, aligned with ``prompts``) supplies the teacher
    side already computed, so the teacher need not be on the GPU here. The returned
    loss is the detached mean; the gradients are already in ``.grad``, scaled by
    ``loss_scale / len(prompts)``.
    """
    if not prompts:
        return torch.tensor(0.0, device=device), {}

    metric_sums: dict[str, float] = {}
    detached_losses = []
    denom = float(len(prompts))
    graph_backward_prompts = 0
    time_teacher = 0.0
    time_student = 0.0
    cache_hits = 0

    for i, prompt in enumerate(prompts):
        t_start = time.perf_counter()
        if teacher_targets is not None:
            teacher_supergraph, logit_token_ids, teacher_dla_logits = teacher_targets[i]
        else:
            (teacher_supergraph, logit_token_ids, teacher_dla_logits), hit = _teacher_target_or_cached(
                prompt, answers[i], teacher_adapter, config, device)
            cache_hits += hit
        time_teacher += time.perf_counter() - t_start
        t_start = time.perf_counter()
        prompt_loss, prompt_metrics = compute_prompt_graph_loss(
            prompt=prompt,
            student_adapter=student_adapter,
            config=config,
            teacher_supergraph=teacher_supergraph,
            logit_token_ids=logit_token_ids,
            teacher_dla_logits=teacher_dla_logits,
            answer=answers[i],
        )
        detached_losses.append(prompt_loss.detach())
        scaled_loss = (loss_scale / denom) * prompt_loss
        if scaled_loss.requires_grad:
            scaled_loss.backward()
            graph_backward_prompts += 1
        elif config.verbose:
            print("  [graph] WARN: graph loss has no grad; skipping backward")
        del scaled_loss
        time_student += time.perf_counter() - t_start
        _collect(config, device)
        if on_prompt_done is not None:
            on_prompt_done(i + 1, len(prompts))
        for key, value in prompt_metrics.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)

    if not config.gc_every_prompt:
        gc.collect()  # once per batch instead of once per prompt
    loss = torch.stack(detached_losses).mean()
    metrics = {key: value / denom for key, value in metric_sums.items()}
    metrics["graph_prompts"] = float(len(prompts))
    metrics["graph_backward_prompts"] = float(graph_backward_prompts)
    # Wall-clock totals (not per-prompt means) and cache hits for this batch.
    metrics["graph_time_teacher"] = time_teacher
    metrics["graph_time_student"] = time_student
    metrics["teacher_cache_hits"] = float(cache_hits)
    return loss, metrics

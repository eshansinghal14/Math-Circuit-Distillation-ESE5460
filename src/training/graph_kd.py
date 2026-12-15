"""KD + graph distillation: KL to the teacher plus a loss on the student's attribution graph."""

from __future__ import annotations

import argparse
import contextlib
import gc
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional

import torch

from utils import (
    DataLoader,
    DIR_ROOT,
    PromptAnswerDataset,
    collate_fn,
    eval_model,
    load_data,
    load_model,
    seed_all,
    bos_in_eval,
    bos_in_training,
    bos_mode,
    set_bos_mode,
    tokenize_prompt_answer,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_loss.hf_adapter import HFLlamaGraphAdapter
from graph_loss.freeze import without_gradient_checkpointing
from training.mcd import MCDConfig, MCDTerm, cycle_batches
from graph_loss.attribution.attribute import set_shared_replay
from graph_loss.graph import filler_tokens_by_frequency, set_share_floor
from training.token_rules import (
    score_answer_tokens, scored_token_cuts, select_scored_tokens, token_kl_stats, variable_share_filler,
)
from graph_loss.training import (
    GraphAuxConfig,
    MembershipCache,
    TeacherTargetCache,
    _compute_teacher_target,
    _teacher_target_entry,
    backward_batch_graph_loss,
    compute_teacher_targets,
    membership_cache_key,
    teacher_target_cache_key,
)
from training.utils import (
    subset_train_data,
    cycle_loader,
    eval_batch_size_for,
    DEFAULT_SEED,
    ParamChangeCanary,
    ParamStepTracker,
    add_kd_args,
    add_standard_args,
    describe_run_setup,
    kl_position_mask,
    first_answer_token_accuracy,
    kl_loss,
    argmax_kd_loss,
    divergence_loss,
    student_rollout_batch,
    KD_TARGETS,
    KD_LOSSES,
    load_student,
    log_first_step_canary,
    make_optimizer,
    maybe_save_periodic_checkpoint,
    record_resumed_config,
    apply_lr_schedule,
    resume_checkpoint_dir,
    run_baselines,
    shared_teacher,
    run_seeds,
    sweep_apply,
    resume_training_state,
    run_config_record,
    save_checkpoint,
    refresh_curves,
    save_curves,
    save_history,
    step_flop_counter,
    student_autocast,
)

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_GRAD_CLIP = 1.0
_SEED = DEFAULT_SEED


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────


def answer_token_cuts(tok, prompts: List[str], responses: List[Any]) -> tuple[List[str], List[str]]:
    """One (prompt + answer[:k], answer[k:]) pair per answer token k (--graph-position answer-tokens).

    A cut is kept only if its prefix text re-tokenises to exactly the gold tokens
    before it; otherwise the graph would be built on a sequence the KD row never
    contains.
    """
    bos = tok.bos_token or ""
    out_p, out_a = [], []
    for p, r in zip(prompts, responses):
        add = not (bos and p.startswith(bos))
        p_ids = tok(p, add_special_tokens=add)["input_ids"]
        a_ids = tok(str(r), add_special_tokens=False)["input_ids"]
        for k in range(len(a_ids)):
            prefix = tok.decode(a_ids[:k]) if k else ""
            if k and tok(p + prefix, add_special_tokens=add)["input_ids"] != p_ids + a_ids[:k]:
                continue
            out_p.append(p + prefix)
            out_a.append(tok.decode(a_ids[k:]))
    return out_p, out_a


DECISION_NAME_TOKENS = ("choice", "all")
_TOOLS_LINE = re.compile(r"Tools: (.*)\n")


def listed_tools(prompt: str) -> List[str]:
    """Names of the tools a tool-call prompt lists ("Tools: a(x); b(y, z)"); [] when it has no such line."""
    m = _TOOLS_LINE.search(prompt)
    return [part.split("(")[0].strip() for part in m.group(1).split("; ")] if m else []


def parse_row_sample(spec: Any) -> Optional[tuple]:
    """--graph-row-sample: 'P,O' or 'M' -> (position-node members, output-node members); '0' -> None."""
    try:
        parts = [int(x) for x in str(spec).split(",")]
    except ValueError:
        raise ValueError(f"--graph-row-sample takes 'P,O' or one number, got {spec!r}") from None
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or min(parts) < 0:
        raise ValueError(f"--graph-row-sample takes 'P,O' or one number, each >= 0, got {spec!r}")
    return None if parts == [0, 0] else (parts[0], parts[1])


def decision_token_cuts(tok, prompts: List[str], responses: List[Any],
                        name_tokens: str = "choice") -> tuple[List[str], List[str], List[int]]:
    """Tool calls (answer_type "call"): answer_token_cuts restricted to the tokens that carry a choice.

    Those are the first non-space token after each ":" (an argument value) and the
    tool-name tokens chosen by ``name_tokens``:
      "choice"  the first token of the name, and a later one only while another
                listed tool still matches the name so far and continues differently
                (book_flight next to book_hotel: " book" does not decide the tool,
                "_flight" does). On toolcall_ctx2 that is 13% of calls.
      "all"     every token of the name (before the token holding "("), the rule of
                every run before 2026-12-05. Most of those tokens are fixed once the
                first is chosen.
    The parameter names and punctuation are copied from the listed signature. Returns
    (prompts, answers, ks), ks the answer-token index of each cut. A cut whose
    prefix does not re-tokenise to the gold tokens before it is dropped, as in
    answer_token_cuts.
    """
    if name_tokens not in DECISION_NAME_TOKENS:
        raise ValueError(f"name_tokens must be one of {DECISION_NAME_TOKENS}, got {name_tokens!r}")
    bos = tok.bos_token or ""
    out_p, out_a, out_k = [], [], []
    for p, r in zip(prompts, responses):
        add = not (bos and p.startswith(bos))
        p_ids = tok(p, add_special_tokens=add)["input_ids"]
        a_ids = tok(str(r), add_special_tokens=False)["input_ids"]
        pieces = [tok.decode([t]) for t in a_ids]
        n_name = next((k for k, piece in enumerate(pieces) if "(" in piece), len(pieces))
        gold = "".join(pieces[:n_name]).strip()
        others = [t for t in listed_tools(p) if t != gold] if name_tokens == "choice" else []
        ks, after_colon = [], False
        for k in range(n_name):
            said = "".join(pieces[:k]).strip()
            if name_tokens == "all" or k == 0 or any(
                    t.startswith(said) and not t[len(said):].startswith(pieces[k]) for t in others):
                ks.append(k)
        for k in range(n_name, len(pieces)):
            if after_colon and pieces[k].strip():
                ks.append(k)
                after_colon = False
            if pieces[k].rstrip().endswith(":"):
                after_colon = True
        for k in ks:
            prefix = tok.decode(a_ids[:k]) if k else ""
            if k and tok(p + prefix, add_special_tokens=add)["input_ids"] != p_ids + a_ids[:k]:
                continue
            out_p.append(p + prefix)
            out_a.append(tok.decode(a_ids[k:]))
            out_k.append(k)
    return out_p, out_a, out_k


@dataclass
class GraphKDConfig:
    model: str
    teacher: str
    dataset: str
    steps: int = 15
    batch_size: int = 32
    learning_rate: float = 5e-7
    warmup_steps: int = 10
    lr_floor: float = 0.3  # see training.utils.scheduled_lr
    temperature: float = 1.0
    kl_token_chunk_size: int = 64
    kl_tokens: str = "resp"
    max_eval_tokens: Optional[int] = None  # None -> utils.default_eval_tokens(dataset)
    eval_batch_size: Any = 256
    save_dir: str = "results/graph_kd"
    eval_every_n_steps: int = 1
    save_every_n_steps: int = 0
    grad_accum_steps: int = 1
    eval_datasets: List[str] = field(default_factory=list)
    test_limit: Optional[int] = None
    dtype: Optional[str] = None
    bos_mode: str = "on"
    resume: bool = False
    seed: int = _SEED
    # graph loss
    lambda_graph: float = 1.0
    lambda_kl: float = 1.0
    # Neurons per supernode (each position node and the output node), teacher and student alike.
    nodes_per_label: int = 100
    graph_loss_type: str = "jsd"
    freeze_attention: bool = False
    freeze_rms_norm: bool = False
    supergraph_aggregation: str = "normalised"
    top_k_logits: float = 0.95
    teacher_graph_batch_size: int = 512
    student_graph_batch_size: int = 1
    n_graph_prompts: Optional[int] = None
    # Teacher in host RAM except while it runs (its graphs and KD logits come first
    # in each step); same numbers, ~17 GiB less peak for a 9B bf16 teacher.
    offload_teacher: bool = False
    # 'prompt': gc.collect + empty_cache after every graph prompt (bounded peak memory);
    # 'step': once per batch (~3.5 s a step faster; same numbers). See GraphAuxConfig.gc_every_prompt.
    graph_gc: str = "prompt"
    # --train-limit: size and seed of the training subset (None: the full set).
    train_limit: Optional[int] = None
    train_subset_seed: Optional[int] = None
    # Pinned membership re-anchored every N optimizer steps: the frozen reference takes the
    # current student's weights and every prompt's supernodes are re-selected on it as the
    # prompt next comes up (0, the default: chosen once, on the untrained student).
    membership_refresh_every: int = 0
    # Keep a full copy of every periodic checkpoint whose step is a multiple of this
    # (checkpoint-step<N>), for branching variants off it later (0: rolling pair only).
    keep_checkpoint_every: int = 0
    # Linear ramp of the graph weight from lambda_graph (step 0) to this value (last step);
    # None, the default: constant lambda_graph.
    lambda_graph_final: Optional[float] = None
    graph_verbose: bool = False
    track_grad_metrics: bool = False
    # Where --track-grad-metrics keeps its copy of the KD gradient; see --grad-metrics-device.
    grad_metrics_device: str = "cpu"
    track_flops: bool = False
    scramble_teacher_graph: bool = False
    # Fix each prompt's student supernode membership on a frozen copy of the untrained
    # student and reuse it at every later visit.
    pin_student_membership: bool = False
    # Differentiate through the edge attribution (create_graph=True); see GraphAuxConfig.
    full_graph_gradient: bool = False
    full_graph_gradient_replay: bool = False
    teacher_target_cache_dir: str | None = "cache/teacher_targets"
    # Cap |g_graph| at this multiple of |g_KD| each step (0: off); see --graph-grad-cap.
    graph_grad_cap: float = 0.0
    # Floor on the normalised aggregation's per-neuron share denominators; see --graph-share-floor.
    graph_share_floor: float = 0.0
    # 'soft': KL to the teacher's distribution. 'argmax': cross-entropy on the
    # teacher's top-1 token at the same positions (hard teacher labels, no gold),
    # the standard_kd --kd-target option; step_kl_loss then holds that loss.
    kd_target: str = "soft"
    # The graph term is computed for optimizer steps 1..N only and skipped after
    # (0: every step); the skipped steps cost what a plain KD step costs.
    graph_stop_step: int = 0
    # Where the graph term attributes from; see --graph-position.
    graph_position: str = "prompt-end"
    # Rows the graph loss scores and teacher edges kept per row; see --graph-rows.
    graph_rows: str = "all"
    graph_edge_topk: int = 0
    # Filler mask on the scored rows' sources; see --graph-filler-frequency (0 = off).
    graph_filler_frequency: float = 0.0
    # Filler mask from the teacher's graphs instead of token frequency; see --graph-filler-variability (0 = off).
    graph_filler_variability: float = 0.0
    # --graph-position scored-tokens: min(prompt swap, untrained-student KL) above this picks a token.
    decision_score_threshold: float = 1.0
    # Power on the scored rows' shares before the distance; see --graph-row-power (1 = off).
    graph_row_power: float = 1.0
    # Problems of the KD batch the graph term covers, every decision token of each; see --n-graph-problems.
    n_graph_problems: Optional[int] = None
    # Log the student's per-token KL on the KD batch, decision tokens against the rest; see --track-token-kl.
    track_token_kl: bool = False
    # Rows of the decision row's K heaviest content sources, scored too; see --graph-source-rows.
    graph_source_rows: int = 0
    # Attribute only the neurons whose rows graph_rows scores. Same loss, a
    # fraction of the backward passes; what makes ~100 neurons per node affordable.
    graph_restrict_rows: bool = False
    # Target neurons per scored supernode (0 = every member); see --graph-row-targets.
    graph_row_targets: int = 0
    # Members attributed per scored node on each visit, "position,output" ("0" = all); see --graph-row-sample.
    graph_row_sample: str = "0"
    # Visits of a prompt between exact re-anchors of its sampled rows (0 = no anchor); see --graph-row-anchor.
    graph_row_anchor: int = 0
    # Rows the graph gradient is replayed on (0 = all); see --graph-replay-rows.
    graph_replay_rows: int = 0
    # Replay each chunk from one forward of the sequence; see --graph-replay-shared.
    graph_replay_shared: bool = False
    # Row chunk of the student's first pass; see --student-first-pass-batch-size.
    student_first_pass_batch_size: Optional[int] = None
    # Which tool-name tokens --graph-position decision-tokens graphs; see --decision-name-tokens.
    decision_name_tokens: str = "choice"
    # Depth bands each position node is split into; see --graph-position-bands.
    graph_position_bands: int = 1
    # Positions the output node's neurons are taken from; see --output-node-positions.
    output_node_positions: str = "all"
    # Meta Circuit Distillation term beside KD (0 = off); see --mcd-weight and training/mcd.py.
    mcd_weight: float = 0.0
    mcd_transcoder_steps: int = 1000
    mcd_top_k: int = 64
    # Base distillation objective (see training.utils.KD_LOSSES): the divergence of the soft KD term, GKD's
    # beta and DistiLLM's skew, and the share of steps whose KD sequences are the student's own samples
    # (GKD's lambda; 1 = on-policy distillation). The graph term is unchanged by all four.
    kd_loss: str = "fkl"
    kd_beta: float = 0.5
    kd_skew: float = 0.1
    on_policy_frac: float = 0.0
    on_policy_max_tokens: int = 8
    # Temperature of the graph term's logit target (0: --temperature), so a base loss run at another
    # temperature can keep the graph target of the recipe.
    graph_temperature: float = 0.0


GRAPH_POSITIONS = ("prompt-end", "answer-tokens", "decision-tokens", "scored-tokens")


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────


class GraphKDTrainer:
    def __init__(
        self,
        config: GraphKDConfig,
        train_data: Dict[str, Any],
        test_data: Dict[str, Any],
        shared: Dict[str, Any] | None = None,
    ) -> None:
        """``shared`` is run_seeds' cross-seed dict (teacher, baselines); None loads everything."""
        self.config = config
        self.shared = shared
        seed_all(config.seed)

        # fp32 master weights with a bf16 autocast forward, shared with SFT and
        # standard KD so the three are comparable. The graph term is the reason this
        # matters most here: backward_batch_graph_loss backprops one prompt at a
        # time, and in bf16 those ~32 small adds into a .grad already holding the
        # KD gradient were mostly rounded away. See training/utils.py. The teacher
        # is inference-only and stays bf16.
        # --resume loads the weights the periodic checkpoint saved instead.
        student_src = resume_checkpoint_dir(config.save_dir) if config.resume else config.model
        self.model, self.tokenizer = load_student(student_src, getattr(config, "dtype", None))

        self.teacher = shared_teacher(shared, config.teacher, load_model)

        dataset = PromptAnswerDataset(config.dataset, train_data, self.tokenizer)
        self.test_dataset = PromptAnswerDataset(config.dataset, test_data, self.tokenizer)
        self.loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=partial(collate_fn, pad_id=self.tokenizer.eos_token_id),
        )

        self.extra_test_datasets: Dict[str, PromptAnswerDataset] = {}
        for ds in config.eval_datasets:
            _, ds_test_data = load_data(ds, test_limit=config.test_limit)
            self.extra_test_datasets[ds] = PromptAnswerDataset(ds, ds_test_data, self.tokenizer)

        self.optimizer = make_optimizer(self.model, config.learning_rate)

        self.student_adapter = HFLlamaGraphAdapter(self.model, self.tokenizer, _DEVICE)
        self.teacher_adapter = HFLlamaGraphAdapter(self.teacher, self.tokenizer, _DEVICE)

        membership_adapter = None
        membership_cache: dict | None = None
        if config.pin_student_membership:
            refresh = getattr(config, "membership_refresh_every", 0) > 0
            if shared is not None and "membership" in shared and not refresh:
                membership_adapter, membership_cache = shared["membership"]
            else:
                import copy
                # The reference is the untrained student. A resumed run's self.model holds the
                # checkpoint's trained weights, so it loads the base model again instead.
                if config.resume:
                    reference, _ = load_student(config.model, getattr(config, "dtype", None))
                    reference = reference.eval().requires_grad_(False)
                else:
                    reference = copy.deepcopy(self.model).eval().requires_grad_(False)
                if config.resume and refresh:
                    # A resumed refresh run re-anchors at once on the checkpoint's weights (the
                    # snapshot of the last refresh is not saved), so its current window starts here.
                    reference.load_state_dict(self.model.state_dict())
                membership_adapter = HFLlamaGraphAdapter(reference, self.tokenizer, _DEVICE)
                # A dict until the teacher-target cache key is known (below), then on disk.
                membership_cache = MembershipCache()
                if shared is not None and not refresh:
                    # The reference is the untrained student: the same for every seed. With
                    # refresh it is overwritten mid-run, so each seed keeps its own.
                    shared["membership"] = (membership_adapter, membership_cache)

        # --graph-share-floor is module state (graph.set_share_floor): set before the
        # teacher-target cache key is taken, and never changed under a shared cache.
        if shared is not None and shared.setdefault("share_floor", config.graph_share_floor) \
                != config.graph_share_floor:
            raise ValueError("--graph-share-floor cannot vary across runs that share a teacher cache")
        set_share_floor(config.graph_share_floor)
        set_shared_replay(config.graph_replay_shared)     # module state too: how a replay chunk is computed
        # --graph-filler-frequency: the tokens most training examples share (prompt + answer, the
        # sequences the decision-token graphs are cut from), found once from this run's training set.
        self.graph_filler: Dict[str, float] | None = None
        self._train_data = train_data
        self.scored_tokens: Dict[str, List[int]] | None = None
        self._decision_ks: Dict[str, List[int]] = {}
        if config.graph_filler_frequency > 0 and config.graph_filler_variability > 0:
            raise ValueError("--graph-filler-frequency and --graph-filler-variability are two rules for one mask")
        if config.graph_filler_variability > 0 and config.graph_rows != "last":
            raise ValueError("--graph-filler-variability masks the sources of the last-token rows; "
                             "it needs --graph-rows last")
        if config.graph_filler_frequency > 0:
            if config.graph_rows != "last":
                raise ValueError("--graph-filler-frequency masks the sources of the last-token rows; "
                                 "it needs --graph-rows last")
            self.graph_filler = filler_tokens_by_frequency(
                self.tokenizer, (sample["input_ids"].tolist() for sample in dataset.samples),
                config.graph_filler_frequency)
            shown = sorted(self.graph_filler, key=lambda t: -self.graph_filler[t])
            print(f"[graph] filler mask: {len(shown)} token strings occur in at least "
                  f"{config.graph_filler_frequency:.0%} of the {len(dataset.samples)} training examples: "
                  + " ".join(repr(t) for t in shown))
        self.graph_config = GraphAuxConfig(
            graph_dtype=torch.bfloat16,
            nodes_per_label=config.nodes_per_label,
            position_bands=config.graph_position_bands,
            output_positions=config.output_node_positions,
            top_k_logits=config.top_k_logits,
            temperature=config.graph_temperature if config.graph_temperature > 0 else config.temperature,
            teacher_graph_batch_size=config.teacher_graph_batch_size,
            student_graph_batch_size=config.student_graph_batch_size,
            graph_loss_type=config.graph_loss_type,
            supergraph_aggregation=config.supergraph_aggregation,
            freeze_attention=config.freeze_attention,
            freeze_rms_norm=config.freeze_rms_norm,
            verbose=config.graph_verbose,
            dataset_name=config.dataset,
            scramble_teacher_graph=config.scramble_teacher_graph,
            scramble_seed=config.seed,
            graph_rows=config.graph_rows,
            graph_edge_topk=config.graph_edge_topk,
            filler_tokens=frozenset(self.graph_filler) if self.graph_filler is not None else None,
            row_power=config.graph_row_power,
            source_rows=config.graph_source_rows,
            restrict_target_rows=config.graph_restrict_rows,
            row_targets=config.graph_row_targets,
            row_sample=parse_row_sample(config.graph_row_sample),
            row_anchor=config.graph_row_anchor > 0,
            row_anchor_refresh=max(0, config.graph_row_anchor),
            replay_rows=config.graph_replay_rows,
            student_first_pass_batch_size=config.student_first_pass_batch_size,
            membership_adapter=membership_adapter,
            membership_cache=membership_cache,
            full_graph_gradient=config.full_graph_gradient or config.full_graph_gradient_replay,
            full_graph_gradient_replay=config.full_graph_gradient_replay,
            gc_every_prompt=getattr(config, "graph_gc", "prompt") == "prompt",
        )

        # The teacher's per-prompt target is a pure function of the teacher-side
        # configuration, so it is built once per prompt and shared by every run
        # with that configuration (all seeds, every lambda, every control).
        self._step_tracker = ParamStepTracker(self.model)
        self.teacher_target_cache: TeacherTargetCache | None = None
        cache_dir = config.teacher_target_cache_dir
        if cache_dir and cache_dir.lower() != "none":
            if shared is not None and "teacher_target_cache" in shared:
                self.teacher_target_cache = shared["teacher_target_cache"]
            else:
                if not os.path.isabs(cache_dir):
                    cache_dir = os.path.join(DIR_ROOT, cache_dir)
                key = teacher_target_cache_key(self.graph_config, config.teacher)
                self.teacher_target_cache = TeacherTargetCache(os.path.join(cache_dir, f"{key}.pt"))
                self.teacher_target_cache.validate(self._rebuild_teacher_target)
                mc = self.graph_config.membership_cache
                if isinstance(mc, MembershipCache) and mc.path is None \
                        and not (config.resume and getattr(config, "membership_refresh_every", 0) > 0):
                    # The disk cache holds untrained-student memberships only; a resumed refresh
                    # run's reference is the checkpoint, so its memberships stay in memory.
                    mkey = membership_cache_key(self.graph_config, key, config.model)
                    mc.attach(os.path.join(os.path.dirname(cache_dir), "memberships", f"{mkey}.pt"))
                if shared is not None:
                    shared["teacher_target_cache"] = self.teacher_target_cache
            self.graph_config.teacher_target_cache = self.teacher_target_cache
            print(
                f"Teacher target cache: {self.teacher_target_cache.path} "
                f"({len(self.teacher_target_cache)} prompts cached)"
            )

        if config.graph_position == "scored-tokens":
            self._select_scored_tokens(dataset)
        if config.graph_filler_variability > 0:
            self._variability_filler()

        if config.graph_grad_cap < 0:
            raise ValueError(f"graph_grad_cap must be >= 0, got {config.graph_grad_cap}")
        if config.graph_grad_cap > 0 and config.grad_accum_steps != 1:
            # The snapshot taken before the graph backward must be this step's KD gradient
            # alone; with accumulation it would also hold earlier micro-steps' graph gradients.
            raise ValueError("--graph-grad-cap needs --grad-accum-steps 1")
        if config.graph_position not in GRAPH_POSITIONS:
            raise ValueError(f"graph_position must be one of {GRAPH_POSITIONS}, got {config.graph_position!r}")
        if config.graph_stop_step < 0:
            raise ValueError(f"graph_stop_step must be >= 0, got {config.graph_stop_step}")
        if config.kd_target not in KD_TARGETS:
            raise ValueError(f"kd_target must be one of {KD_TARGETS}, got {config.kd_target!r}")
        if config.kd_loss not in KD_LOSSES:
            raise ValueError(f"kd_loss must be one of {KD_LOSSES}, got {config.kd_loss!r}")
        if not 0.0 <= config.on_policy_frac <= 1.0:
            raise ValueError(f"on_policy_frac must be in [0, 1], got {config.on_policy_frac}")
        # On-policy draws come from their own generator, so the batch order and the graph term's draws are
        # those of the off-policy run of the same seed.
        self._on_policy_rng = random.Random(config.seed + 104729)

        # --mcd-weight: the Meta Circuit Distillation baseline, in place of the graph term.
        self.mcd: MCDTerm | None = None
        if config.mcd_weight > 0:
            if config.lambda_graph != 0 or config.n_graph_prompts:
                raise ValueError("--mcd-weight replaces the graph term: pass --lambda-graph 0 --n-graph-prompts 0")
            if config.resume:
                raise ValueError("--mcd-weight runs cannot --resume (the transcoders are not checkpointed)")
            if config.grad_accum_steps != 1:
                raise ValueError("--mcd-weight needs --grad-accum-steps 1")
            gen = torch.Generator().manual_seed(config.seed + 7919)
            mcd_loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=gen,
                                    collate_fn=partial(collate_fn, pad_id=self.tokenizer.eos_token_id))
            self.mcd = MCDTerm(self.model, self.teacher, cycle_batches(mcd_loader),
                               MCDConfig(weight=config.mcd_weight, top_k=config.mcd_top_k,
                                         transcoder_steps=config.mcd_transcoder_steps),
                               _DEVICE, autocast=self._autocast, seed=config.seed)
            # --track-flops also counts the transcoder training (setup here, retraining in the loop),
            # which runs outside the step's counter.
            setup_counter = step_flop_counter(config.track_flops)
            with setup_counter:
                self.mcd.setup()
            self._mcd_setup_flops = setup_counter.flops

        self.history: Dict[str, List] = defaultdict(list)
        if self.mcd is not None and config.track_flops:
            self.history["mcd_setup_flops"] = self._mcd_setup_flops
        self._cap_scale = 1.0
        self._train_step = 0
        self._last_save_step = 0
        if config.resume:
            step, history, _ = resume_training_state(self.model, self.optimizer, config.save_dir)
            self.history = defaultdict(list, history)
            self._train_step = step
            self._last_save_step = step

    def _select_scored_tokens(self, dataset) -> None:
        """--graph-position scored-tokens: pick each training problem's decision tokens once.

        The scores need the student before training, so they are taken here (a resumed run reads the
        selection its first launch stored in the history) and shared by every seed.
        """
        cfg = self.config
        shared = self.shared
        key = ("scored_tokens", cfg.decision_score_threshold)
        if shared is not None and key in shared:
            self.scored_tokens = shared[key]
        elif cfg.resume:
            _, history, _ = resume_training_state(self.model, self.optimizer, cfg.save_dir)
            stored = history.get("graph_decision_tokens")
            if not stored:
                raise ValueError("resumed scored-tokens run has no stored decision-token selection")
            self.scored_tokens = {p: list(ks) for p, ks in stored.items()}
        else:
            self._teacher_to(_DEVICE)
            was_training = self.model.training
            self.model.eval()
            scores = score_answer_tokens(self.teacher, self.model, self.tokenizer, cfg.dataset,
                                         self._train_data, _DEVICE, self._autocast)
            self.model.train(was_training)
            self.scored_tokens = select_scored_tokens(scores, cfg.decision_score_threshold)
            self._token_scores = scores
        if shared is not None:
            shared[key] = self.scored_tokens
        n_tok = sum(len(ks) for ks in self.scored_tokens.values())
        hand = decision_token_cuts(self.tokenizer, list(self._train_data), list(self._train_data.values()),
                                   cfg.decision_name_tokens)
        hand_set = set(zip(hand[0], hand[2]))
        mine = scored_token_cuts(self.tokenizer, list(self._train_data), list(self._train_data.values()),
                                 self.scored_tokens)
        mine_set = set(zip(mine[0], mine[2]))
        print(f"[graph] scored decision tokens: {n_tok} of {len(self.scored_tokens)} training problems "
              f"({n_tok / max(len(self.scored_tokens), 1):.2f} a problem) with min(prompt swap, untrained-student KL) > "
              f"{cfg.decision_score_threshold:g}; the format rule picks {len(hand_set)}, {len(hand_set & mine_set)} in common")

    def _training_cuts(self) -> tuple[List[str], List[str]]:
        """Every (prompt, answer) the graph term can draw from the training set under --graph-position."""
        cfg = self.config
        prompts, answers = list(self._train_data), list(self._train_data.values())
        if cfg.graph_position == "answer-tokens":
            return answer_token_cuts(self.tokenizer, prompts, answers)
        if cfg.graph_position == "decision-tokens":
            return decision_token_cuts(self.tokenizer, prompts, answers, cfg.decision_name_tokens)[:2]
        if cfg.graph_position == "scored-tokens":
            return scored_token_cuts(self.tokenizer, prompts, answers, self.scored_tokens)[:2]
        return prompts, answers

    def _variability_filler(self) -> None:
        """--graph-filler-variability: the mask from the teacher's graphs of every training cut.

        Builds (and caches) every teacher target up front; the runs draw them all within a few hundred
        steps anyway. The mask is no part of the teacher-target cache key, so the cache is shared with
        the frequency-mask runs.
        """
        cfg = self.config
        shared = self.shared
        key = ("variability_filler", cfg.graph_filler_variability, cfg.graph_position, cfg.decision_score_threshold)
        if shared is not None and key in shared:
            self.graph_filler = shared[key]
        else:
            prompts, answers = self._training_cuts()
            self._teacher_to(_DEVICE)
            targets, seconds, hits = compute_teacher_targets(
                prompts=prompts, answers=answers, teacher_adapter=self.teacher_adapter,
                config=self.graph_config, device=_DEVICE,
            )
            if self.teacher_target_cache is not None:
                self.teacher_target_cache.flush()
            self.graph_filler = variable_share_filler(
                ((t[0].supernode_labels, t[0].supernode_adjacency_matrix) for t in targets),
                cfg.graph_filler_variability)
            print(f"[graph] teacher targets of {len(prompts)} training cuts in {seconds:.0f}s ({hits} cached)")
            if shared is not None:
                shared[key] = self.graph_filler
        self.graph_config.filler_tokens = frozenset(self.graph_filler)
        shown = sorted(self.graph_filler, key=self.graph_filler.get)
        print(f"[graph] filler mask: {len(shown)} token strings whose share of the teacher's decision row has a "
              f"coefficient of variation <= {cfg.graph_filler_variability:g}: " + " ".join(repr(t) for t in shown))

    def _batch_decision_ks(self, prompts: List[str], answers: List[Any]) -> List[List[int]]:
        """Answer-token indices of each batch row's decision tokens (for --track-token-kl)."""
        cfg = self.config
        out = []
        for p, a in zip(prompts, answers):
            if p not in self._decision_ks:
                if self.scored_tokens is not None:
                    self._decision_ks[p] = list(self.scored_tokens.get(p, []))
                else:
                    self._decision_ks[p] = decision_token_cuts(self.tokenizer, [p], [a], cfg.decision_name_tokens)[2]
            out.append(self._decision_ks[p])
        return out

    def _autocast(self):
        """bf16 autocast for the student forward; it holds fp32 master weights."""
        return student_autocast()

    def _cap_graph_grad(self, kd_grads: Dict[str, Optional[torch.Tensor]], cap: float) -> float:
        """--graph-grad-cap c: g <- g_KD + s * g_graph with s = min(1, c |g_KD| / |g_graph|).

        ``kd_grads`` is .grad before the graph backward (host copies), so the graph
        gradient is the delta; norms over the whole model in fp32. Returns s (1.0 when
        the cap does not bind). The global clip that follows still sets the update's
        size; the cap only keeps the graph term from owning its direction.
        """
        params = [(n, p) for n, p in self.model.named_parameters() if p.grad is not None]
        kd_sq = gr_sq = 0.0
        for n, p in params:
            kd = kd_grads.get(n)
            kd = torch.zeros_like(p.grad, dtype=torch.float32) if kd is None else kd.to(p.grad.device).float()
            g = p.grad.float() - kd
            kd_sq += float((kd * kd).sum())
            gr_sq += float((g * g).sum())
        if gr_sq == 0.0 or gr_sq ** 0.5 <= cap * kd_sq ** 0.5:
            return 1.0
        s = cap * kd_sq ** 0.5 / gr_sq ** 0.5
        with torch.no_grad():
            for n, p in params:
                kd = kd_grads.get(n)
                kd = torch.zeros_like(p.grad, dtype=torch.float32) if kd is None else kd.to(p.grad.device).float()
                # g_KD + s * (g - g_KD), written back once (one rounding).
                p.grad.copy_(kd + s * (p.grad.float() - kd))
        return s

    def _rebuild_teacher_target(self, prompt: str, answer: Any) -> dict:
        """One prompt's teacher target with the current code (TeacherTargetCache.validate)."""
        supergraph, logit_ids, dla_logits = _compute_teacher_target(
            prompt, answer, self.teacher_adapter, self.graph_config, _DEVICE,
        )
        return _teacher_target_entry(supergraph, logit_ids, dla_logits, answer=answer)

    def _graph_inputs(self, batch, seq_ids, seq_mask, micro_step: int) -> tuple[List[str], List[Any]]:
        """The (prompt, answer) pairs the graph term attributes this micro-step:
        rewritten for --graph-position, then subsampled to --n-graph-prompts."""
        cfg = self.config
        prompts: List[str] = batch["prompts"]
        answers = batch["answers"]
        if self._train_step == 0 and micro_step == 0:
            self._check_sequence_consistency(batch, seq_ids, seq_mask)
        if cfg.n_graph_problems is not None and cfg.n_graph_problems < len(prompts):
            # A minibatch of problems for the graph term; each keeps every one of its decision tokens.
            sel = sorted(random.sample(range(len(prompts)), cfg.n_graph_problems))
            prompts = [prompts[i] for i in sel]
            answers = [answers[i] for i in sel]
        if cfg.graph_position == "answer-tokens":
            # One graph per token of the answer, each built on the prompt plus the
            # gold answer tokens before it; the graph losses are averaged.
            prompts, answers = answer_token_cuts(self.tokenizer, prompts, answers)
        elif cfg.graph_position == "decision-tokens":
            # Tool calls: one graph per tool-name token and per argument value's
            # first token (decision_token_cuts); --n-graph-prompts subsamples the cuts.
            prompts, answers, _ = decision_token_cuts(self.tokenizer, prompts, answers,
                                                      cfg.decision_name_tokens)
        elif cfg.graph_position == "scored-tokens":
            prompts, answers, _ = scored_token_cuts(self.tokenizer, prompts, answers, self.scored_tokens)
        if cfg.n_graph_prompts is not None and cfg.n_graph_prompts < len(prompts):
            sel = random.sample(range(len(prompts)), cfg.n_graph_prompts)
            prompts = [prompts[i] for i in sel]
            answers = [answers[i] for i in sel]
        return prompts, answers

    def _check_sequence_consistency(self, batch, input_ids, attention_mask) -> None:
        """Once per run: the ids the graph term will build on must equal the KD batch row.

        The KD term sees ``batch["input_ids"]``; the graph term re-tokenises
        ``batch["prompts"]`` / ``batch["answers"]`` through tokenize_prompt_answer and
        the attribution adapter prepends BOS when missing; eval_model tokenises with
        add_special_tokens=True. All three must agree token for token, and the
        sequence must start with BOS. A mismatch here once let the KD loss train a
        distribution the student was never evaluated on.
        """
        p_ids, a_ids = tokenize_prompt_answer(self.tokenizer, batch["prompts"][0], str(batch["answers"][0]))
        seq = torch.cat([p_ids, a_ids]).to(input_ids.device)
        n = int(attention_mask[0].sum())
        row = input_ids[0][:n]
        if n != seq.numel() or not torch.equal(row, seq):
            raise RuntimeError(
                "KD batch row and graph-term tokenisation disagree for the first prompt: "
                f"batch {row.tolist()} vs graph {seq.tolist()}"
            )
        # Under --bos-mode legacy the training sequence deliberately carries no BOS
        # while eval and the adapter do, so the comparison is against p_ids with the
        # BOS they add stripped. That is the whole point of the mode, and checking
        # the remainder still catches any *other* drift between the four paths.
        bos_id = self.tokenizer.bos_token_id
        lead = bos_in_eval() and not bos_in_training()
        def _strip(ids: list) -> list:
            if lead and ids and bos_id is not None and int(ids[0]) == int(bos_id):
                return list(ids[1:])
            return list(ids)

        adapter_ids = self.student_adapter.ensure_tokenized(batch["prompts"][0])
        if _strip(adapter_ids.tolist()) != p_ids.tolist():
            raise RuntimeError(
                "attribution adapter tokenises the prompt differently from the KD batch: "
                f"adapter {adapter_ids.tolist()} vs batch {p_ids.tolist()}"
            )
        bos_text = self.tokenizer.bos_token or ""
        eval_ids = self.tokenizer(
            [batch["prompts"][0]],
            add_special_tokens=bos_in_eval() and not (bos_text and batch["prompts"][0].startswith(bos_text)),
        )["input_ids"][0]
        if _strip(eval_ids) != p_ids.tolist():
            raise RuntimeError(
                f"eval_model tokenisation differs from the KD batch prompt: eval {eval_ids} vs batch {p_ids.tolist()}"
            )
        if lead:
            for name, ids in (("adapter", adapter_ids.tolist()), ("eval", list(eval_ids))):
                if bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
                    raise RuntimeError(
                        f"--bos-mode legacy expects {name} to lead with BOS (id {bos_id}), got {ids[:4]}"
                    )
        where = {"on": "everywhere", "legacy": "at eval and in the adapter only",
                 "off": "nowhere"}[bos_mode()]
        print(f"  sequence check passed: KD batch, graph term, adapter and eval agree on {n} tokens "
              f"(--bos-mode {bos_mode()}: BOS id {bos_id} leads {where})")

    def _eval_on(self, model, dataset_name: str, test_dataset: PromptAnswerDataset) -> float:
        cfg = self.config
        # A no-op for the bf16 teacher.
        with self._autocast():
            return eval_model(
                model, self.tokenizer, test_dataset, dataset_name,
                eval_batch_size_for(cfg.eval_batch_size,
                                    model is getattr(self, "teacher", None)),
                cfg.max_eval_tokens,
            )

    def _eval(self) -> float:
        return self._eval_on(self.model, self.config.dataset, self.test_dataset)

    def _eval_teacher(self) -> float:
        self._teacher_to(_DEVICE)
        return self._eval_on(self.teacher, self.config.dataset, self.test_dataset)

    def _eval_all_extra(self) -> Dict[str, float]:
        return {ds: self._eval_on(self.model, ds, td) for ds, td in self.extra_test_datasets.items()}

    def _eval_teacher_all_extra(self) -> Dict[str, float]:
        self._teacher_to(_DEVICE)
        return {ds: self._eval_on(self.teacher, ds, td) for ds, td in self.extra_test_datasets.items()}

    def _flush_caches(self) -> None:
        """Persist new teacher targets and pinned memberships (each merges with its file)."""
        if self.teacher_target_cache is not None:
            self.teacher_target_cache.flush()
        mc = self.graph_config.membership_cache if self.graph_config is not None else None
        if isinstance(mc, MembershipCache):
            mc.flush()

    def _teacher_to(self, device: torch.device) -> None:
        """--offload-teacher: move the teacher (in place, so the adapter's parameter
        references follow) between host RAM and the GPU; a no-op otherwise."""
        if not self.config.offload_teacher:
            return
        dev = torch.device(device)
        if next(self.teacher.parameters()).device.type == dev.type:
            return
        self.teacher.to(dev)
        if dev.type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _maybe_refresh_membership(self) -> None:
        """--membership-refresh-every N: every N steps the frozen membership reference takes the
        student's current weights and the stored memberships are dropped, so each prompt's
        supernodes are re-selected on the new reference when it next comes up. Memberships of
        later windows are kept in memory only (the disk cache is the untrained student's)."""
        n = getattr(self.config, "membership_refresh_every", 0)
        if not n or self._train_step % n or self._train_step >= self.config.steps:
            return
        adapter = self.graph_config.membership_adapter
        if adapter is None:
            return
        self._flush_caches()  # keep this window's new untrained-student memberships, if any
        with torch.no_grad():
            adapter.model.load_state_dict(self.model.state_dict())
        adapter.model.eval().requires_grad_(False)
        self.graph_config.membership_cache = MembershipCache()
        self.history.setdefault("membership_refresh_steps", []).append(self._train_step)
        print(f"  step {self._train_step} | pinned membership re-anchored on the current weights")

    def _lambda_graph_now(self) -> float:
        """lambda_graph, or the linear ramp to --lambda-graph-final at the current step."""
        final = getattr(self.config, "lambda_graph_final", None)
        if final is None:
            return self.config.lambda_graph
        frac = min(max(self._train_step / max(self.config.steps, 1), 0.0), 1.0)
        return self.config.lambda_graph + (final - self.config.lambda_graph) * frac

    def _grad_snapshot(self, grad: torch.Tensor) -> torch.Tensor:
        """A copy of a gradient for --track-grad-metrics, on the host or (--grad-metrics-device
        cuda) next to the model: the same numbers either way."""
        if self.config.grad_metrics_device == "cuda":
            return grad.detach().clone()
        return grad.detach().to("cpu", copy=True)

    def train_epoch(self, *, max_steps: Optional[int] = None) -> Dict[str, float]:
        self.model.train()
        cfg = self.config
        grad_accum = cfg.grad_accum_steps

        total_kl = 0.0
        total_graph = 0.0
        n_steps = 0
        accum_kl = 0.0
        accum_graph = 0.0
        accum_kl_gnorm = 0.0
        accum_graph_gnorm = 0.0
        accum_cos = 0.0
        accum_flip = 0.0
        accum_clip = 0.0
        accum_dtheta = accum_dtheta_rel = float("nan")
        accum_aligned = 0.0
        accum_teacher_sn = 0.0
        accum_graph_real = 0.0
        accum_graph_whole = 0.0
        accum_flops = 0
        accum_time_teacher = 0.0
        accum_time_student = 0.0
        accum_cache_hits = 0.0
        accum_graph_prompts = 0.0
        micro_step = 0
        accum_mcd = 0.0
        # Matmul / attention FLOPs of each micro-step's forward and backward
        # passes; a no-op unless --track-flops. Entered around the compute only,
        # so the eval and the optimizer step stay outside it.
        flop_counter = step_flop_counter(cfg.track_flops)

        self.optimizer.zero_grad()
        if _DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(_DEVICE)
        for batch in cycle_loader(self.loader, max_steps):
            if max_steps is not None and n_steps >= max_steps:
                break
            flop_counter.reset()
            input_ids = batch["input_ids"].to(_DEVICE)
            attention_mask = batch["attention_mask"].to(_DEVICE)
            response_mask = batch["response_mask"].to(_DEVICE)
            # --on-policy-frac: on this share of steps the KD term is scored on the student's own samples
            # (GKD / on-policy distillation) instead of the dataset's answers. The graph term keeps the
            # dataset's prompts and decision tokens.
            if cfg.on_policy_frac > 0 and self._on_policy_rng.random() < cfg.on_policy_frac:
                input_ids, attention_mask, response_mask = student_rollout_batch(
                    self.model, self.tokenizer, input_ids, attention_mask, response_mask,
                    cfg.on_policy_max_tokens, 1.0, self._autocast)
            kd_mask = kl_position_mask(
                attention_mask, response_mask, cfg.kl_tokens,
                input_ids=input_ids, bos_token_id=self.tokenizer.bos_token_id)

            # With grad_accum == 1 the optimizer has just zeroed .grad, so the
            # gradient after kl.backward() *is* this step's KL gradient and no
            # snapshot is needed. With accumulation it is not, so record the
            # carried-over gradient and subtract it back out below.
            grads_at_start = None
            if cfg.track_grad_metrics and grad_accum > 1:
                grads_at_start = {
                    n: self._grad_snapshot(p.grad)
                    for n, p in self.model.named_parameters() if p.grad is not None
                }

            # ── Graph inputs (chosen before the KD forward) ──────────────────
            # Nothing in the KD forward/backward draws from `random`, so choosing
            # here gives the same prompts as choosing after it. It lets
            # --offload-teacher build the teacher's graph targets while the teacher
            # is on the GPU and no student gradient exists yet.
            prompts, answers = self._graph_inputs(batch, input_ids, attention_mask, micro_step)
            # --graph-stop-step: past step N the graph term is skipped (an empty
            # prompt list returns a zero loss and no backward).
            graph_active = cfg.graph_stop_step <= 0 or self._train_step < cfg.graph_stop_step
            teacher_targets = None
            pre_time_teacher, pre_cache_hits = 0.0, 0
            if cfg.offload_teacher:
                self._teacher_to(_DEVICE)
                if graph_active and prompts:
                    with flop_counter:
                        teacher_targets, pre_time_teacher, pre_cache_hits = compute_teacher_targets(
                            prompts=prompts, answers=answers, teacher_adapter=self.teacher_adapter,
                            config=self.graph_config, device=_DEVICE,
                        )

            # ── KL loss ───────────────────────────────────────────────────────
            with flop_counter:
                mcd = self.mcd
                # MCD reads the first layer's MLP input of this forward and backpropagates through
                # it, which a reentrant checkpointed layer would not allow (it runs without grad), so
                # checkpointing is off for that one layer; the others stay checkpointed.
                with contextlib.ExitStack() as stack:
                    student_io = teacher_io = None
                    if mcd is not None:
                        stack.enter_context(without_gradient_checkpointing(
                            self.model.model.layers[mcd.layers["student"][0]]))
                        student_io = stack.enter_context(mcd.capture(self.model))
                    with self._autocast():
                        student_logits = self.model(input_ids, attention_mask=attention_mask).logits
                self._last_tf_acc = first_answer_token_accuracy(
                    student_logits.detach(), input_ids, response_mask)

                with torch.no_grad(), contextlib.ExitStack() as stack:
                    if mcd is not None:
                        teacher_io = stack.enter_context(mcd.capture(self.teacher))
                    teacher_logits = self.teacher(input_ids, attention_mask=attention_mask).logits
                # --offload-teacher: done with the teacher for this step.
                self._teacher_to("cpu")
                if cfg.track_token_kl:
                    self._last_token_kl = token_kl_stats(
                        student_logits.detach(), teacher_logits, input_ids, response_mask,
                        self._batch_decision_ks(batch["prompts"], batch["answers"]), cfg.temperature)

                if cfg.kd_target == "argmax":
                    kl = argmax_kd_loss(
                        student_logits, teacher_logits, kd_mask, cfg.kl_token_chunk_size,
                    ) / grad_accum
                elif cfg.kd_loss == "fkl":
                    kl = kl_loss(
                        student_logits, teacher_logits, kd_mask,
                        cfg.temperature, cfg.kl_token_chunk_size,
                    ) / grad_accum
                else:
                    kl = divergence_loss(
                        student_logits, teacher_logits, kd_mask, cfg.temperature, cfg.kd_loss,
                        cfg.kd_beta, cfg.kd_skew, cfg.kl_token_chunk_size,
                    ) / grad_accum

                kl_finite = torch.isfinite(kl)
                mcd_loss = None
                if mcd is not None:
                    mcd_loss = mcd.loss(student_io, teacher_io, response_mask)
                    del student_io, teacher_io
                # ``kl`` stays unscaled so step_kl_loss is comparable across
                # --lambda-kl settings; only the backward carries the weight.
                if kl_finite and (cfg.lambda_kl != 0.0 or mcd_loss is not None):
                    total = kl if cfg.lambda_kl == 1.0 else kl * cfg.lambda_kl
                    if mcd_loss is not None and torch.isfinite(mcd_loss):
                        # The reference's loss + alpha * warmup_factor * attribution_loss.
                        total = total + mcd.cfg.weight * mcd.warmup_factor(self._train_step) * mcd_loss
                    total.backward()
                    del total
                # The graph term below builds a double-backward graph over the
                # student; the two B x L x V logit tensors (3.6 GB each in bf16 at
                # a 444-token context) are done and must not sit next to it.
                del student_logits, teacher_logits

            # ── Graph loss ────────────────────────────────────────────────────
            if cfg.track_grad_metrics:
                # Held on the host: an fp32 copy of every gradient is 4.9 GB on
                # the 1B student, and it would otherwise sit on the GPU through
                # the graph term, whose double-backward graph is the run's peak.
                # Two transfers of that size cost ~2 s against a ~40 s step. On a short step
                # they dominate (0.5 s of a 2 s step on the 0.5B student, measured), which is
                # what --grad-metrics-device cuda is for.
                grads_before = {
                    n: self._grad_snapshot(p.grad) if p.grad is not None else None
                    for n, p in self.model.named_parameters()
                }
            # --graph-grad-cap: a host copy of the KD gradient (~2.5 GB in bf16); the graph
            # backward is the run's memory peak, so it stays off the GPU.
            cap_kd_grads = None
            if cfg.graph_grad_cap > 0:
                cap_kd_grads = {
                    n: p.grad.detach().to("cpu", copy=True) if p.grad is not None else None
                    for n, p in self.model.named_parameters()
                }
            with flop_counter:
                graph_loss_tensor, graph_metrics = backward_batch_graph_loss(
                    prompts=prompts if graph_active else [],
                    answers=answers if graph_active else [],
                    student_adapter=self.student_adapter,
                    teacher_adapter=self.teacher_adapter,
                    config=self.graph_config,
                    device=_DEVICE,
                    loss_scale=self._lambda_graph_now() / grad_accum,
                    teacher_targets=teacher_targets,
                )
            del teacher_targets
            graph_metrics["graph_time_teacher"] = graph_metrics.get("graph_time_teacher", 0.0) + pre_time_teacher
            graph_metrics["teacher_cache_hits"] = graph_metrics.get("teacher_cache_hits", 0.0) + pre_cache_hits
            graph_val = float(graph_loss_tensor.item())
            # Supernode counts are logged every step: teacher and student nodes are
            # matched by label, and a drop here means the target has degraded.
            accum_aligned += float(graph_metrics.get("aligned_teacher_supernodes", 0.0))
            accum_teacher_sn += float(graph_metrics.get("teacher_supernodes", 0.0))
            accum_graph_real += float(graph_metrics.get("edge_loss_real_target", 0.0))
            accum_graph_whole += float(graph_metrics.get("edge_loss_whole_rows", 0.0))
            accum_time_teacher += float(graph_metrics.get("graph_time_teacher", 0.0))
            accum_time_student += float(graph_metrics.get("graph_time_student", 0.0))
            accum_cache_hits += float(graph_metrics.get("teacher_cache_hits", 0.0))
            accum_graph_prompts += float(graph_metrics.get("graph_prompts", 0.0))
            if cfg.track_grad_metrics:
                # grads_before is the gradient after the KL backward and before the
                # graph backward, so the graph contribution is exactly the delta
                # across backward_batch_graph_loss. Everything below accumulates as
                # scalars in one pass, so it costs no memory beyond that snapshot.
                # The graph gradient here is already scaled by lambda_graph, since
                # loss_scale carries it -- so these norms compare what actually
                # reaches the optimizer, not the two losses in the abstract.
                dot = kl_sq = graph_sq = 0.0
                flipped = total_elems = 0
                for n, p in self.model.named_parameters():
                    if p.grad is None:
                        continue
                    before = grads_before.get(n)
                    # The snapshot lives on the host; bring this tensor back once
                    # and use that copy for both the KL gradient and the delta.
                    before = (torch.zeros_like(p.grad) if before is None
                              else before.to(p.grad.device))
                    g_kl = before.float()
                    if grads_at_start is not None:
                        start = grads_at_start.get(n)
                        if start is not None:
                            g_kl = g_kl - start.to(p.grad.device).float()
                    g_graph = (p.grad - before).float()
                    dot += float((g_kl * g_graph).sum().item())
                    kl_sq += float((g_kl * g_kl).sum().item())
                    graph_sq += float((g_graph * g_graph).sum().item())
                    # Adam normalises per parameter, so what decides whether the
                    # graph term changes an update is not its norm but whether it
                    # flips the sign. This is the quantity that explains how a term
                    # orders of magnitude smaller in norm still moves the model.
                    flipped += int((torch.sign(g_kl + g_graph) != torch.sign(g_kl)).sum().item())
                    total_elems += g_kl.numel()
                denom = (kl_sq ** 0.5) * (graph_sq ** 0.5)
                accum_kl_gnorm += kl_sq ** 0.5
                accum_graph_gnorm += graph_sq ** 0.5
                accum_cos += dot / denom if denom > 0 else 0.0
                # A "flip" is only defined against a nonzero KD gradient. With
                # --lambda-kl 0 every sign(g_kl) is 0, so sign(g_kl + g_graph)
                # differs wherever the graph gradient is nonzero and the metric
                # would read as the fraction of parameters the graph term touches
                # (~0.70), not as a flip rate. Report NaN instead, as ratio does.
                accum_flip += (flipped / total_elems) if (total_elems and kl_sq > 0) else float("nan")
                del grads_before, grads_at_start

            # After the grad metrics, so step_grad_cosine / ratio stay the raw graph
            # gradient; the factor applied is logged as step_graph_cap_scale.
            if cap_kd_grads is not None:
                self._cap_scale = self._cap_graph_grad(cap_kd_grads, cfg.graph_grad_cap)
                del cap_kd_grads

            micro_step += 1

            if not kl_finite:
                if micro_step % grad_accum == 0:
                    self.optimizer.zero_grad()
                continue

            accum_kl += float(kl.item())
            accum_graph += graph_val
            if mcd_loss is not None:
                accum_mcd += float(mcd_loss.item())
            accum_flops += flop_counter.flops

            if micro_step % grad_accum == 0:
                # The graph loss is backpropagated inside backward_batch_graph_loss
                # with no finiteness check of its own, so guard here: a single
                # non-finite gradient would otherwise poison the Adam moment
                # estimates permanently. clip_grad_norm_ turns an infinite total
                # norm into NaN grads, but those are discarded by the zero_grad
                # below when the step is skipped.
                total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), _GRAD_CLIP)
                accum_clip = float(total_norm)
                if torch.isfinite(total_norm):
                    canary = ParamChangeCanary(self.model) if self._train_step == 0 else None
                    self._last_lr = apply_lr_schedule(
                        self.optimizer, self._train_step + 1, cfg.steps, cfg.learning_rate,
                        cfg.warmup_steps, cfg.lr_floor)
                    self._step_tracker.snapshot(self.model)
                    self.optimizer.step()
                    accum_dtheta, accum_dtheta_rel = self._step_tracker.delta(self.model)
                    if canary is not None:
                        log_first_step_canary(canary.report(self.model), self.history)
                else:
                    print(
                        f"  step {self._train_step + 1} | WARN: non-finite grad norm "
                        f"({total_norm.item()}); skipping optimizer step"
                    )
                cap_str = ""
                if cfg.graph_grad_cap > 0:
                    self.history["step_graph_cap_scale"].append(self._cap_scale)
                    cap_str = f" | cap scale={self._cap_scale:.3f}"
                self.optimizer.zero_grad()

                self._train_step += 1
                self._maybe_refresh_membership()
                if self.mcd is not None:
                    self.history["step_mcd_loss"].append(accum_mcd)
                    self.history["step_mcd_weight"].append(
                        self.mcd.cfg.weight * self.mcd.warmup_factor(self._train_step - 1))
                    accum_mcd = 0.0
                    retrain_counter = step_flop_counter(cfg.track_flops)
                    with retrain_counter:
                        self.mcd.maybe_retrain(self._train_step)
                    if cfg.track_flops:
                        self.history["step_mcd_retrain_flops"].append(retrain_counter.flops)
                    self.history["mcd_transcoders"] = list(self.mcd.log)
                self.history["train_step"].append(self._train_step)
                self.history["step_kl_loss"].append(accum_kl)
                self.history["step_tf_acc"].append(self._last_tf_acc)
                self.history["step_lr"].append(self._last_lr)
                if cfg.track_token_kl:
                    for name, val in getattr(self, "_last_token_kl", {}).items():
                        self.history[f"step_token_{name}"].append(val)
                if self.scored_tokens is not None and "graph_decision_tokens" not in self.history:
                    self.history["graph_decision_tokens"] = dict(self.scored_tokens)
                    if getattr(self, "_token_scores", None) is not None:
                        self.history["graph_decision_token_scores"] = self._token_scores
                self.history["step_graph_loss"].append(accum_graph)
                total_kl += accum_kl
                total_graph += accum_graph
                if cfg.track_grad_metrics:
                    mean_cos = accum_cos / grad_accum
                    mean_flip = accum_flip / grad_accum
                    ratio = accum_graph_gnorm / accum_kl_gnorm if accum_kl_gnorm else float("nan")
                    mean_clip = accum_clip
                    for key, val in (
                        ("step_kl_gnorm", accum_kl_gnorm),
                        ("step_graph_gnorm", accum_graph_gnorm),
                        ("step_grad_ratio", ratio),
                        ("step_grad_cosine", mean_cos),
                        ("step_grad_signflip", mean_flip),
                        ("step_clip_norm", mean_clip),
                        ("step_update_norm", accum_dtheta),
                        ("step_update_rel", accum_dtheta_rel),
                    ):
                        self.history[key].append(val)
                    gnorm_str = (
                        f" | |g_KL|={accum_kl_gnorm:.4f} | |g_graph|={accum_graph_gnorm:.4f}"
                        f" | ratio={ratio:.4f} | cos={mean_cos:+.4f}"
                        f" | signflip={mean_flip:.3f} | clip={mean_clip:.3f}"
                        f" | dtheta={accum_dtheta:.3e}"
                    )
                else:
                    gnorm_str = ""
                self.history["step_aligned_supernodes"].append(accum_aligned / grad_accum)
                self.history["step_teacher_supernodes"].append(accum_teacher_sn / grad_accum)
                if cfg.scramble_teacher_graph:
                    # The loss the scrambled run is *not* training on: the student
                    # against the real teacher target, for drift monitoring.
                    self.history["step_graph_loss_real_target"].append(accum_graph_real)
                    self.history["scramble_permutations"] = {
                        str(k): v for k, v in self.graph_config.scramble_permutations.items()
                    }
                    scramble_str = f" | Graph(real target)={accum_graph_real:.4f}"
                else:
                    scramble_str = ""
                if self.graph_filler is not None:
                    # The loss on every source (not trained on), comparable with unmasked runs.
                    self.history["step_graph_loss_whole_rows"].append(accum_graph_whole / grad_accum)
                    self.history["graph_filler_tokens"] = dict(self.graph_filler)
                    scramble_str += f" | Graph(whole rows)={accum_graph_whole / grad_accum:.4f}"
                if cfg.track_flops:
                    self.history["step_flops"].append(accum_flops)
                    flops_str = f" | FLOPs={accum_flops:.3e}"
                else:
                    flops_str = ""
                self.history["step_graph_time_teacher"].append(accum_time_teacher)
                self.history["step_graph_time_student"].append(accum_time_student)
                self.history["step_teacher_cache_hits"].append(accum_cache_hits)
                # Peak allocation over the step, and what is still resident once
                # the step is over. A run that OOMs after n identical steps is
                # either a peak that finally landed on a long batch (peak varies,
                # resident flat) or a leak (resident climbs step over step); the
                # traceback alone cannot tell the two apart.
                if _DEVICE.type == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated(_DEVICE) / 2**30
                    resident_gb = torch.cuda.memory_allocated(_DEVICE) / 2**30
                    torch.cuda.reset_peak_memory_stats(_DEVICE)
                    self.history["step_peak_mem_gb"].append(peak_gb)
                    self.history["step_resident_mem_gb"].append(resident_gb)
                    mem_str = f" | mem peak {peak_gb:.1f}G resident {resident_gb:.1f}G"
                else:
                    mem_str = ""
                hits_str = (
                    f", cache hits {accum_cache_hits:.0f}/{accum_graph_prompts:.0f}"
                    if self.teacher_target_cache is not None else ""
                )
                time_str = (
                    f" | graph {accum_time_teacher + accum_time_student:.0f}s"
                    f" (teacher {accum_time_teacher:.0f}s, student {accum_time_student:.0f}s{hits_str})"
                )
                print(
                    f"  step {self._train_step} | KL={accum_kl:.4f} | "
                    f"Graph={accum_graph:.4f}{scramble_str}{gnorm_str}{cap_str}{flops_str}{time_str}{mem_str}"
                )
                accum_kl = 0.0
                accum_graph = 0.0
                accum_kl_gnorm = 0.0
                accum_graph_gnorm = 0.0
                accum_cos = 0.0
                accum_flip = 0.0
                accum_clip = 0.0
                accum_aligned = 0.0
                accum_teacher_sn = 0.0
                accum_graph_real = 0.0
                accum_graph_whole = 0.0
                accum_flops = 0
                accum_time_teacher = 0.0
                accum_time_student = 0.0
                accum_cache_hits = 0.0
                accum_graph_prompts = 0.0
                n_steps += 1

        denom = max(n_steps, 1)
        return {"kl_loss": total_kl / denom, "graph_loss": total_graph / denom}

    def train(self) -> Dict[str, List]:
        cfg = self.config
        os.makedirs(cfg.save_dir, exist_ok=True)

        if cfg.resume:
            # The config record and baselines were taken by the original run and
            # came back with the history; re-running the baseline eval would
            # score the checkpoint, not the untrained student.
            if self.history.get("config"):
                print(describe_run_setup(self.history["config"]))
            record_resumed_config(self.history, cfg, self.model, self.optimizer)
            self.history["resumed_at_step"].append(self._train_step)
            print(f"Resuming at step {self._train_step}/{cfg.steps}; skipping baseline eval.")
        else:
            self.history["config"] = run_config_record(cfg, self.model, self.optimizer)
            print(describe_run_setup(self.history["config"]))

            run_baselines(
                self.shared, self.history,
                student=self._eval, teacher=self._eval_teacher, extra=self._eval_all_extra,
                teacher_extra=self._eval_teacher_all_extra,
            )

        sample = self.loader.dataset[0]
        print("─" * 60)
        print("Sample [0]:")
        print(f"  prompt:  {str(sample['prompt'])[:120]!r}")
        print(f"  answer:  {str(sample['answer'])[:80]!r}")
        print(f"  tokens:  {sample['input_ids'].shape[0]} total, {sample['prompt_len']} prompt")
        print("─" * 60)

        print(
            f"Graph-KD | student={cfg.model} | teacher={cfg.teacher} | dataset={cfg.dataset}"
            f" | steps={cfg.steps} | lr={cfg.learning_rate} | temp={cfg.temperature}"
            f" | lambda_graph={cfg.lambda_graph} | lambda_kl={cfg.lambda_kl}"
            f" | nodes_per_label={cfg.nodes_per_label} | graph at {cfg.graph_position}"
            + (" | CONTROL: scrambled teacher graph" if cfg.scramble_teacher_graph else "")
            + (f" | graph grad cap {cfg.graph_grad_cap:g} x |g_KD|" if cfg.graph_grad_cap > 0 else "")
            + (f" | share floor {cfg.graph_share_floor:g}" if cfg.graph_share_floor > 0 else "")
            + (" | KD target: teacher argmax (hard labels, no gold)" if cfg.kd_target == "argmax" else "")
            + (f" | KD loss: {cfg.kd_loss}" if cfg.kd_loss != "fkl" else "")
            + (f" | on-policy share {cfg.on_policy_frac:g}" if cfg.on_policy_frac > 0 else "")
            + (f" | graph temperature {cfg.graph_temperature:g}" if cfg.graph_temperature > 0 else "")
            + (f" | graph term on steps 1-{cfg.graph_stop_step} only" if cfg.graph_stop_step > 0 else "")
            + (f" | graph rows: {cfg.graph_rows}" if cfg.graph_rows != "all" else "")
            + (" (only those rows attributed)" if cfg.graph_restrict_rows and cfg.graph_rows != "all" else "")
            + (f" | top {cfg.graph_row_targets} members of a node as row targets" if cfg.graph_row_targets else "")
            + (f" | {cfg.graph_row_sample} sampled members (position, output node) per row"
               + (f", anchored on the exact row every {cfg.graph_row_anchor} visits" if cfg.graph_row_anchor else "")
               if parse_row_sample(cfg.graph_row_sample) else "")
            + (f" | graph gradient replayed on {cfg.graph_replay_rows} sampled rows" if cfg.graph_replay_rows else "")
            + (" | replay from one forward per chunk" if cfg.graph_replay_shared else "")
            + (f" | tool-name tokens graphed: {cfg.decision_name_tokens}"
               if cfg.graph_position == "decision-tokens" else "")
            + (f" | {cfg.graph_position_bands} depth bands per position" if cfg.graph_position_bands > 1 else "")
            + (" | output node from the last token only" if cfg.output_node_positions == "last" else "")
            + (f" | top-{cfg.graph_edge_topk} teacher edges per row" if cfg.graph_edge_topk else "")
            + (f" | plus the rows of the decision row's {cfg.graph_source_rows} heaviest content sources"
               if cfg.graph_source_rows else "")
            + (f" | sources: tokens in under {cfg.graph_filler_frequency:.0%} of training examples, own position dropped"
               if cfg.graph_filler_frequency else "")
            + (f" | sources: tokens whose teacher decision-row share varies (cv > {cfg.graph_filler_variability:g}), "
               "own position dropped" if cfg.graph_filler_variability else "")
            + (f" | row shares to the power {cfg.graph_row_power:g}" if cfg.graph_row_power != 1.0 else "")
            + (f" | graph term on {cfg.n_graph_problems} problems a step, every decision token of each"
               if cfg.n_graph_problems else "")
            + (f" | decision tokens by min(prompt swap, untrained-student KL) > {cfg.decision_score_threshold:g}"
               if cfg.graph_position == "scored-tokens" else "")
        )

        # The graph term calls gc.collect() after every step (or prompt) so the reference cycles of a
        # double-backward graph release their GPU memory. Everything alive now (models, tokenizer,
        # data, caches) lives for the whole run: frozen, a collection scans only what the run
        # creates from here on, 0.15 s less per collection on this setup. Reference counting
        # frees a frozen object as before.
        gc.collect()
        gc.freeze()
        while self._train_step < cfg.steps:
            remaining = cfg.steps - self._train_step
            metrics = self.train_epoch(max_steps=min(cfg.eval_every_n_steps, remaining))
            if not metrics:
                break
            self.history["kl_loss"].append(metrics["kl_loss"])
            self.history["graph_loss"].append(metrics["graph_loss"])
            self._flush_caches()

            acc = self._eval()
            self.history["accuracy"].append(acc)
            self.history["accuracy_step"].append(self._train_step)
            extra_accs = self._eval_all_extra()
            for ds, ds_acc in extra_accs.items():
                self.history[f"accuracy_{ds}"].append(ds_acc)
            extra_str = "".join(f" | {ds}={a:.4f}" for ds, a in extra_accs.items())
            print(f"  [eval] step {self._train_step}/{cfg.steps} | Acc={acc:.4f}{extra_str}")
            refresh_curves(self.history, cfg.save_dir, step=self._train_step,
                           losses=[("step_kl_loss", "KL Loss"), ("step_graph_loss", "Graph Loss")])
            # The periodic checkpoint is written here, after the eval and the teacher-cache
            # flush, and not inside train_epoch: a run resumed from it then keeps this step's
            # eval in its history and starts from the RNG state the next interval's shuffle
            # reads, so it sees the same batches an uninterrupted run would. The last step
            # writes only the final checkpoint below.
            if self._train_step < cfg.steps:
                self._last_save_step = maybe_save_periodic_checkpoint(
                    self.model, self.tokenizer, cfg.save_dir,
                    self._train_step, cfg.save_every_n_steps,
                    self._last_save_step, self.history,
                    optimizer=self.optimizer,
                    keep_every=getattr(cfg, "keep_checkpoint_every", 0),
                )

        gc.unfreeze()
        self._flush_caches()
        save_history(self.history, cfg.save_dir)
        save_curves(
            self.history, cfg.save_dir,
            losses=[("step_kl_loss", "KL Loss"), ("step_graph_loss", "Graph Loss")],
        )
        if cfg.save_every_n_steps != 0:
            save_checkpoint(self.model, self.tokenizer, cfg.save_dir)
        else:
            print("--save-every-n-steps is 0; not writing the trained model")
        print(f"Results saved to: {cfg.save_dir}")
        return dict(self.history)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KD + graph distillation: position supernodes and an output node, chosen from every MLP neuron."
    )
    add_standard_args(parser)
    add_kd_args(parser)
    group = parser.add_argument_group("kd_graph_args")
    group.add_argument("--lambda-graph", type=float, nargs="+", default=[1.0], dest="lambda_graph",
                       help="Weight on the graph term. Several values sweep; see --lr.")
    group.add_argument("--lambda-kl", type=float, nargs="+", default=[1.0], dest="lambda_kl",
                       help="Weight on the KD term. 0 trains on the graph loss alone; the KL is "
                            "still computed and logged as step_kl_loss, it just gets no backward.")
    group.add_argument("--nodes-per-label", type=int, nargs="+", default=[100], dest="nodes_per_label",
                       help="Neurons per supernode: each token position's node takes its top N neurons by "
                            "influence on the prediction, the output node the top N by direct logit match, "
                            "both over every MLP neuron of the model. Teacher and student alike.")
    group.add_argument(
        "--graph-loss-type", type=str, nargs="+", default=["jsd"], dest="graph_loss_type",
        choices=["jsd", "kld", "mse", "mse-norm", "mse-scale", "rel-mse"],
        help="rel-mse: relative squared error on the signed, globally normalised matrices "
             "(pair it with --supergraph-aggregation raw-signed); the others act on "
             "|entries| row-normalised.",
    )
    group.add_argument(
        "--supergraph-aggregation", type=str, nargs="+", default=["normalised"],
        dest="supergraph_aggregation", choices=["normalised", "raw-signed"],
        help="normalised: per-target |inbound| shares with frac_external weighting (only row shape "
             "is compared across models). raw-signed: mean over target members of the summed raw "
             "signed edges, whole matrix divided once by its |mass| (keeps sign and relative edge "
             "strength).",
    )
    group.add_argument(
        "--freeze-attention", action="store_true", dest="freeze_attention",
        help="Stop-gradient the attention pattern when computing attribution-graph edges, "
             "so edges reflect only the direct residual-stream path. Forces an eager "
             "attention kernel (slower and more memory than SDPA).",
    )
    group.add_argument(
        "--freeze-rms-norm", action="store_true", dest="freeze_rms_norm",
        help="Stop-gradient the RMSNorm reciprocal-norm scale when computing "
             "attribution-graph edges. No speed penalty.",
    )
    group.add_argument("--top-k-logits", "--top_k_logits", type=float, nargs="+", default=[0.95],
                       dest="top_k_logits")
    group.add_argument("--teacher-graph-batch-size", type=int, default=512,
                       dest="teacher_graph_batch_size")
    group.add_argument("--student-graph-batch-size", type=int, default=128,
                       dest="student_graph_batch_size")
    group.add_argument("--n-graph-prompts", type=int, default=None, dest="n_graph_prompts",
                       help="Max prompts per batch to compute graph loss for (None = all).")
    group.add_argument("--offload-teacher", action="store_true", dest="offload_teacher",
                       help="Keep the teacher in host RAM except while computing its graph targets "
                            "and KD logits at the start of each step (identical results, lower peak "
                            "memory, two host<->GPU copies of the teacher per step).")
    group.add_argument("--keep-checkpoint-every", type=int, default=0, dest="keep_checkpoint_every",
                       help="Also keep a resumable copy checkpoint-step<N> of each periodic checkpoint whose step "
                            "is a multiple of this (needs --save-every-n-steps dividing it; ~3 GB each for the "
                            "0.5B student with Adam). 0, the default: rolling pair only.")
    group.add_argument("--membership-refresh-every", type=int, default=0, dest="membership_refresh_every",
                       help="With --pin-student-membership: every N steps re-anchor the frozen reference on "
                            "the current weights and re-select each prompt's supernodes as it next comes up "
                            "(0, the default: chosen once on the untrained student).")
    group.add_argument("--lambda-graph-final", type=float, default=None, dest="lambda_graph_final",
                       help="Ramp the graph weight linearly from --lambda-graph at step 0 to this at the "
                            "last step (default: constant).")
    group.add_argument("--graph-gc", choices=["prompt", "step"], default="prompt", dest="graph_gc",
                       help="Python gc.collect + CUDA empty_cache after every graph prompt (default; bounded "
                            "peak memory) or once per step (~3.5 s a step faster on the 0.5B student; "
                            "identical numbers, higher peak).")
    group.add_argument("--graph-verbose", action="store_true", dest="graph_verbose")
    group.add_argument(
        "--grad-metrics-device", choices=["cpu", "cuda"], default="cpu", dest="grad_metrics_device",
        help="Where --track-grad-metrics holds its copy of the KD gradient through the graph backward. cpu "
             "(default) keeps it off the GPU, whose peak is the graph term, at two host transfers a step: "
             "2 s on the 1B student, 0.5 s on the 0.5B one. cuda keeps it on the GPU (2 GB in float32 on "
             "the 0.5B student): the same numbers, no transfer.",
    )
    group.add_argument(
        "--track-grad-metrics", "--track_grad_metrics", "--track-grad-norms",
        action="store_true", dest="track_grad_metrics",
        help="Per-step gradient diagnostics, also recorded in the history: the KL and "
             "graph gradient norms and their ratio (the graph norm is post-lambda_graph, "
             "so it is what actually reaches the optimizer), cos(graph, KD) -- which "
             "Appendix A measures only at initialisation -- the fraction of parameter "
             "entries whose update sign the graph term flips, and the pre-clip total "
             "gradient norm against the 1.0 clip threshold. --track-grad-norms still works.",
    )
    group.add_argument(
        "--full-graph-gradient", action="store_true", dest="full_graph_gradient",
        help="Backpropagate the graph loss through the edge attribution itself (double backward), so the "
             "path between two neurons is trained, not only the source neuron's write vector.",
    )
    group.add_argument(
        "--full-graph-gradient-replay", action="store_true", dest="full_graph_gradient_replay",
        help="The --full-graph-gradient gradient, recomputed one row chunk at a time inside the backward "
             "(attribution runs twice) so memory stays at one chunk however many rows are attributed.",
    )
    group.add_argument(
        "--pin-student-membership", action="store_true", dest="pin_student_membership",
        help="Choose each prompt's student supernodes once, on a frozen copy of the untrained student, and "
             "reuse them at every later visit (the graph loss is then smooth in the current weights).",
    )
    group.add_argument(
        "--teacher-target-cache", "--teacher_target_cache",
        type=str, default="cache/teacher_targets", dest="teacher_target_cache_dir",
        help="Directory (relative to the data root unless absolute) holding one file per "
             "teacher-side configuration with every prompt's teacher target built so "
             "far. A prompt's target is computed once and reused by every later run, "
             "seed or lambda with the same teacher settings; the key hashes the "
             "graph_loss source so code changes never serve stale targets. 'none' "
             "disables it.",
    )
    group.add_argument(
        "--scramble-teacher-graph", "--scramble_teacher_graph",
        action="store_true", dest="scramble_teacher_graph",
        help="Control arm: permute each row of the teacher's supernode adjacency by a "
             "fixed derangement (one per row index, drawn once from the run seed and "
             "reused for every prompt), so the target keeps the teacher's numbers and "
             "per-row sparsity but carries no information about which supernode routes "
             "to which. Supernode selection, the student's graph and the loss are "
             "unchanged. The loss against the real target is still logged as "
             "step_graph_loss_real_target, and the permutations as "
             "scramble_permutations. A scrambled target starts further from the "
             "student, so rescale --lambda-graph to match the real run's step-1 "
             "step_grad_ratio before comparing arms.",
    )
    group.add_argument(
        "--graph-grad-cap", type=float, nargs="+", default=[0.0], dest="graph_grad_cap",
        help="Each step, scale the graph gradient down so |g_graph| <= c |g_KD| (whole-model "
             "norms, fp32), so a graph-gradient spike cannot take over the update's direction; "
             "0 (default) is off. step_grad_ratio logs the raw ratio, step_graph_cap_scale the "
             "factor applied. Needs --grad-accum-steps 1.",
    )
    group.add_argument(
        "--graph-share-floor", type=float, nargs="+", default=[0.0], dest="graph_share_floor",
        help="normalised aggregation: divide each neuron's |inbound| row by sum + delta * (mean "
             "neuron-row sum) instead of its sum, and weight members by their floored external "
             "mass, so a nearly silent neuron cannot make the shares' gradient blow up "
             "(graph.set_share_floor). Teacher and student alike; keys the teacher cache. 0 "
             "(default) is the original construction.",
    )
    group.add_argument(
        "--graph-position", type=str, nargs="+", default=["prompt-end"], choices=list(GRAPH_POSITIONS),
        dest="graph_position",
        help="Where the graph term attributes from. 'prompt-end' (default): the last prompt "
             "position, which predicts the first response token. 'answer-tokens': one graph per "
             "response token, each on the prompt plus the gold tokens before it. 'decision-tokens' "
             "(tool calls): the same, only at the tokens that carry a choice (the tool name's tokens "
             "and the first token of each argument value). KD still scores the whole response.",
    )
    group.add_argument(
        "--graph-rows", type=str, nargs="+", default=["all"], choices=["all", "last"], dest="graph_rows",
        help="Which supernode rows the graph loss scores. 'all' (default): every row. 'last': the "
             "output node's row and the row of the final token position, the position the graph "
             "attributes from.",
    )
    group.add_argument(
        "--graph-position-bands", type=int, nargs="+", default=[1], dest="graph_position_bands",
        help="Split each position's node into this many depth bands (by relative layer), each with "
             "its own --nodes-per-label neurons.",
    )
    group.add_argument(
        "--output-node-positions", type=str, nargs="+", default=["all"], choices=["all", "last"],
        dest="output_node_positions",
        help="Where the output node's neurons are taken from. 'all' (default): the top --nodes-per-label by "
             "direct logit match over every neuron at every token. 'last': only neurons at the last token, the "
             "one position whose MLP writes reach the attributed logits directly.",
    )
    group.add_argument(
        "--graph-restrict-rows", action="store_true", dest="graph_restrict_rows",
        help="With --graph-rows last, attribute only the neurons of the scored supernodes instead of "
             "every member. The loss is unchanged; the backward passes drop from every position's "
             "neurons to the two scored nodes'.",
    )
    group.add_argument(
        "--graph-row-targets", type=int, nargs="+", default=[0], dest="graph_row_targets",
        help="Target neurons per scored supernode. 0 (default): every member's inbound row is attributed. "
             "m > 0: only the node's top m members, and its row is the average over those m; every member "
             "is still a source. Cost is one backward pass per target, so 10 of 100 makes a graph about "
             "10x cheaper, which is what pays for every row (--graph-rows all) or for more graphs per step.",
    )
    group.add_argument(
        "--graph-row-sample", type=str, nargs="+", default=["0"], dest="graph_row_sample",
        help="Student only: members attributed per scored supernode on each visit, as 'P,O' (a position "
             "node, the output node) or one number for both. They are drawn afresh every visit, evenly "
             "spread over the node's positions and layers, and the row is their weighted mean; the teacher's "
             "target stays exact. '0' (default): every member. Each member is one backward pass and one row "
             "of the double backward, so '8,24' costs about a sixth of the exact graph. Measured row error "
             "(JSD to the exact row, 2026-12-05): position node 0.002 at 8 members, output node 0.005 at 24.",
    )
    group.add_argument(
        "--graph-row-anchor", type=int, nargs="+", default=[0], dest="graph_row_anchor",
        help="With --graph-row-sample and --pin-student-membership: n > 0 estimates each sampled row as the "
             "exact row stored at the prompt's last anchor plus the sampled members' change since, and "
             "re-anchors (one exact detached pass) after n visits of that prompt. Unbiased at any anchor age; "
             "its error comes from how differently members drift, not from how different they are. 0 "
             "(default): no anchor, the row is the sampled members' weighted mean.",
    )
    group.add_argument(
        "--graph-replay-rows", type=int, nargs="+", default=[0], dest="graph_replay_rows",
        help="Rows of a graph the full gradient is replayed on. 0 (default): every attributed row. n > 0: n "
             "rows sampled uniformly each time and weighted up, an unbiased estimate of the full gradient. "
             "The graph and the loss value are unchanged; the double backward, about 70%% of a graph's "
             "time, shrinks in proportion.",
    )
    group.add_argument(
        "--graph-replay-shared", action="store_true", dest="graph_replay_shared",
        help="Replay each chunk of the full graph gradient from ONE forward of the sequence with a backward "
             "batched over the chunk's targets, instead of a forward copy per target. Same rows and, to "
             "rounding, the same gradient. It pays when a chunk holds every replayed row (set "
             "--student-graph-batch-size to their number): measured with 32 rows, 0.22 s a graph against "
             "0.26 s in two chunks of 16, and 0.38 s against 0.47 s on the longest prompts, at less memory.",
    )
    group.add_argument(
        "--student-first-pass-batch-size", type=int, default=None, dest="student_first_pass_batch_size",
        help="Row chunk of the student's first, plain attribution pass (default: --student-graph-batch-size). "
             "It keeps no double-backward graph, so 2-4x the replay chunk fits. Same numbers, fewer chunks.",
    )
    group.add_argument(
        "--decision-name-tokens", type=str, nargs="+", default=["choice"], choices=list(DECISION_NAME_TOKENS),
        dest="decision_name_tokens",
        help="--graph-position decision-tokens: which tool-name tokens get a graph. 'choice' (default): the "
             "first, plus a later one only while another listed tool still matches the name so far. 'all': "
             "every tool-name token (every run before 2026-12-05).",
    )
    group.add_argument(
        "--graph-filler-frequency", type=float, nargs="+", default=[0.0], dest="graph_filler_frequency",
        help="Filler mask for --graph-rows last (0 = off). A token string found in at least this fraction of "
             "the training examples (prompt + answer) is filler: section names, punctuation, template words. "
             "The scored rows are then compared only on the other tokens' nodes, renormalised, and without "
             "their own position's node or the output node. On toolcall_ctx2 at 0.5 the kept sources hold "
             "~42%% of a decision row's weight, and the distance on them flags a wrong decision (AUC 0.68 / "
             "0.79 for the decision / last-token output row) where the whole rows are near chance.",
    )
    group.add_argument(
        "--graph-filler-variability", type=float, nargs="+", default=[0.0], dest="graph_filler_variability",
        help="Filler mask for --graph-rows last from the teacher's graphs (0 = off; instead of "
             "--graph-filler-frequency). A token string whose share of the teacher's decision row has a "
             "coefficient of variation at or below this across the training cuts' graphs (and is in at least "
             "20%% of them) is filler. Needs no knowledge of the prompt format; 0.8 reproduces the frequency "
             "mask on toolcall_ctx2. Builds every training cut's teacher target before step 1.",
    )
    group.add_argument(
        "--decision-score-threshold", type=float, nargs="+", default=[1.0], dest="decision_score_threshold",
        help="--graph-position scored-tokens: an answer token gets a graph when min(prompt-swap KL of the "
             "teacher, KL of the untrained student to the teacher) exceeds this and the teacher's top token is "
             "the gold one. A problem with no such token keeps its highest-scoring one.",
    )
    group.add_argument(
        "--graph-row-power", type=float, nargs="+", default=[1.0], dest="graph_row_power",
        help="Raise each scored row's shares (over the kept sources) to this power before the distance "
             "(1 = off). 2 is the squared weighting of Meta Circuit Distillation; above 1 the loss follows the "
             "sources a row reads most and ignores the long tail of small edges.",
    )
    group.add_argument(
        "--n-graph-problems", type=int, default=None, dest="n_graph_problems",
        help="The graph term covers this many problems of the KD batch, drawn at random each step, at every "
             "one of their decision tokens (instead of --n-graph-prompts, which draws single tokens).",
    )
    group.add_argument(
        "--track-token-kl", action="store_true", dest="track_token_kl",
        help="Log, every step, the student's KL to the teacher per answer token of the KD batch, split into "
             "decision tokens and the rest (history keys step_token_*).",
    )
    group.add_argument(
        "--graph-source-rows", type=int, nargs="+", default=[0], dest="graph_source_rows",
        help="With --graph-filler-frequency: also score the rows of the K content tokens the teacher's "
             "decision-token row reads most (0 = off), under the same mask and without their own position. "
             "The last-token rows keep half of the loss; the K source rows share the other half. The hop "
             "before the decision: on a two-hop lookup the request tokens' rows read the context entry the "
             "request points at. The teacher's target then holds every row.",
    )
    group.add_argument(
        "--graph-edge-topk", type=int, nargs="+", default=[0], dest="graph_edge_topk",
        help="Keep only each teacher row's k strongest edges (0 = all); teacher and student are "
             "compared on those columns. On svamp_cot rows spread over ~70 sources and the top 10 "
             "hold ~62%% of the mass.",
    )
    group.add_argument(
        "--kd-target", type=str, nargs="+", default=["soft"], choices=list(KD_TARGETS), dest="kd_target",
        help="'soft' (default): KL to the teacher's distribution. 'argmax': cross-entropy on the "
             "teacher's top-1 token at the same --kl-tokens positions (hard teacher labels, no gold), "
             "as in standard_kd. --temperature is ignored under argmax; step_kl_loss holds that loss.",
    )
    group.add_argument(
        "--mcd-weight", type=float, nargs="+", default=[0.0], dest="mcd_weight",
        help="Meta Circuit Distillation baseline (Luo et al., NeurIPS 2026; training/mcd.py): add its "
             "circuit loss with this weight beside KD (0 = off; the reference uses 1e5, ramped over 100 "
             "steps). Replaces the graph term: pass --lambda-graph 0 --n-graph-prompts 0.",
    )
    group.add_argument(
        "--kd-loss", type=str, nargs="+", default=["fkl"], choices=list(KD_LOSSES), dest="kd_loss",
        help="Divergence of the soft KD term: fkl (forward KL, default), rkl (reverse KL: MiniLLM's token "
             "objective; with --on-policy-frac 1 on-policy distillation), jsd (GKD's generalized JSD, "
             "--kd-beta), srkl (DistiLLM's skew reverse KL, --kd-skew).",
    )
    group.add_argument("--kd-beta", type=float, nargs="+", default=[0.5], dest="kd_beta",
                       help="GKD's JSD interpolation beta (--kd-loss jsd).")
    group.add_argument("--kd-skew", type=float, nargs="+", default=[0.1], dest="kd_skew",
                       help="DistiLLM's skew alpha (--kd-loss srkl).")
    group.add_argument(
        "--on-policy-frac", type=float, nargs="+", default=[0.0], dest="on_policy_frac",
        help="Share of steps whose KD sequences are the student's own samples (temperature 1, cut at EOS, "
             "at most --on-policy-max-tokens): GKD's lambda; 1 = on-policy distillation.",
    )
    group.add_argument("--on-policy-max-tokens", type=int, default=8, dest="on_policy_max_tokens")
    group.add_argument(
        "--graph-temperature", type=float, nargs="+", default=[0.0], dest="graph_temperature",
        help="Temperature of the graph term's logit target (0: --temperature).",
    )
    group.add_argument(
        "--mcd-transcoder-steps", type=int, nargs="+", default=[1000], dest="mcd_transcoder_steps",
        help="Optimizer steps (4 sequences each) the MCD transcoders train before the run.",
    )
    group.add_argument(
        "--mcd-top-k", type=int, nargs="+", default=[64], dest="mcd_top_k",
        help="Teacher edges per answer token the MCD loss compares (the reference: 64).",
    )
    group.add_argument(
        "--graph-stop-step", type=int, nargs="+", default=[0], dest="graph_stop_step",
        help="Compute the graph term for optimizer steps 1..N only (0, the default: every step). "
             "The steps after N are plain KD steps.",
    )
    return parser


def config_from_args(args: argparse.Namespace, seed: int, save_dir: str) -> GraphKDConfig:
    """The run config for one seed, from args already collapsed to a sweep point."""
    return GraphKDConfig(
        model=args.model,
        teacher=args.teacher,
        dataset=args.dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        lr_floor=args.lr_floor,
        temperature=args.temperature,
        kl_token_chunk_size=args.kl_token_chunk_size,
        kl_tokens=args.kl_tokens,
        save_dir=save_dir,
        eval_every_n_steps=args.eval_every_n_steps,
        save_every_n_steps=args.save_every_n_steps,
        grad_accum_steps=args.grad_accum_steps,
        max_eval_tokens=args.max_eval_tokens,
        eval_batch_size=args.eval_batch_size,
        eval_datasets=args.eval_datasets,
        test_limit=args.test_limit,
        dtype=args.dtype,
        bos_mode=args.bos_mode,
        resume=args.resume,
        seed=seed,
        lambda_graph=args.lambda_graph,
        lambda_kl=args.lambda_kl,
        kd_target=args.kd_target,
        graph_stop_step=args.graph_stop_step,
        nodes_per_label=args.nodes_per_label,
        graph_loss_type=args.graph_loss_type,
        freeze_attention=args.freeze_attention,
        freeze_rms_norm=args.freeze_rms_norm,
        supergraph_aggregation=args.supergraph_aggregation,
        top_k_logits=args.top_k_logits,
        teacher_graph_batch_size=args.teacher_graph_batch_size,
        student_graph_batch_size=args.student_graph_batch_size,
        n_graph_prompts=args.n_graph_prompts,
        offload_teacher=args.offload_teacher,
        graph_gc=args.graph_gc,
        membership_refresh_every=args.membership_refresh_every,
        keep_checkpoint_every=args.keep_checkpoint_every,
        lambda_graph_final=args.lambda_graph_final,
        graph_verbose=args.graph_verbose,
        track_grad_metrics=args.track_grad_metrics,
        track_flops=args.track_flops,
        grad_metrics_device=args.grad_metrics_device,
        scramble_teacher_graph=args.scramble_teacher_graph,
        pin_student_membership=args.pin_student_membership,
        full_graph_gradient=args.full_graph_gradient,
        full_graph_gradient_replay=args.full_graph_gradient_replay,
        teacher_target_cache_dir=args.teacher_target_cache_dir,
        graph_grad_cap=args.graph_grad_cap,
        graph_share_floor=args.graph_share_floor,
        graph_position=args.graph_position,
        graph_rows=args.graph_rows,
        graph_edge_topk=args.graph_edge_topk,
        graph_filler_frequency=args.graph_filler_frequency,
        graph_filler_variability=args.graph_filler_variability,
        decision_score_threshold=args.decision_score_threshold,
        track_token_kl=args.track_token_kl,
        graph_row_power=args.graph_row_power,
        n_graph_problems=args.n_graph_problems,
        graph_source_rows=args.graph_source_rows,
        graph_restrict_rows=args.graph_restrict_rows,
        graph_row_targets=args.graph_row_targets,
        graph_row_sample=args.graph_row_sample,
        graph_row_anchor=args.graph_row_anchor,
        graph_replay_rows=args.graph_replay_rows,
        graph_replay_shared=args.graph_replay_shared,
        student_first_pass_batch_size=args.student_first_pass_batch_size,
        decision_name_tokens=args.decision_name_tokens,
        graph_position_bands=args.graph_position_bands,
        output_node_positions=args.output_node_positions,
        mcd_weight=args.mcd_weight,
        kd_loss=args.kd_loss,
        kd_beta=args.kd_beta,
        kd_skew=args.kd_skew,
        on_policy_frac=args.on_policy_frac,
        on_policy_max_tokens=args.on_policy_max_tokens,
        graph_temperature=args.graph_temperature,
        mcd_transcoder_steps=args.mcd_transcoder_steps,
        mcd_top_k=args.mcd_top_k,
    )


def main() -> None:
    args = build_parser().parse_args()
    train_data, test_data = load_data(args.dataset, test_limit=args.test_limit)
    print(f"Train: {len(train_data)} | Test: {len(test_data)}")
    save_dir = os.path.join(DIR_ROOT, args.save_dir)

    def build(seed: int, shared: Dict[str, Any]):
        subset_seed = seed if args.train_subset_seed is None else args.train_subset_seed
        run_train = subset_train_data(train_data, args.train_limit, subset_seed)
        if args.train_limit:
            print(f"Training subset: {len(run_train)} of {len(train_data)} prompts (subset seed {subset_seed})")
        cfg = config_from_args(args, seed, save_dir)
        cfg.train_limit = args.train_limit
        cfg.train_subset_seed = subset_seed if args.train_limit else None
        return GraphKDTrainer(cfg, run_train, test_data, shared=shared)

    for point in sweep_apply(args):
        set_bos_mode(args.bos_mode)
        if point:
            print()
            print("=== sweep point: " + point + " ===")
        run_seeds(args.seeds, args.resume, build, save_dir=save_dir, steps=args.steps,
                  redo=args.redo_seeds)


if __name__ == "__main__":
    main()

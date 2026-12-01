"""KL + graph distillation — supernodes built automatically (arg-token nodes + DLA node)."""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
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
    split_final_answer,
    tokenize_prompt_answer,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_loss.hf_adapter import HFLlamaGraphAdapter
from graph_loss.utils import normalize_node_labels
from graph_loss.graph import set_share_floor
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
    kd_position_mask,
    kl_position_mask,
    first_answer_token_accuracy,
    kl_loss,
    argmax_kd_loss,
    KD_TARGETS,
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
    """One (prompt + answer[:k], answer[k:]) pair per answer token k; see GraphKDTrainer._answer_token_graph_inputs."""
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


def decision_token_cuts(tok, prompts: List[str], responses: List[Any]) -> tuple[List[str], List[str], List[int]]:
    """Tool calls (answer_type "call"): answer_token_cuts restricted to the tokens that carry a choice.

    Those are every token of the tool name (before the token holding "(") and the
    first non-space token after each ":" (an argument value); the parameter names
    and punctuation in between are copied from the listed signature. Returns
    (prompts, answers, ks), ks the answer-token index of each cut. A cut whose
    prefix does not re-tokenise to the gold tokens before it is dropped, as in
    answer_token_cuts.
    """
    bos = tok.bos_token or ""
    out_p, out_a, out_k = [], [], []
    for p, r in zip(prompts, responses):
        add = not (bos and p.startswith(bos))
        p_ids = tok(p, add_special_tokens=add)["input_ids"]
        a_ids = tok(str(r), add_special_tokens=False)["input_ids"]
        ks, in_name, after_colon = [], True, False
        for k, piece in enumerate(tok.decode([t]) for t in a_ids):
            if in_name and "(" not in piece:
                ks.append(k)
                continue
            in_name = False
            if after_colon and piece.strip():
                ks.append(k)
                after_colon = False
            if piece.rstrip().endswith(":"):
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
    teacher_prop_neurons_per_layer: float = 0.003
    student_prop_neurons_per_layer: float = 0.01
    nodes_per_label: int = 10
    graph_loss_type: str = "jsd"
    freeze_attention: bool = False
    freeze_rms_norm: bool = False
    constant_node_weighting: bool = False
    supergraph_aggregation: str = "normalised"
    token_source_columns: bool = False
    token_path_rows: str = "weighted"
    token_path_micro_batch: int = 4
    token_path_micro_tokens: Optional[int] = 1024
    token_path_top_tokens: int = 0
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
    track_flops: bool = False
    scramble_teacher_graph: bool = False
    graph_node_labels: List[str] = field(default_factory=list)
    anova_range_radius: int = 0
    mlp_cache_batch_size: int = 32
    # Rebuild the student's MLP-input cache from its current weights every N steps
    # (0: built once from the untrained student). The ANOVA labels of the student's
    # neurons are scored on these cached residual inputs, which go stale as it trains.
    student_mlp_cache_refresh: int = 0
    # Fix each prompt's student supernode membership on a frozen copy of the untrained
    # student (labelled on its MLP-input cache) and reuse it at every later visit.
    pin_student_membership: bool = False
    # Differentiate through the edge attribution (create_graph=True); see GraphAuxConfig.
    full_graph_gradient: bool = False
    full_graph_gradient_replay: bool = False
    anova_neuron_chunk: int | None = None
    # Performance only; neither changes any number a run produces.
    anova_cache_device: str = "auto"
    teacher_target_cache_dir: str | None = "cache/teacher_targets"
    # Which loss may move the BOS token's embedding row; see --bos-embedding.
    bos_embedding: str = "train"
    # Remove the KD direction from the graph gradient; see --graph-grad-projection.
    graph_grad_projection: str = "none"
    # Cap |g_graph| at this multiple of |g_KD| each step (0: off); see --graph-grad-cap.
    graph_grad_cap: float = 0.0
    # Floor on the normalised aggregation's per-neuron share denominators; see --graph-share-floor.
    graph_share_floor: float = 0.0
    # Under --bos-mode legacy: the fraction of each KD batch given a leading BOS.
    kd_bos_fraction: float = 0.0
    # The first N optimizer steps train on the graph term alone (KD gets no
    # backward); see --graph-warmup-steps.
    graph_warmup_steps: int = 0
    # 'soft': KL to the teacher's distribution. 'argmax': cross-entropy on the
    # teacher's top-1 token at the same positions (hard teacher labels, no gold),
    # the standard_kd --kd-target option; step_kl_loss then holds that loss.
    kd_target: str = "soft"
    # The graph term is computed for optimizer steps 1..N only and skipped after
    # (0: every step). With --graph-warmup-steps N this is a graph phase followed
    # by a KD phase; the skipped steps cost what a plain KD step costs.
    graph_stop_step: int = 0
    # Where the graph term attributes from; see --graph-position.
    graph_position: str = "prompt-end"
    # Rows the graph loss scores and teacher edges kept per row; see --graph-rows.
    graph_rows: str = "all"
    graph_edge_topk: int = 0
    # Attribute only the neurons whose rows graph_rows scores. Same loss, a
    # fraction of the backward passes; what makes ~100 neurons per node affordable.
    graph_restrict_rows: bool = False
    # How candidate neurons are pre-selected and how they are grouped into
    # supernodes; see --graph-neuron-selection / --graph-supernode-type.
    graph_neuron_selection: str = "norm"
    graph_supernode_type: str = "arg"
    graph_position_bands: int = 1


BOS_EMBEDDING_MODES = ("train", "freeze", "graph-only")
GRAPH_POSITIONS = ("prompt-end", "final-answer", "operator", "answer-tokens", "decision-tokens")
GRAPH_GRAD_PROJECTIONS = ("none", "orthogonal")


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
        # 'tokens' asks for the token-embedding source columns and is not an ANOVA
        # category; with no real category left there is no ANOVA and no MLP-input
        # cache to build. Done here as well as in main() so a config built directly
        # (a notebook) behaves the same.
        config.graph_node_labels, tokens_label = normalize_node_labels(config.graph_node_labels)
        config.token_source_columns = config.token_source_columns or tokens_label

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

        student_mlp_cache: dict | None = None
        teacher_mlp_cache: dict | None = None
        if config.graph_node_labels:
            # Built from the untrained student and the teacher, so seed-independent:
            # under run_seeds they are built for the first seed and reused.
            if shared is not None and "mlp_caches" in shared:
                print("MLP-input caches reused from the previous seed.")
                student_mlp_cache, teacher_mlp_cache = shared["mlp_caches"]
                if student_mlp_cache is None:  # --student-mlp-cache-refresh: never kept across seeds
                    from graph_loss.precompute_mlp_inputs import build_mlp_input_cache as _build_mlp_cache
                    student_mlp_cache = _build_mlp_cache(
                        self.student_adapter, f"{config.dataset}_live", config.model,
                        data_dict=train_data, batch_size=config.mlp_cache_batch_size, refresh=True,
                        cache_device=_anova_cache_devices(config.anova_cache_device)[0],
                    )
            else:
                from graph_loss.precompute_mlp_inputs import build_mlp_input_cache as _build_mlp_cache
                student_dev, teacher_dev = _anova_cache_devices(config.anova_cache_device)
                student_mlp_cache = _build_mlp_cache(
                    self.student_adapter, config.dataset, config.model,
                    data_dict=train_data, batch_size=config.mlp_cache_batch_size,
                    cache_device=student_dev,
                )
                teacher_mlp_cache = _build_mlp_cache(
                    self.teacher_adapter, config.dataset, config.teacher,
                    data_dict=train_data, batch_size=config.mlp_cache_batch_size,
                    cache_device=teacher_dev,
                )
                print(
                    f"MLP-input caches: student {_cache_gb(student_mlp_cache):.2f} GB on {student_dev}, "
                    f"teacher {_cache_gb(teacher_mlp_cache):.2f} GB on {teacher_dev}"
                )
                if shared is not None:
                    # A refreshed student cache replaces this one mid-run; keeping it for the
                    # next seed would hold a second copy on the GPU (OOM on a 24 GB card).
                    shared["mlp_caches"] = (
                        None if config.student_mlp_cache_refresh else student_mlp_cache, teacher_mlp_cache)
            self._mlp_cache_data = train_data
        membership_adapter = None
        membership_cache: dict | None = None
        if config.pin_student_membership:
            if not (config.graph_node_labels or config.graph_supernode_type == "position") \
                    or config.student_mlp_cache_refresh:
                raise ValueError("--pin-student-membership needs --graph-node-labels or --graph-supernode-type "
                                 "position, and no --student-mlp-cache-refresh")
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
        self.graph_config = GraphAuxConfig(
            lambda_graph=config.lambda_graph,
            graph_dtype=torch.bfloat16,
            teacher_prop_neurons_per_layer=config.teacher_prop_neurons_per_layer,
            student_prop_neurons_per_layer=config.student_prop_neurons_per_layer,
            top_k_logits=config.top_k_logits,
            temperature=config.temperature,
            teacher_graph_batch_size=config.teacher_graph_batch_size,
            student_graph_batch_size=config.student_graph_batch_size,
            student_nodes_per_label=config.nodes_per_label,
            teacher_nodes_per_label=config.nodes_per_label,
            graph_loss_type=config.graph_loss_type,
            freeze_attention=config.freeze_attention,
            freeze_rms_norm=config.freeze_rms_norm,
            constant_node_weighting=config.constant_node_weighting,
            supergraph_aggregation=config.supergraph_aggregation,
            token_source_columns=config.token_source_columns,
            token_path_rows=config.token_path_rows,
            token_path_micro_batch=config.token_path_micro_batch,
            token_path_micro_tokens=config.token_path_micro_tokens,
            token_path_top_tokens=config.token_path_top_tokens,
            verbose=config.graph_verbose,
            mlp_input_cache=student_mlp_cache,
            teacher_mlp_input_cache=teacher_mlp_cache,
            graph_node_labels=config.graph_node_labels if config.graph_node_labels else None,
            student_anova_range_radius=config.anova_range_radius,
            anova_neuron_chunk=config.anova_neuron_chunk,
            dataset_name=config.dataset,
            scramble_teacher_graph=config.scramble_teacher_graph,
            scramble_seed=config.seed,
            graph_rows=config.graph_rows,
            graph_edge_topk=config.graph_edge_topk,
            restrict_target_rows=config.graph_restrict_rows,
            neuron_selection=config.graph_neuron_selection,
            supernode_type=config.graph_supernode_type,
            position_bands=config.graph_position_bands,
            membership_adapter=membership_adapter,
            membership_mlp_cache=student_mlp_cache if membership_adapter is not None else None,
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
        if config.supergraph_aggregation == "token-path":
            # token-path targets are a forward and a backward, cheaper to recompute
            # than to round-trip through a growing .pt on Drive.
            cache_dir = None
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

        # The BOS row of the (tied) embedding. Under --bos-mode legacy the KD term
        # never sees BOS as an input, so this row is the one parameter only the graph
        # term reaches through the forward; --bos-embedding tests whether that is
        # where the graph term's effect lives. The row is logged every step either way.
        if config.bos_embedding not in BOS_EMBEDDING_MODES:
            raise ValueError(f"bos_embedding must be one of {BOS_EMBEDDING_MODES}, got {config.bos_embedding!r}")
        self._bos_id = self.tokenizer.bos_token_id
        if self._bos_id is None:
            # Qwen has no BOS token. The per-step BOS-row log then follows the EOS
            # row instead (a diagnostic only); options that act on BOS cannot run.
            if config.bos_embedding != "train":
                raise RuntimeError("tokenizer has no BOS token; --bos-embedding freeze / graph-only need one")
            self._bos_id = self.tokenizer.eos_token_id
        self._bos_row0 = self._bos_weight()[self._bos_id].detach().clone()
        if config.graph_grad_projection not in GRAPH_GRAD_PROJECTIONS:
            raise ValueError(f"graph_grad_projection must be one of {GRAPH_GRAD_PROJECTIONS}, "
                             f"got {config.graph_grad_projection!r}")
        if config.graph_grad_projection != "none":
            # The snapshot taken before the graph backward must be this step's KD
            # gradient alone; with accumulation it would also hold earlier micro-steps'
            # graph gradients. graph-only rewrites the same .grad from its own snapshot.
            if config.grad_accum_steps != 1:
                raise ValueError("--graph-grad-projection needs --grad-accum-steps 1")
            if config.bos_embedding == "graph-only":
                raise ValueError("--graph-grad-projection cannot be combined with --bos-embedding graph-only")
        if config.graph_grad_cap < 0:
            raise ValueError(f"graph_grad_cap must be >= 0, got {config.graph_grad_cap}")
        if config.graph_grad_cap > 0:
            # Same snapshot requirement as the projection; one rewrite of .grad per step.
            if config.grad_accum_steps != 1:
                raise ValueError("--graph-grad-cap needs --grad-accum-steps 1")
            if config.bos_embedding == "graph-only" or config.graph_grad_projection != "none":
                raise ValueError("--graph-grad-cap cannot be combined with --bos-embedding graph-only "
                                 "or --graph-grad-projection")
            if config.graph_warmup_steps > 0:
                raise ValueError("--graph-grad-cap is relative to |g_KD|, which is zero during "
                                 "--graph-warmup-steps")
        if not 0.0 <= config.kd_bos_fraction <= 1.0:
            raise ValueError(f"kd_bos_fraction must be in [0, 1], got {config.kd_bos_fraction}")
        if config.kd_bos_fraction > 0.0 and config.bos_mode != "legacy":
            raise ValueError("--kd-bos-fraction only applies under --bos-mode legacy "
                             "(under on every KD row already leads with BOS)")
        if config.graph_position not in GRAPH_POSITIONS:
            raise ValueError(f"graph_position must be one of {GRAPH_POSITIONS}, got {config.graph_position!r}")
        if config.graph_stop_step < 0:
            raise ValueError(f"graph_stop_step must be >= 0, got {config.graph_stop_step}")
        if config.kd_target not in KD_TARGETS:
            raise ValueError(f"kd_target must be one of {KD_TARGETS}, got {config.kd_target!r}")
        if config.graph_warmup_steps < 0:
            raise ValueError(f"graph_warmup_steps must be >= 0, got {config.graph_warmup_steps}")
        if config.graph_warmup_steps > 0 and config.graph_grad_projection != "none":
            # Projection divides by |g_KD|^2, which is zero during the graph-only phase.
            raise ValueError("--graph-warmup-steps cannot be combined with --graph-grad-projection")

        self.history: Dict[str, List] = defaultdict(list)
        self._cap_scale = 1.0
        self._train_step = 0
        self._last_save_step = 0
        if config.resume:
            step, history, _ = resume_training_state(self.model, self.optimizer, config.save_dir)
            self.history = defaultdict(list, history)
            self._train_step = step
            self._last_save_step = step

    def _autocast(self):
        """bf16 autocast for the student forward; it holds fp32 master weights."""
        return student_autocast()

    def _bos_weight(self) -> torch.nn.Parameter:
        """The input-embedding matrix; on Llama-3.2 it is also the lm_head (tied)."""
        return self.model.get_input_embeddings().weight

    def _mix_bos_into_kd_batch(self, input_ids, attention_mask, response_mask, frac: float):
        """--kd-bos-fraction: prepend BOS to the last round(frac * B) rows of a legacy KD batch.

        Rows are right-padded, so a BOS row shifts one to the right and the batch grows
        one column. Returns the new (input_ids, attention_mask, response_mask) and a
        [B] bool of the rows that now lead with BOS. The data order is already
        shuffled, so taking the last rows is a random subset.
        """
        B, L = input_ids.shape
        k = int(round(frac * B))
        bos_rows = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        if k == 0:
            return input_ids, attention_mask, response_mask, bos_rows
        bos_rows[B - k:] = True
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        ids = torch.full((B, L + 1), int(pad), dtype=input_ids.dtype, device=input_ids.device)
        att = torch.zeros((B, L + 1), dtype=attention_mask.dtype, device=attention_mask.device)
        resp = torch.zeros((B, L + 1), dtype=response_mask.dtype, device=response_mask.device)
        keep = ~bos_rows
        ids[keep, :L] = input_ids[keep]
        att[keep, :L] = attention_mask[keep]
        resp[keep, :L] = response_mask[keep]
        ids[bos_rows, 0] = self._bos_id
        ids[bos_rows, 1:] = input_ids[bos_rows]
        att[bos_rows, 0] = 1
        att[bos_rows, 1:] = attention_mask[bos_rows]
        resp[bos_rows, 1:] = response_mask[bos_rows]
        return ids, att, resp, bos_rows

    def _project_graph_grad_off_kd(self, kd_grads: Dict[str, Optional[torch.Tensor]]) -> tuple[float, float]:
        """--graph-grad-projection orthogonal: g <- g_KD + (g_graph - c * g_KD).

        ``kd_grads`` is .grad before the graph backward (host copies), so the graph
        gradient is the delta. c = <g_graph, g_KD> / |g_KD|^2 over the whole model
        (one scalar, fp32), i.e. the graph term keeps only what is orthogonal to the
        KD gradient of this step. Returns (cos before, |g_graph| after projection).
        """
        params = [(n, p) for n, p in self.model.named_parameters() if p.grad is not None]
        dot = kd_sq = gr_sq = 0.0
        for n, p in params:
            kd = kd_grads.get(n)
            kd = torch.zeros_like(p.grad, dtype=torch.float32) if kd is None else kd.to(p.grad.device).float()
            g = p.grad.float() - kd
            dot += float((g * kd).sum())
            kd_sq += float((kd * kd).sum())
            gr_sq += float((g * g).sum())
        if kd_sq == 0.0 or gr_sq == 0.0:
            return 0.0, gr_sq ** 0.5
        c = dot / kd_sq
        cos = dot / (kd_sq ** 0.5 * gr_sq ** 0.5)
        with torch.no_grad():
            for n, p in params:
                kd = kd_grads.get(n)
                if kd is None:
                    continue
                kd = kd.to(p.grad.device).float()
                # g_KD + g_graph - c * g_KD, written back once (one rounding).
                p.grad.copy_(p.grad.float() - c * kd)
        # |g_graph - c g_KD|^2 = |g_graph|^2 - dot^2 / |g_KD|^2
        return cos, max(gr_sq - dot * dot / kd_sq, 0.0) ** 0.5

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

    def _keep_graph_grad_on_bos_row_only(self, kd_grads: Dict[str, Optional[torch.Tensor]]) -> None:
        """--bos-embedding graph-only: drop the graph gradient everywhere but the BOS row.

        ``kd_grads`` is .grad as it stood before the graph backward. Every parameter
        is put back to it exactly (a copy, so nothing is rounded), except the BOS
        row of the embedding, which keeps KD + graph as accumulated.
        """
        emb = self._bos_weight()
        for n, p in self.model.named_parameters():
            if n not in kd_grads:
                continue
            before = kd_grads[n]
            if p is emb:
                if p.grad is None:
                    continue
                row = p.grad[self._bos_id].clone()
                if before is None:
                    p.grad.zero_()
                else:
                    p.grad.copy_(before)
                p.grad[self._bos_id] = row
            elif before is None:
                p.grad = None
            elif p.grad is not None:
                p.grad.copy_(before)

    def _rebuild_teacher_target(self, prompt: str, answer: Any) -> dict:
        """One prompt's teacher target with the current code (TeacherTargetCache.validate)."""
        supergraph, logit_ids, dla_logits = _compute_teacher_target(
            prompt, answer, self.teacher_adapter, self.graph_config, _DEVICE,
        )
        return _teacher_target_entry(supergraph, logit_ids, dla_logits, answer=answer)

    @staticmethod
    def _final_answer_graph_inputs(prompts: List[str], responses: List[Any]) -> tuple[List[str], List[str]]:
        """--graph-position final-answer: (prompt + response before the final number, number)."""
        out_p, out_a = [], []
        for p, r in zip(prompts, responses):
            prefix, number = split_final_answer(str(r))
            out_p.append(p + prefix)
            out_a.append(number)
        return out_p, out_a

    def _graph_inputs(self, batch, seq_ids, seq_mask, micro_step: int) -> tuple[List[str], List[Any]]:
        """The (prompt, answer) pairs the graph term attributes this micro-step:
        rewritten for --graph-position, then subsampled to --n-graph-prompts."""
        cfg = self.config
        prompts: List[str] = batch["prompts"]
        answers = batch["answers"]
        if self._train_step == 0 and micro_step == 0:
            self._check_sequence_consistency(batch, seq_ids, seq_mask)
        if cfg.graph_position == "final-answer":
            # The graph is built on prompt + response up to the final answer
            # number and attributes the prediction of that number; the KD term
            # still scores the whole response.
            prompts, answers = self._final_answer_graph_inputs(prompts, answers)
            if self._train_step == 0 and micro_step == 0:
                self._check_final_answer_position(batch, seq_ids, seq_mask, prompts[0], answers[0])
        elif cfg.graph_position == "answer-tokens":
            # One graph per token of the answer, each built on the prompt plus the
            # gold answer tokens before it; the graph losses are averaged.
            prompts, answers = self._answer_token_graph_inputs(prompts, answers)
        elif cfg.graph_position == "decision-tokens":
            # Tool calls: one graph per tool-name token and per argument value's
            # first token (decision_token_cuts); --n-graph-prompts subsamples the cuts.
            prompts, answers, _ = decision_token_cuts(self.tokenizer, prompts, answers)
        elif cfg.graph_position == "operator":
            # The graph attributes the first operator of the gold equation
            # (where the operation is chosen); the KD term scores the whole response.
            prompts, answers = self._operator_graph_inputs(prompts, answers)
        if cfg.n_graph_prompts is not None and cfg.n_graph_prompts < len(prompts):
            sel = random.sample(range(len(prompts)), cfg.n_graph_prompts)
            prompts = [prompts[i] for i in sel]
            answers = [answers[i] for i in sel]
        return prompts, answers

    def _answer_token_graph_inputs(self, prompts: List[str], responses: List[Any]) -> tuple[List[str], List[str]]:
        """--graph-position answer-tokens: one (prompt + answer[:k], answer token k) pair per answer token.

        Qwen and Gemma write a number one digit per token, so a single graph at the
        prompt end explains only the leading digit, while the errors that survive
        KD on mix3 are in the tens digit. Each cut is kept only if the prefix text
        re-tokenises to exactly the gold tokens before it (otherwise the graph
        would be built on a sequence the KD row never contains). For a model whose
        answer is one token (Llama-3 on 0-999) this is the prompt-end graph.
        """
        return answer_token_cuts(self.tokenizer, prompts, responses)

    @staticmethod
    def _operator_graph_inputs(prompts: List[str], responses: List[Any]) -> tuple[List[str], List[str]]:
        """--graph-position operator: (prompt + response before its first operator, " <op>").

        On svamp_eq the response is "<expression> = N"; the operator token is
        where the model chooses the operation, the one position whose graph
        gradient pointed at the student's fix on fresh problems (2026-11-17).
        In Llama-3 tokenisation " +" is one token, so the prefix drops the space.
        A response with no operator after its first character keeps the
        prompt-end graph.
        """
        out_p, out_a = [], []
        for p, r in zip(prompts, responses):
            r = str(r)
            i = next((k for k, ch in enumerate(r) if ch in "+-*/" and k > 0), None)
            if i is None:
                out_p.append(p)
                out_a.append(r)
                continue
            prefix = r[:i].rstrip(" ")
            out_p.append(p + prefix)
            out_a.append(r[len(prefix): i + 1])
        return out_p, out_a

    def _check_final_answer_position(self, batch, input_ids, attention_mask, graph_prompt: str, number: str) -> None:
        """Once per run: the graph's sequence must be the KD row cut at the final answer.

        The adapter tokenises ``prompt + prefix`` on its own; that must give exactly
        the KD row's tokens up to the final-answer position, and the KD row's next
        token must be the answer number's first token. Otherwise the graph would
        attribute a position the KD sequence never has (a token merged across the
        cut, a missing space), silently.
        """
        n = int(attention_mask[0].sum())
        row = input_ids[0][:n].tolist()
        g_ids = self.student_adapter.ensure_tokenized(graph_prompt).tolist()
        num_ids = self.tokenizer(number, add_special_tokens=False)["input_ids"]
        k = len(g_ids)
        if row[:k] != g_ids or row[k:k + len(num_ids)] != num_ids:
            raise RuntimeError(
                "--graph-position final-answer: the graph prefix does not cut the KD row at the "
                f"final answer.\n  KD row tail: {row[max(0, k - 6):k + 4]}\n  graph tail:  {g_ids[-6:]} "
                f"then answer {num_ids}")
        print(f"  final-answer check passed: graph on {k} of {n} tokens, attributing the prediction of "
              f"{self.tokenizer.decode(num_ids)!r} (KD scores the whole response)")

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

    def _maybe_refresh_student_mlp_cache(self) -> None:
        """--student-mlp-cache-refresh: re-capture the student's MLP inputs from its current weights."""
        n = self.config.student_mlp_cache_refresh
        if not n or self._train_step % n or self.graph_config.mlp_input_cache is None:
            return
        from graph_loss.precompute_mlp_inputs import build_mlp_input_cache
        t0 = time.perf_counter()
        self.graph_config.mlp_input_cache = None
        gc.collect()
        torch.cuda.empty_cache()
        self.graph_config.mlp_input_cache = build_mlp_input_cache(
            self.student_adapter, f"{self.config.dataset}_live", self.config.model,
            data_dict=self._mlp_cache_data, batch_size=self.config.mlp_cache_batch_size, refresh=True,
            cache_device=_anova_cache_devices(self.config.anova_cache_device)[0],
        )
        print(f"  step {self._train_step} | student MLP-input cache rebuilt in {time.perf_counter() - t0:.0f}s")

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
        accum_flops = 0
        accum_time_teacher = 0.0
        accum_time_student = 0.0
        accum_cache_hits = 0.0
        accum_graph_prompts = 0.0
        accum_bos_kl_gnorm = 0.0
        accum_bos_graph_gnorm = 0.0
        micro_step = 0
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
            # The sequence check compares the KD row against the shared tokeniser, so
            # it gets the batch as built, before any BOS rows are mixed in.
            seq_ids, seq_mask = input_ids, attention_mask
            bos_rows = None
            if cfg.kd_bos_fraction > 0.0:
                input_ids, attention_mask, response_mask, bos_rows = self._mix_bos_into_kd_batch(
                    input_ids, attention_mask, response_mask, cfg.kd_bos_fraction)
            kd_mask = kl_position_mask(
                attention_mask, response_mask, cfg.kl_tokens,
                input_ids=input_ids, bos_token_id=self.tokenizer.bos_token_id)
            if bos_rows is not None and bos_rows.any():
                # The BOS position predicts the first prompt token, which no no-BOS row
                # scores. Dropping it keeps the scored tokens identical at every
                # fraction: only what those positions condition on changes.
                kd_mask[bos_rows, 0] = False

            # With grad_accum == 1 the optimizer has just zeroed .grad, so the
            # gradient after kl.backward() *is* this step's KL gradient and no
            # snapshot is needed. With accumulation it is not, so record the
            # carried-over gradient and subtract it back out below.
            grads_at_start = None
            if cfg.track_grad_metrics and grad_accum > 1:
                grads_at_start = {
                    n: p.grad.detach().to("cpu", copy=True)
                    for n, p in self.model.named_parameters() if p.grad is not None
                }

            # ── Graph inputs (chosen before the KD forward) ──────────────────
            # Nothing in the KD forward/backward draws from `random`, so choosing
            # here gives the same prompts as choosing after it. It lets
            # --offload-teacher build the teacher's graph targets while the teacher
            # is on the GPU and no student gradient exists yet.
            prompts, answers = self._graph_inputs(batch, seq_ids, seq_mask, micro_step)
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
                with self._autocast():
                    student_logits = self.model(input_ids, attention_mask=attention_mask).logits
                self._last_tf_acc = first_answer_token_accuracy(
                    student_logits.detach(), input_ids, response_mask)

                with torch.no_grad():
                    teacher_logits = self.teacher(input_ids, attention_mask=attention_mask).logits
                # --offload-teacher: done with the teacher for this step.
                self._teacher_to("cpu")

                if cfg.kd_target == "argmax":
                    kl = argmax_kd_loss(
                        student_logits, teacher_logits, kd_mask, cfg.kl_token_chunk_size,
                    ) / grad_accum
                else:
                    kl = kl_loss(
                        student_logits, teacher_logits, kd_mask,
                        cfg.temperature, cfg.kl_token_chunk_size,
                    ) / grad_accum

                kl_finite = torch.isfinite(kl)
                # ``kl`` stays unscaled so step_kl_loss is comparable across
                # --lambda-kl settings; only the backward carries the weight, and
                # lambda_kl == 1.0 takes the original path unchanged.
                # --graph-warmup-steps: KD is computed and logged but gets no
                # backward until the graph-only phase is over.
                kd_active = self._train_step >= cfg.graph_warmup_steps
                if kl_finite and cfg.lambda_kl != 0.0 and kd_active:
                    (kl if cfg.lambda_kl == 1.0 else kl * cfg.lambda_kl).backward()
                # The graph term below builds a double-backward graph over the
                # student; the two B x L x V logit tensors (3.6 GB each in bf16 at
                # a 444-token context) are done and must not sit next to it.
                del student_logits, teacher_logits

            # ── Graph loss ────────────────────────────────────────────────────
            if cfg.track_grad_metrics:
                # Held on the host: an fp32 copy of every gradient is 4.9 GB on
                # the 1B student, and it would otherwise sit on the GPU through
                # the graph term, whose double-backward graph is the run's peak.
                # Two transfers of that size cost ~2 s against a ~40 s step.
                grads_before = {
                    n: p.grad.detach().to("cpu", copy=True) if p.grad is not None else None
                    for n, p in self.model.named_parameters()
                }
            # graph-only: an on-device copy of the KD gradient, restored after the
            # graph backward everywhere except the BOS row (~2.5 GB in bf16).
            kd_grads = None
            if cfg.bos_embedding == "graph-only":
                kd_grads = {
                    n: p.grad.detach().clone() if p.grad is not None else None
                    for n, p in self.model.named_parameters()
                }
            # Projection: a host copy of the KD gradient (~2.5 GB in bf16); the graph
            # backward is the run's memory peak, so it stays off the GPU.
            proj_kd_grads = None
            if cfg.graph_grad_projection != "none" or cfg.graph_grad_cap > 0:
                proj_kd_grads = {
                    n: p.grad.detach().to("cpu", copy=True) if p.grad is not None else None
                    for n, p in self.model.named_parameters()
                }
            # Embedding-row gradient before the graph backward, for the BOS-row share.
            emb = self._bos_weight()
            bos_g_before = (emb.grad[self._bos_id].detach().float().clone()
                            if emb.grad is not None else torch.zeros_like(self._bos_row0, dtype=torch.float32))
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
            bos_g_after = (emb.grad[self._bos_id].detach().float()
                           if emb.grad is not None else torch.zeros_like(bos_g_before))
            accum_bos_kl_gnorm += float(bos_g_before.norm())
            accum_bos_graph_gnorm += float((bos_g_after - bos_g_before).norm())
            del bos_g_before, bos_g_after
            if kd_grads is not None:
                self._keep_graph_grad_on_bos_row_only(kd_grads)
                del kd_grads
            graph_val = float(graph_loss_tensor.item())
            # Supernode alignment counts are the cheapest early warning that the
            # target has quietly degraded. arg:<token> labels collide whenever a
            # prompt repeats a digit ("51+12=" has two '1's) and s_label_to_sid
            # keeps only the last, and any teacher/student label mismatch shrinks
            # the loss to the intersection -- both silently.
            accum_aligned += float(graph_metrics.get("aligned_teacher_supernodes", 0.0))
            accum_teacher_sn += float(graph_metrics.get("teacher_supernodes", 0.0))
            accum_graph_real += float(graph_metrics.get("edge_loss_real_target", 0.0))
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
            # gradient and compare with every other run; the projection's own
            # numbers are logged as step_proj_*.
            if proj_kd_grads is not None:
                if cfg.graph_grad_cap > 0:
                    # Logged as step_graph_cap_scale; step_grad_ratio above stays the raw ratio.
                    self._cap_scale = self._cap_graph_grad(proj_kd_grads, cfg.graph_grad_cap)
                else:
                    self._proj_cos, self._proj_gnorm = self._project_graph_grad_off_kd(proj_kd_grads)
                del proj_kd_grads

            micro_step += 1

            if not kl_finite:
                if micro_step % grad_accum == 0:
                    self.optimizer.zero_grad()
                continue

            accum_kl += float(kl.item())
            accum_graph += graph_val
            accum_flops += flop_counter.flops

            if micro_step % grad_accum == 0:
                # The graph loss is backpropagated inside backward_batch_graph_loss
                # with no finiteness check of its own, so guard here: a single
                # non-finite gradient would otherwise poison the Adam moment
                # estimates permanently. clip_grad_norm_ turns an infinite total
                # norm into NaN grads, but those are discarded by the zero_grad
                # below when the step is skipped.
                emb = self._bos_weight()
                if cfg.bos_embedding == "freeze" and emb.grad is not None:
                    # Out of the clip norm too, so the rest of the update is what an
                    # unfrozen run would take.
                    emb.grad[self._bos_id] = 0
                total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), _GRAD_CLIP)
                accum_clip = float(total_norm)
                bos_row_before = emb[self._bos_id].detach().float().clone()
                if torch.isfinite(total_norm):
                    canary = ParamChangeCanary(self.model) if self._train_step == 0 else None
                    self._last_lr = apply_lr_schedule(
                        self.optimizer, self._train_step + 1, cfg.steps, cfg.learning_rate,
                        cfg.warmup_steps, cfg.lr_floor)
                    self._step_tracker.snapshot(self.model)
                    self.optimizer.step()
                    if cfg.bos_embedding == "freeze":
                        # A zero gradient still leaves AdamW's decoupled weight decay
                        # (and any momentum), so put the row back exactly.
                        with torch.no_grad():
                            emb[self._bos_id] = self._bos_row0
                    accum_dtheta, accum_dtheta_rel = self._step_tracker.delta(self.model)
                    if canary is not None:
                        log_first_step_canary(canary.report(self.model), self.history)
                else:
                    print(
                        f"  step {self._train_step + 1} | WARN: non-finite grad norm "
                        f"({total_norm.item()}); skipping optimizer step"
                    )
                # Did the BOS row move this step, and how far is it from where it
                # started? In bf16 an Adam step below half a ULP is dropped, so
                # changed_frac says whether the row can move at this lr at all.
                bos_row_after = emb[self._bos_id].detach().float()
                row0 = self._bos_row0.float()
                bos_update_rel = float((bos_row_after - bos_row_before).norm() / bos_row_before.norm().clamp_min(1e-12))
                bos_changed = float((bos_row_after != bos_row_before).float().mean())
                bos_drift_rel = float((bos_row_after - row0).norm() / row0.norm().clamp_min(1e-12))
                self.history["step_bos_row_update_rel"].append(bos_update_rel)
                self.history["step_bos_row_changed_frac"].append(bos_changed)
                self.history["step_bos_row_drift_rel"].append(bos_drift_rel)
                self.history["step_bos_row_kl_gnorm"].append(accum_bos_kl_gnorm)
                self.history["step_bos_row_graph_gnorm"].append(accum_bos_graph_gnorm)
                bos_str = (f" | BOS row: |g_KL|={accum_bos_kl_gnorm:.2e} |g_graph|={accum_bos_graph_gnorm:.2e}"
                           f" moved={bos_changed:.2f} drift={bos_drift_rel:.2e}")
                if cfg.graph_grad_cap > 0:
                    self.history["step_graph_cap_scale"].append(self._cap_scale)
                    bos_str += f" | cap scale={self._cap_scale:.3f}"
                if cfg.graph_grad_projection != "none":
                    self.history["step_proj_cos"].append(self._proj_cos)
                    self.history["step_proj_graph_gnorm"].append(self._proj_gnorm)
                    bos_str += f" | proj: cos removed={self._proj_cos:+.3f} |g_graph⊥|={self._proj_gnorm:.3e}"
                del bos_row_before, bos_row_after
                accum_bos_kl_gnorm = 0.0
                accum_bos_graph_gnorm = 0.0
                self.optimizer.zero_grad()

                self._train_step += 1
                self._maybe_refresh_student_mlp_cache()
                self._maybe_refresh_membership()
                self.history["train_step"].append(self._train_step)
                self.history["step_kl_loss"].append(accum_kl)
                self.history["step_tf_acc"].append(self._last_tf_acc)
                self.history["step_lr"].append(self._last_lr)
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
                    f"Graph={accum_graph:.4f}{scramble_str}{gnorm_str}{bos_str}{flops_str}{time_str}{mem_str}"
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
            f" | nodes_per_label={cfg.nodes_per_label}"
            + (" | CONTROL: scrambled teacher graph" if cfg.scramble_teacher_graph else "")
            + (f" | BOS embedding row: {cfg.bos_embedding}" if cfg.bos_embedding != "train" else "")
            + (f" | graph grad projection: {cfg.graph_grad_projection}"
               if cfg.graph_grad_projection != "none" else "")
            + (f" | graph grad cap {cfg.graph_grad_cap:g} x |g_KD|" if cfg.graph_grad_cap > 0 else "")
            + (f" | share floor {cfg.graph_share_floor:g}" if cfg.graph_share_floor > 0 else "")
            + (f" | KD rows with BOS: {cfg.kd_bos_fraction:g}" if cfg.kd_bos_fraction > 0 else "")
            + (f" | graph-only for the first {cfg.graph_warmup_steps} steps (no KD backward)"
               if cfg.graph_warmup_steps > 0 else "")
            + (" | graph at the final answer token" if cfg.graph_position == "final-answer" else "")
            + (" | KD target: teacher argmax (hard labels, no gold)" if cfg.kd_target == "argmax" else "")
            + (f" | graph term on steps 1-{cfg.graph_stop_step} only" if cfg.graph_stop_step > 0 else "")
            + (f" | graph rows: {cfg.graph_rows}" if cfg.graph_rows != "all" else "")
            + (" (only those rows attributed)" if cfg.graph_restrict_rows and cfg.graph_rows != "all" else "")
            + (f" | neurons by {cfg.graph_neuron_selection}" if cfg.graph_neuron_selection != "norm" else "")
            + (f" | {cfg.graph_supernode_type} supernodes" if cfg.graph_supernode_type != "arg" else "")
            + (f" | top-{cfg.graph_edge_topk} teacher edges per row" if cfg.graph_edge_topk else "")
        )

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
        description="KL + graph distillation with automatic arg-token and DLA supernodes."
    )
    add_standard_args(parser)
    add_kd_args(parser)
    group = parser.add_argument_group("kd_graph_args")
    group.add_argument("--lambda-graph", type=float, nargs="+", default=[1.0], dest="lambda_graph",
                       help="Weight on the graph term. Several values sweep; see --lr.")
    group.add_argument("--lambda-kl", type=float, nargs="+", default=[1.0], dest="lambda_kl",
                       help="Weight on the KD term. 0 trains on the graph loss alone; the KL is "
                            "still computed and logged as step_kl_loss, it just gets no backward.")
    group.add_argument("--nodes-per-label", type=int, nargs="+", default=[10], dest="nodes_per_label",
                       help="Neurons per arg-token supernode and DLA supernode.")
    group.add_argument(
        "--graph-loss-type", type=str, nargs="+", default=["jsd"], dest="graph_loss_type",
        choices=["jsd", "kld", "mse", "mse-norm", "mse-scale", "rel-mse"],
        help="rel-mse: relative squared error on the signed, globally normalised matrices "
             "(pair it with --supergraph-aggregation raw-signed); the others act on "
             "|entries| row-normalised.",
    )
    group.add_argument(
        "--supergraph-aggregation", type=str, nargs="+", default=["normalised"],
        dest="supergraph_aggregation",
        choices=["normalised", "raw-signed", "token-path"],
        help="normalised: per-target |inbound| shares with frac_external weighting (pool-size "
             "dependent; only row shape is comparable across models). raw-signed: mean over "
             "target members of the summed raw signed edges, whole matrix divided once by its "
             "|mass| (pool-independent; keeps sign and relative edge strength). token-path: no "
             "supernodes at all -- a distribution over input token positions (see "
             "--token-path-rows).",
    )
    group.add_argument(
        "--token-path-rows", type=str, nargs="+", default=["weighted"], dest="token_path_rows",
        choices=["weighted", "gold", "all"],
        help="Only with --supergraph-aggregation token-path. 'weighted' (default): one row, the "
             "logit rows combined with the teacher's probabilities -- needs no gold token. 'gold': "
             "one row, attribution to the gold answer's logit. 'all': the full L x T, one row per "
             "logit target, keeping which tokens push toward the wrong candidates.",
    )
    group.add_argument(
        "--token-path-micro-batch", type=int, default=4, dest="token_path_micro_batch",
        help="Prompts per forward inside the token-path attribution. The backward needs the whole "
             "sequence's activations alive, so a 444-token batch of 32 keeps ~36 GB of MLP "
             "intermediates on an 8B teacher, while 4 keeps ~4.5 GB. Raise it for short prompts, "
             "lower it if the graph term runs out of memory. Changes peak memory only, not the "
             "result. --token-path-micro-tokens caps the same chunks by padded tokens.",
    )
    group.add_argument(
        "--token-path-micro-tokens", type=int, default=1024, dest="token_path_micro_tokens",
        help="Padded tokens (prompts x longest sequence) per token-path micro-batch, on top of "
             "--token-path-micro-batch; 0 disables the cap. The student's double-backward graph "
             "scales with this, so it is what holds the peak steady across batches of "
             "different length: at 4 x ~450-token prompts the peak swung 66-76 GB and "
             "then overflowed 80, at 1024 tokens (2 such prompts) it is ~15 GB lower. "
             "Irrelevant for 9-token arithmetic prompts (4 x 9 is far under the cap).",
    )
    group.add_argument(
        "--token-path-top-tokens", type=int, nargs="+", default=[0], dest="token_path_top_tokens",
        help="Score only the teacher's top-k attributed prompt positions, plus one "
             "aggregate column for the mass each model puts everywhere else; 0 (the "
             "default) keeps the full profile. A full row is a distribution over every "
             "prompt token, so on a ~450-token context the ~440 near-zero entries set "
             "the scale of the distance and the positions carrying the evidence barely "
             "move it. The residual column is what keeps the loss proper: without it "
             "the student's attribution off the teacher's positions is unconstrained. "
             "Indices come from the teacher, and under --scramble-teacher-graph the "
             "permutation is applied at full width before the top-k is taken.",
    )
    group.add_argument(
        "--token-source-columns", action="store_true", dest="token_source_columns",
        help="Append the token-embedding nodes as extra source columns of the supergraph "
             "(present in both models regardless of pre-selection). Same as passing "
             "'tokens' in --graph-node-labels.",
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
    # Matched pools: 0.003 x (32 x 14336) and 0.01 x (16 x 8192) are both ~1.3-1.4k
    # nodes per position, so the ten most specific members per label are drawn from
    # pools of the same size in both models (and the teacher graph is ~30x cheaper
    # than at the old 0.1).
    group.add_argument("--teacher-prop-neurons", type=float, nargs="+", default=[0.003],
                       dest="teacher_prop_neurons_per_layer")
    group.add_argument("--student-prop-neurons", type=float, nargs="+", default=[0.01],
                       dest="student_prop_neurons_per_layer")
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
        "--constant-node-weighting", "--constant_node_weighting",
        action="store_true", dest="constant_node_weighting",
        help="Replace frac_external with 1 in the supernode aggregation, so a supernode "
             "edge is a plain mean over its members instead of a frac_external-weighted "
             "one. Applied to teacher and student alike. The RMSNorm freeze already drives "
             "frac_external to ~0.995 with its spread collapsing roughly tenfold, which "
             "makes the weighting nearly inert; this flag isolates that effect from the "
             "linearisation, so it can be run unfrozen to test whether the weighting "
             "rather than the freeze is what matters.",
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
        "--graph-node-labels", "--graph_node_labels",
        nargs="+", default=[], dest="graph_node_labels", metavar="LABEL",
        help="ANOVA supernode labels, e.g. 'sum units' 'arg1 range'. Pass 'all' for every category. "
             "'tokens' adds the token-embedding nodes as source columns of the supergraph "
             "(dataset-independent; equivalent to --token-source-columns).",
    )
    group.add_argument("--anova-range-radius", "--anova_range_radius", type=int, default=0,
                       dest="anova_range_radius")
    group.add_argument(
        "--cache-batch-size", "--cache_batch_size",
        type=int, default=32, dest="cache_batch_size",
        help="Prompt batch size when building the MLP activation cache (default: 32).",
    )
    group.add_argument(
        "--anova-neuron-chunk", "--anova_neuron_chunk",
        type=int, default=None, dest="anova_neuron_chunk",
        help="Neurons processed per ANOVA batch (reduce to avoid GPU OOM on large grids; default: all at once).",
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
        "--student-mlp-cache-refresh", type=int, default=0, dest="student_mlp_cache_refresh",
        help="Rebuild the student's MLP-input cache (ANOVA / factor labels) from its current weights every N "
             "steps; 0 (default) builds it once from the untrained student.",
    )
    group.add_argument(
        "--anova-cache-device", "--anova_cache_device",
        choices=["auto", "cpu", "pinned", "cuda"], default="auto", dest="anova_cache_device",
        help="Where the MLP-input caches the ANOVA labeler reads live. The labeler copies "
             "every layer of a cache to the GPU for every prompt it labels, so pageable "
             "CPU memory (cpu) costs seconds per prompt, pinned memory copies at PCIe "
             "speed and cuda makes the copy free. auto (default) puts the student's cache "
             "on the GPU and pins the teacher's.",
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
        "--bos-embedding", type=str, nargs="+", default=["train"], choices=list(BOS_EMBEDDING_MODES),
        dest="bos_embedding",
        help="Which loss may move the BOS token's embedding row (tied to its lm_head row on "
             "Llama-3.2). 'train' (default): both, as every recorded run. 'freeze': neither -- the "
             "row is held at its initial value (gradient zeroed before the clip, row restored "
             "after the AdamW step). 'graph-only': the graph gradient is applied to the BOS row "
             "and nowhere else, the KD gradient everywhere as usual. Under --bos-mode legacy the "
             "KD term never feeds BOS in, so the row is the one parameter only the graph term "
             "reaches through the forward; freeze tests whether the graph term's effect needs it, "
             "graph-only whether the row alone carries it. Every run logs the row's per-step "
             "update, drift and gradient shares as step_bos_row_*.",
    )
    group.add_argument(
        "--graph-grad-projection", type=str, nargs="+", default=["none"],
        choices=list(GRAPH_GRAD_PROJECTIONS), dest="graph_grad_projection",
        help="'orthogonal': each step, remove from the graph gradient its component along "
             "that step's KD gradient (one scalar over the whole model, fp32), so the graph "
             "term adds only directions KD is not already taking. Tests whether the graph "
             "term fails under --bos-mode on because its gradient is ~75%% parallel to KD's "
             "(under legacy it is ~orthogonal already). step_grad_cosine/ratio still log the "
             "raw graph gradient; the removed cosine and the remaining norm are step_proj_*. "
             "Needs --grad-accum-steps 1.",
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
        "--kd-bos-fraction", type=float, nargs="+", default=[0.0], dest="kd_bos_fraction",
        help="--bos-mode legacy only: give this fraction of each KD batch a leading BOS (the "
             "last round(p*B) rows of the shuffled batch); the rest stay BOS-free. The BOS "
             "position is never scored, so the KD term scores the same tokens at every p and "
             "only their context changes. p=0 is legacy; p=1 is KD under the standard "
             "convention with all-no-bos scoring. Tests whether the graph term helps only when "
             "KD leaves the evaluated (BOS) regime to it. The graph term is unaffected.",
    )
    group.add_argument(
        "--graph-position", type=str, nargs="+", default=["prompt-end"], choices=list(GRAPH_POSITIONS),
        dest="graph_position",
        help="Where the graph term attributes from. 'prompt-end' (default): the last prompt "
             "position, which predicts the first response token. 'final-answer': the position "
             "that predicts the number in the response's final 'The answer is N' (CoT datasets "
             "such as svamp_cot); the graph is built on prompt + response up to there, while KD "
             "still scores the whole response.",
    )
    group.add_argument(
        "--graph-rows", type=str, nargs="+", default=["all"], choices=["all", "answer", "last"], dest="graph_rows",
        help="Which supernode rows the graph loss scores. 'all' (default): every aligned row. "
             "'answer': the DLA row and the arg rows of number tokens only (arg/DLA construction); "
             "on svamp_cot the other rows were ~99%% of the loss and about words and template. "
             "'last': the DLA row and the row of the final token position, the position the graph "
             "attributes from.",
    )
    group.add_argument(
        "--graph-neuron-selection", type=str, nargs="+", default=["norm"], choices=["norm", "influence"],
        dest="graph_neuron_selection",
        help="How each layer's candidate neurons are pre-selected. 'norm' (default): by write-vector "
             "norm. 'influence': by |gradient x activation| on the attributed prediction (the "
             "teacher's salient logits at the graph position, for both models).",
    )
    group.add_argument(
        "--graph-supernode-type", type=str, nargs="+", default=["arg"], choices=["arg", "position"],
        dest="graph_supernode_type",
        help="Prompt-derived supernodes (no --graph-node-labels). 'arg' (default): one per token, "
             "the neurons whose read direction aligns with its embedding. 'position': one per token "
             "position, the top --nodes-per-label neurons located there by the pre-selection score; "
             "the same object in teacher and student by construction.",
    )
    group.add_argument(
        "--graph-position-bands", type=int, nargs="+", default=[1], dest="graph_position_bands",
        help="With --graph-supernode-type position: split each position into this many depth bands "
             "(by relative layer).",
    )
    group.add_argument(
        "--graph-restrict-rows", action="store_true", dest="graph_restrict_rows",
        help="With --graph-rows last or answer, attribute only the neurons of the scored supernodes "
             "instead of every kept neuron. The loss is unchanged (checked against the full computation "
             "at 10 and 30 neurons per node); the backward passes drop from every position's neurons to "
             "the scored nodes', so --nodes-per-label 100 costs less than 10 did.",
    )
    group.add_argument(
        "--graph-edge-topk", type=int, nargs="+", default=[0], dest="graph_edge_topk",
        help="Keep only each teacher row's k strongest edges (0 = all); teacher and student are "
             "compared on those columns. On svamp_cot rows spread over ~70 sources and the top 10 "
             "hold ~62%% of the mass.",
    )
    group.add_argument(
        "--graph-warmup-steps", type=int, nargs="+", default=[0], dest="graph_warmup_steps",
        help="Train on the graph term alone for the first N optimizer steps (KD is still "
             "computed and logged as step_kl_loss but gets no backward), then KD + graph as "
             "usual. Under the standard BOS convention this gives the graph term the period "
             "in which, under BOS-free training, it is the only signal on the evaluated format. "
             "The lr schedule is unchanged (steps 1-10 are its warmup).",
    )
    group.add_argument(
        "--kd-target", type=str, nargs="+", default=["soft"], choices=list(KD_TARGETS), dest="kd_target",
        help="'soft' (default): KL to the teacher's distribution. 'argmax': cross-entropy on the "
             "teacher's top-1 token at the same --kl-tokens positions (hard teacher labels, no gold), "
             "as in standard_kd. --temperature is ignored under argmax; step_kl_loss holds that loss.",
    )
    group.add_argument(
        "--graph-stop-step", type=int, nargs="+", default=[0], dest="graph_stop_step",
        help="Compute the graph term for optimizer steps 1..N only (0, the default: every step). "
             "The steps after N are plain KD steps. With --graph-warmup-steps N the run is a graph "
             "phase followed by a KD phase.",
    )
    return parser


def config_from_args(args: argparse.Namespace, seed: int, save_dir: str) -> GraphKDConfig:
    """The run config for one seed, from args already collapsed to a sweep point."""
    graph_node_labels, _ = normalize_node_labels(args.graph_node_labels)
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
        constant_node_weighting=args.constant_node_weighting,
        supergraph_aggregation=args.supergraph_aggregation,
        token_source_columns=args.token_source_columns,
        token_path_rows=args.token_path_rows,
        token_path_micro_batch=args.token_path_micro_batch,
        token_path_micro_tokens=args.token_path_micro_tokens or None,
        token_path_top_tokens=args.token_path_top_tokens,
        top_k_logits=args.top_k_logits,
        teacher_prop_neurons_per_layer=args.teacher_prop_neurons_per_layer,
        student_prop_neurons_per_layer=args.student_prop_neurons_per_layer,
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
        scramble_teacher_graph=args.scramble_teacher_graph,
        graph_node_labels=graph_node_labels,
        anova_range_radius=args.anova_range_radius,
        mlp_cache_batch_size=args.cache_batch_size,
        student_mlp_cache_refresh=args.student_mlp_cache_refresh,
        pin_student_membership=args.pin_student_membership,
        full_graph_gradient=args.full_graph_gradient,
        full_graph_gradient_replay=args.full_graph_gradient_replay,
        anova_neuron_chunk=args.anova_neuron_chunk,
        anova_cache_device=args.anova_cache_device,
        teacher_target_cache_dir=args.teacher_target_cache_dir,
        bos_embedding=args.bos_embedding,
        graph_grad_projection=args.graph_grad_projection,
        graph_grad_cap=args.graph_grad_cap,
        graph_share_floor=args.graph_share_floor,
        kd_bos_fraction=args.kd_bos_fraction,
        graph_warmup_steps=args.graph_warmup_steps,
        graph_position=args.graph_position,
        graph_rows=args.graph_rows,
        graph_edge_topk=args.graph_edge_topk,
        graph_restrict_rows=args.graph_restrict_rows,
        graph_neuron_selection=args.graph_neuron_selection,
        graph_supernode_type=args.graph_supernode_type,
        graph_position_bands=args.graph_position_bands,
    )


def _anova_cache_devices(spec: str) -> tuple[str, str]:
    """``(student, teacher)`` placement for the two MLP-input caches."""
    if spec == "auto":
        return ("cuda" if torch.cuda.is_available() else "cpu", "pinned")
    return (spec, spec)


def _cache_gb(cache: dict | None) -> float:
    if not cache:
        return 0.0
    return sum(t.numel() * t.element_size() for t in cache.get("layer_inputs", [])) / 1e9


def main() -> None:
    args = build_parser().parse_args()
    graph_node_labels, tokens_label = normalize_node_labels(args.graph_node_labels)
    if tokens_label:
        args.token_source_columns = True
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

# Graph distillation: research notes

State as of 2026-12-05. One file for everything we tried, what each run showed, and where the data is.
Numbers are test accuracy unless marked otherwise. "seen / unseen" = in-distribution / held-out split.
Every comparison is against a seed-matched knowledge-distillation (KD) run under the same protocol.

**Code note (2026-12-05).** `src/` now holds only the current method: tool-call data, position supernodes
plus an output node, members chosen from every MLP neuron. The code for everything earlier (§4.1–4.7 and
the pool-based tool-call runs of §4.8–4.10) was deleted from the tree. Nothing is lost: the last commit
with all of it is `fb94db6`, and any file comes back with `git show fb94db6:src/<path>` or
`git checkout fb94db6 -- src/<path>` (§8). Flags named in §4 exist at that commit, not necessarily today.

---

## 1. Summary

**Question.** Knowledge distillation (KD) trains a small student to match a large teacher's output
distribution. Can we do better by also matching *how* the teacher computes: an auxiliary loss that pulls the
student's attribution graph (which internal features drive which, and the answer) toward the teacher's?
The graph term is always added to KD, never used on its own as the method.

**Headline results.**

| Setting | Teacher → student | KD | KD + graph | Verdict |
|---|---|---|---|---|
| 22_add arithmetic, BOS-free training, ANOVA supernodes (paper) | Llama-3-8B → Llama-3.2-1B | 21_mult 0.512 ± 0.117, OOD mean 0.420 | 21_mult **0.951**, OOD mean **0.583** (1 seed) | Large OOD gain, but only against soft KD under BOS-free training (see caveats) |
| 22_add, standard BOS, graph term only for 10 steps (8 seeds) | Llama-3-8B → 1B | argmax KD at step 10: 21_mult 0.855 ± 0.113 | **0.973 ± 0.003** (8 of 8 seeds ahead) | Real early gain; KD afterwards erases it (step 100: 0.703 vs 0.801) |
| SVAMP word problems (svamp_eq) | Llama-3-8B → 1B | 0.633 (150 steps) | 0.617–0.630 | Tie or slightly worse |
| mix3 multi-step arithmetic | Llama 8B→1B, Qwen 7B→0.5B, Gemma 9B→2B | e.g. Llama 0.657 | e.g. Llama 0.663 | Tie in every model family |
| mix3, factor supernodes + pinned full gradient (plateau test) | Qwen 1.5B → 0.5B | 0.664 | 0.669 | Tie (+0.005) at ~85× the compute |
| **Tool calling, held-out tools (toolcall_ctx2), 300-step schedule** | Qwen 1.5B → 0.5B | unseen 0.796 / 0.800 / 0.824 (mean 0.807) | **unseen 0.834 / 0.822 / 0.856 (mean 0.837)**; seen ties (+0.004) | +0.031 ± 0.008 on held-out tools, 3 of 3 seeds (p ≈ 0.02), reproduced on RTX 5090s (+0.032). Scrambled teacher graph: −0.18 to −0.20 (3 seeds). **But KD was undertrained at 300 steps** (next row) |
| **Same, KD converged (lr 1e-5, 1200 steps)** | Qwen 1.5B → 0.5B | unseen 0.871 / 0.878 / 0.886 (mean of late evals) | graph variants within ±0.01 of KD (best: refresh + cap +0.004, 3 seeds) | **No held-out gain at convergence.** The graph term is a large early accelerator (+0.045 to +0.057 unseen at step 100, every variant and seed) that KD closes by step 200–300. Early-only graph (200 steps, then KD): seen tools +0.0045 ± 0.0013 (3 of 3 seeds, ~25% fewer errors) |
| **Tool calling, low data (100 / 300 training prompts), 600 steps** | Qwen 1.5B → 0.5B | 100: seen 0.609, unseen 0.463; 300: unseen ~0.54 | 100: seen **0.659**, unseen **0.523**; gain +0.05 seen / +0.06–0.065 unseen at 100 and 300, **6 of 6 seeds** | **≈2× data efficiency** (GRAD at 100 prompts = KD at ~190; at 300 = KD at ~450). Fades with data: +0.025 at 1,000, tie at 5,000. Scrambled teacher graph at 100 prompts: unseen 0.191 (−0.27 vs KD, 3 seeds). KD at 1,200 steps = KD at 600 (0.463), so it is not more training (§4.10) |
| **Same at 100 prompts with float32 master weights (Dec 5–6)** | Qwen 1.5B → 0.5B | unseen 0.575, seen 0.674 (6 seeds) | unseen **0.593**, seen **0.705** (graph rows from 8 + 24 sampled members, 6 seeds) | Dec 5: +0.019 held-out (5 of 6 seeds), +0.031 seen (6 of 6). Dec 6, seeds 1–3 run again with their KD on a second machine: seen +0.028, held-out +0.002; exact rows +0.009 held-out / +0.017 seen; exact rows with a 32-row gradient replay +0.014 / +0.028. **The seen-tool gain repeats; the held-out gain is inside seed noise** (paired sd 0.02–0.05). The bf16 runs of the row above left 82% of the weights unmoved, and float32 KD alone reaches bf16 GRAD's held-out level. No scrambled control under float32 yet (§4.11) |

**What we learned (details in §5).**
1. On most tasks the graph gradient is roughly orthogonal to the KD gradient, and KD alone already moves the
   student's graph toward the teacher's. A graph term then has nothing to add in-distribution.
2. Early variants did not optimise their own objective. With per-step neuron re-selection the partial
   gradient is not a descent direction: the graph loss rose while being trained on. Pinning the student's
   supernode membership and taking the full (second-order) gradient fixed this.
3. Once the graph loss really trains, a large graph share costs accuracy (mix3 λ80, tool calls λ8, λ3 at
   10 neurons/node). The one positive came from **many more neurons per node (100, not 10)** at a moderate
   weight. That only became affordable with the memory-light "replay" gradient (§6).
4. Baselines matter. Soft KD was weak on 22_add, where argmax KD closes most of the gap. KD was undertrained
   at 150 steps on mix3, where 1200 steps reaches 0.676. Several apparent graph wins were wins over a weak
   or undertrained baseline.
5. On tool calls the gain tracks how close the student's routing gets to the teacher's. Distance to the
   teacher's real graph at the end of training (JSD): graph run ≈ 0.027, KD alone ≈ 0.031, scrambled target
   0.070. Held-out accuracy: 0.837, 0.807 and 0.592.

---

## 2. Method

This section describes the code as it is now (2026-12-05). Earlier constructions are listed at the end.

**Scoring every neuron.** For a prompt, the graph attributes the prediction at its last token. One forward
and one backward pass score every MLP neuron at every position (`attribution/attribute.py:score_neurons`):
- *influence* = |act · (w_out · ∂target/∂mlp_out)|. The target is the probability-weighted sum of the
  salient logits (the fewest top logits reaching 0.95 mass, at most 10) minus the mean logit. For the
  student, the tokens and their weights are the teacher's.
- *output score* = −KL(Q ‖ softmax(act · w_out · W_U)) over the reference's top 100 tokens, Q being the
  teacher's next-token distribution on them: how closely the neuron's own direct effect on the logits
  matches what the teacher predicts. When the teacher is confident this is the neuron's direct push toward
  the teacher's top token.

**Supernodes.** Teacher and student share no neurons, so neurons are grouped into labelled supernodes that
both models have (`graph.py:select_membership`):
- one **position node** per token: the `--nodes-per-label` (100) neurons at that position, over all layers,
  with the highest influence. `--graph-position-bands b` splits each position into b depth bands by relative
  layer, each with its own 100;
- one **output node** (label `dla`): the 100 neurons anywhere in the prompt with the highest output score.
  `--output-node-positions last` takes them from the last token only (§7.1 item 13: the default node is
  mostly a few late-layer neurons repeated across earlier tokens).

There is no candidate pool. Until 2026-12-05 each layer first kept its top `prop` of (token, neuron) cells
(teacher 1%, student 3%) and both kinds of node were filled from that pool. A position with few pooled
neurons then got a short node: in the saved toolcall_ctx2 graphs 30% of the teacher's nodes and 11% of the
student's had fewer than 100 members (mean 82 and 95, minimum 1), while the two scored nodes (output, last
token) were always full. The output node could only hold pooled neurons. Nodes now always have 100 members
and the same rule applies to both models. The new code equals the old code run with the pool set to every
neuron (§6).

**Edges and aggregation.** Only the chosen members are materialised (`create_graph.py`). An edge is the
linearised attribution of a target member's pre-activation to a source member's write (and to each token
embedding). Each member's |inbound| row is divided by its sum, and rows are aggregated to a K × K supernode
adjacency (`--supergraph-aggregation normalised`; `raw-signed` keeps sign and relative strength).

**Loss.** JSD (or `kld`, `mse*`, `rel-mse`) between the teacher's and student's supernode rows
(`loss.py`), at `--graph-position` prompt-end, answer-tokens or decision-tokens (tool calls: the tool-name
tokens and the first token of each argument value). `--graph-rows all|last`: `last` scores the output
node's row and the last token's row, and `--graph-restrict-rows` attributes only those. Teacher targets are
cached per prompt (`experiments/precompute_teacher_targets.py`; cache version 2 since the pool removal, so
targets and pinned memberships built before 2026-12-05 are not reused).

**Membership and gradient (key late changes).**
- *Free membership* (default): student supernodes re-selected every step. The gradient reaches the weights
  only through the source neurons' write vectors.
- `--pin-student-membership`: each prompt's student supernodes are chosen once, on a frozen copy of the
  untrained student. Without pinning, 61% of a prompt's neurons changed after one step (mix3).
- `--full-graph-gradient`: differentiate through the attribution itself (double backward).
- `--full-graph-gradient-replay`: the same gradient in about a tenth of the memory (§6).

**Trainer.** `src/training/graph_kd.py` (KD + graph). Baselines: `standard_kd.py` (soft or `--kd-target
argmax`), `sft.py`, `bert_kd.py` (TinyBERT), `cka_kd.py`.

**Earlier constructions (code removed, in commit `fb94db6`).**
- **Candidate pool:** per-layer top `prop` of cells by `norm` = |act|·‖w_out‖, `influence`, or `contrast` =
  |(act − mean act) · grad|.
- **arg / DLA (prompt-derived):** neurons whose input weights align with an operand token's embedding.
  Out of the paper; not position-anchored, so on SVAMP most nodes are function words.
- **ANOVA (paper):** neurons labelled by which arithmetic quantity explains their activation over a probe
  grid ("arg1 range/units", "sum range/units", …). `src/graph_loss/anova_node_labels.py`.
- **factor:** digit-level variables of an expression (x tens/units, partial sums, carries), ANOVA-labelled
  per prompt.
- **swap graph:** nodes = whole residual states; edges = effect on the output of swapping a node for its
  state on a number-changed twin prompt (interchange intervention), compared in logit space.
  `src/training/swap_graph.py`.
- **Other removed options:** token-path and compare-tokens losses, token-embedding source columns, constant
  node weighting, `--graph-position final-answer|operator`, `--graph-rows answer`, the BOS-embedding and
  gradient-projection probes of §4.3, `--graph-warmup-steps` (a graph-only phase, which the rule "always
  KD + graph" excludes), the arithmetic / SVAMP / context dataset generators, the paper's plot scripts.

---

## 3. Protocol

- bf16, AdamW, lr 1e-5, linear warmup 10 steps then cosine to 0.1× (`--warmup-steps 10 --lr-floor 0.1`),
  batch 32, τ = 1, gradient clip 1.0. The clip always binds, so only the ratio λ_graph/λ_KL matters;
  `step_grad_ratio` (graph share of the update) is the number to tune against.
- `--bos-mode on` (standard BOS) from 2026-11-11 on; the 22_add paper result used BOS-free training
  (`legacy`: training sequences without BOS, eval with it). `--kl-tokens resp` under standard BOS.
- Reporting: each run vs the KD run with the same seed (same data order). Small effects are read *paired*,
  per step or per eval, not from separate means. "l3" = mean of the last 3 evals.
- Teacher is fine-tuned (SFT) on the task first. The student starts from the base model unless stated.

---

## 4. Results by direction (chronological)

### 4.1 22_add arithmetic: the paper result (Sept 2026)

Llama-3-8B-Instruct → Llama-3.2-1B-Instruct, trained on 2-digit addition, evaluated on 222_add, 2222_add,
33_add, 21_mult. BOS-free training, ANOVA supernodes (6 labels, 10 neurons each), λ = 3, 100 steps. Each seed
at its own best in-distribution step:

| set | untrained | teacher | graph (1 seed) | KD (3) | TinyBERT (3) | CKA (3) | SFT (3) |
|---|---|---|---|---|---|---|---|
| 22_add | 0.670 | 0.960 | 1.000 | 0.989 ± 0.003 | 0.987 | 0.987 | 0.995 |
| 21_mult | 0.124 | 0.894 | **0.951** | 0.512 ± 0.117 | 0.478 ± 0.101 | 0.502 ± 0.101 | 0.725 ± 0.031 |
| 222_add | 0.19 | 0.88 | **0.541** | 0.440 | 0.433 | 0.444 | 0.487 |
| 33_add | 0.50 | 0.93 | **0.686** | 0.608 | 0.601 | 0.603 | 0.670 |
| 2222_add | 0.05 | 0.78 | **0.152** | 0.120 | 0.121 | 0.126 | 0.108 |
| mean OOD | | | **0.583** | 0.420 | 0.408 | 0.419 | 0.498 |

- Graph peaks at step 20 (baselines 35–55) and holds 21_mult to step 100 (0.956). λ ∈ {1, 3, 6} flat;
  0.3 drops to 0.854; 3 neurons/node collapses to KD level.
- Scrambled-teacher control (arg/DLA construction): peak 0.568 ± 0.208, then collapse. The real target is
  what helps, not regularisation.
- Compute: graph step = 13.9× a KD step with a warm teacher cache, 250× cold.

**Caveats (must stay with this result).**
- Under **standard BOS** the effect disappears: KD 21_mult 0.390; graph λ ∈ {1, 3, 10}: 0.386 / 0.361 / 0.287.
- **SFT under standard BOS** reaches 21_mult 0.929 ± 0.029 and beats the graph arm on the additions.
- **Argmax KD** (teacher top-1 as the target) reaches 21_mult 0.82–0.97. Soft KD was a weak target on this
  task.
- Paper: `latex/graph_distillation/paper.tex`. Tables and figures are generated by `src/experiments/plot_*.py`.

### 4.2 Why the 22_add target worked, and why it is redundant (Sept, 222_add)

- Signed edge targets are noise: the teacher is not consistent with itself across prompts (rel-MSE ~2).
- The ANOVA target *does* vary by prompt (out-of-fold +44% over a constant), but only with the **answer's
  magnitude**. The "sum" supernodes are defined by the answer, so the target cannot carry information KD
  lacks. At 200 neurons/node and λ 10 the student tracks the target (0.60× the constant predictor), the graph
  owns ~40% of the update, and accuracy is unchanged. Write-up line: *a supernode target defined by ranking
  neurons against the answer is redundant with KD.*

### 4.3 The BOS mechanism (Nov 6–10)

- The 22_add gain needs KD and the graph term to see *different* sequences (KD without BOS, graph with BOS),
  not "no BOS" as such.
- Graph term **alone** under standard BOS: every seed peaks at step 10 with 21_mult 0.970 / 0.971 / 0.975
  (KD 0.39), then decays without KD.
- Falsified explanations: BOS embedding row (freezing it keeps the gain); gradient redundancy (projecting the
  graph gradient orthogonal to KD does nothing).
- KD erases the gain: when KD switches on after a graph phase, 21_mult falls 0.92 → 0.41.

### 4.4 Arithmetic go/no-go (Nov 12–13, standard BOS)

- Argmax KD + graph never beats argmax KD at the end, at λ 3, λ 30, or as a graph phase then KD.
- 8 seeds: graph phase at step 10, 21_mult **0.973 ± 0.003 vs argmax KD 0.855 ± 0.113** (paired +0.118, 8/8).
  At step 100, graph-first-then-KD 0.703 vs KD 0.801 (paired −0.098).
- Mechanism: at an un-fine-tuned student on arithmetic the graph gradient *is* KD's "format unlock"
  direction (cos +0.85 at step 1). On SVAMP it is not (−0.14). The step-10 edge is consistency across
  prompts, not a better direction.

### 4.5 SVAMP word problems (Nov 11–17)

Setup: svamp_cot / svamp_eq (`generate_svamp_dataset.py`), 505 train / 150 SFT / 276 test.
Teacher 8B SFT 0.779 (cot) / 0.699 (eq); student after format SFT 0.576 / 0.580.

| run | result |
|---|---|
| KD (soft / argmax, 50 steps, 3 seeds) | 0.62 / 0.61–0.64 |
| graph only (arg/DLA) | collapses 0.58 → 0.25 by step 20 |
| KD + graph, answer rows, top-10 edges, λ 0.5 | identical to KD at every eval |
| KD + graph, position nodes, influence selection, last rows, λ 8 / λ 32 | tie / −0.01 to −0.02 |
| KD 150 steps (5 seeds) | **0.633 ± 0.004**; the 50-step protocol undertrained KD |
| swap graph (interchange edges), 150 steps | 0.617 (−0.017); depth-0 edges only (= counterfactual-prompt augmentation) 0.633 (tie) |
| 100 neurons/node, λ 8, 150 steps (seeds 1–2) | 0.630 / 0.627 vs KD 0.638 / 0.630 |
| 100 neurons/node, λ 32, 150 steps (seed 1) | 0.620 vs KD 0.638 |

Diagnostics (all in `src/experiments/`):
- `graph_error_signal.py`: position + influence was the first target whose value predicts student errors
  (AUC 0.735 for a first-token miss).
- `graph_grad_coherence.py` (the "gradient gate"): the graph gradient is a shared, generic direction, the
  same on right and wrong prompts, and orthogonal to opposed to KD.
- `graph_target_gate.py`: five number-focused losses all detect errors (AUC up to 0.82), but none has a
  gradient that aligns with fixing them (cos with the gold first-token gradient ≈ 0, vs KD +0.77).
  The attribution statistic is a symptom of the error, not a lever.
- `eval_by_type.py`: the teacher's 0.70 ceiling is multi-step problems. Everything distillable is
  one-step, where the teacher's output is right 97% of the time and KD already carries it.
- `neuron_selection_eval.py`: 10 neurons/node covers ~1–2% of attribution. Knocking out the top 10 per
  position accounts for 7% of the effect of knocking out every MLP neuron (KD student); 100 → 29%,
  1000 → 73%. Edge sign carries the information: at 10 neurons per node, |edge| ranks node effects at
  0.07–0.10, signed edges at 0.63–0.73.

### 4.6 mix3 multi-step arithmetic and other model families (Nov 18–27)

`generate_multistep_dataset.py`: mix3 (a±b±c, 2-digit), mix4, bind (variable lookup), chain / chainlong
(pointer chasing).

- Llama 8B → 1B, 150 steps, 3 seeds: KD 0.662 / 0.662 / 0.648, KD + graph (100/node, λ 8) 0.652 / 0.660 /
  0.676: tie.
- Gemma-2 9B → 2B: KD 0.860 / 0.860 / 0.872; graph at answer tokens +0.020 / +0.016 / −0.016 (mean +0.007).
  Qwen2.5 7B → 0.5B: prompt-end −0.005, answer-tokens −0.008. Ties.
- `graph_distance.py`: across 8B → 1B the graph distance falls to a floor (~0.028) that KD alone reaches and
  that a 93%-correct 1B trained on gold labels sits at too. The cross-model graph carries no correctness
  information beyond the task format.
- `value_probes.py`: KD students' errors are off-by-10 (tens digit). Every model linearly holds the
  approximate partial sum; what tracks accuracy is the exact result digit at "=" (teacher 1.00, KD 0.50).
  The deficit is the precision of a value, which an attribution graph (routing) does not carry.
- Routing tasks (chainlong, pure routing errors): the graph sees them (AUC 0.84), but only redundantly with
  KD's own loss (KD-loss AUC 0.99; graph beyond KD 0.55).
- Length generalisation (chain, 2 → 3 hops): KD + graph −0.035 vs KD.

### 4.7 Factor supernodes, pinned membership, full gradient (Nov 26–28, mix3, Qwen 1.5B → 0.5B)

- Factor (digit-variable) supernodes, λ 8, 3 seeds: −0.001 vs KD (tie); λ 80 (seed 1): 0.366 vs 0.376.
- Pinned + full gradient makes the graph loss train and generalise to new prompts. At λ 80 accuracy fell to
  **0.300 vs KD 0.376**: once optimised, the graph objective hurt.
- KD was far from converged at 150 steps: 300 steps 0.49, 600 0.588, **1200 0.676**.
- Plateau test (150 more steps from the KD-1200 student, 3 seeds): KD 0.674 / 0.648 / 0.670 vs pinned full
  graph λ 8 0.680 / 0.652 / 0.674: +0.0047, a tie at ~85× the compute.
- Low-data (N = 64 / 256 / 1024 training problems): no gain.

### 4.8 Tool calling (Nov 28–30): the first held-out gain

`generate_tool_dataset.py`. Each prompt lists 4 tool signatures plus a request; the answer is a call
`name(param: value, …)`. `toolcall_unseen` uses 10 tools never seen in training. The `--context` variants
name values through facts (one or two hops, e.g. "X's manager") with distractors. The graph is built at the
**decision tokens** (tool-name token and first token of each argument value).
Teacher Qwen2.5-1.5B SFT; student Qwen2.5-0.5B-Instruct base; 300 steps.

- Plain toolcall: KD 0.996 / 0.946 = teacher 1.000 / 0.942. No gap, nothing to recover.
- **toolcall_ctx2** (every request needs a lookup, 60% two hops): teacher 0.990 / 0.962;
  KD seeds 1–3: seen 0.928 / 0.922 / 0.936, unseen 0.796 / 0.800 / 0.824.

| graph variant (λ, neurons/node) | seen / unseen | vs KD |
|---|---|---|
| free membership, λ 40 (stopped at step 75) | 0.280 / 0.198 at step 50 | KD at 50: 0.70–0.72 / 0.52–0.57 |
| free membership, λ 8 | 0.826 / 0.706 | −0.11 / −0.09; graph loss *rose* 0.040 → 0.082 |
| pinned, partial gradient, λ 8 | 0.696 / 0.400 | runaway at step ~80 (graph gradient 1.5 → 49) |
| pinned, partial, λ 2 | 0.932 / 0.792 | tie; graph loss falls only as much as KD alone |
| pinned, partial, λ 8 + gradient cap 0.5 | 0.902 / 0.780 | damage contained, no gain |
| pinned, partial, λ 8 + share floor 0.1 | 0.732 / 0.608 | floor does not stop the runaway |
| pinned, full gradient, n10, λ 8 (stopped at step 100) | 0.726 / 0.554 at step 100 | graph loss trains (−30%), accuracy pays |
| pinned, full gradient, n10, λ 1, 3 seeds | 0.918 / 0.800, 0.906 / 0.822, 0.926 / 0.810 | seen −0.012, unseen +0.004: tie |
| pinned, full gradient, n10, λ 3 | 0.884 / 0.764 | −0.044 / −0.032 |
| **pinned, full gradient (replay), n100, λ 3, seed 1** | **0.930 / 0.834** | **+0.002 / +0.038** |
| **same, seed 2** | **0.934 / 0.822** | **+0.012 / +0.022** |
| **same, seed 3** | **0.934 / 0.856** | **−0.002 / +0.032** |
| same, scrambled teacher graph, seed 1 | 0.822 / 0.592 | −0.106 / −0.204 |

**The n100 λ 3 result (3 seeds, final step; last-3-eval means in brackets).**
- Unseen: graph − KD = +0.038 / +0.022 / +0.032, mean **+0.031 ± 0.008** [+0.030 ± 0.007]; paired t = 6.6,
  df 2, p ≈ 0.02. Graph mean 0.837 vs KD mean 0.807. Two of three graph seeds beat the best KD seed
  (0.824).
- Seen: +0.002 / +0.012 / −0.002, mean +0.004 ± 0.007. A tie: the gain is on held-out tools only.
- Seeds 2 and 3 are ahead of KD on unseen at all 12 evals; seed 1 at every eval recorded below. Per eval
  (seen / unseen):
  - s1: 100: 0.842 / 0.764 (KD 0.820 / 0.712); 150: 0.894 / 0.804; 200: 0.926 / 0.830; 300: 0.930 / 0.834.
  - s2: 25…300 seen 0.640 0.726 0.804 0.854 0.886 0.898 0.916 0.926 0.928 0.932 0.928 0.934;
    unseen 0.398 0.526 0.656 0.738 0.772 0.798 0.822 0.822 0.818 0.830 0.824 0.822 (resumed at step 100).
  - s3: seen 0.624 0.732 0.796 0.856 0.886 0.910 0.928 0.934 0.936 0.932 0.932 0.934;
    unseen 0.406 0.552 0.716 0.778 0.814 0.820 0.840 0.852 0.848 0.854 0.852 0.856.
- Graph loss 0.041–0.043 → 0.027–0.028 (KD alone ≈ 0.031–0.033). The graph term's share of the clipped
  update averaged 0.48 / 0.54 / 0.52 and rose over training (≈0.40 in the first 50 steps, 0.52–0.76 in the
  last 50).
- A gate run showed KD alone moves the student's graph *toward* the teacher's (0.046 → 0.031), while free
  membership drove it away. The free-membership runs tested a broken objective.

**Scrambled-teacher control** (`--scramble-teacher-graph`: each teacher row permuted by a fixed derangement,
which keeps its values and sparsity but assigns them to the wrong source positions). Same λ, membership and
gradient. Seed 1, per eval: seen 0.630 0.696 0.730 0.772 0.780 0.802 0.802 0.810 0.822 0.824 0.820 0.822;
unseen 0.384 0.504 0.520 0.564 0.576 0.598 0.604 0.598 0.588 0.598 0.596 0.592.
- Final 0.822 / 0.592 vs KD 0.928 / 0.796: **−0.11 seen, −0.20 unseen**, below KD from step 50 on.
- The graph term held the same share of the update as in the real runs (0.47 vs 0.48–0.54), so the damage is
  the target's direction, not a larger push. The scrambled loss barely trained (0.222 → 0.208).
- Distance to the teacher's *real* graph (logged alongside) rose 0.046 → 0.070, while the real runs pulled it
  down to ≈0.027. A student pushed away from the teacher's routing loses held-out accuracy; one pulled toward
  it gains.
- So the gain is not a generic regulariser from the second-order gradient: it needs the teacher's actual
  graph. On RTX 5090s the control has 3 seeds: unseen 0.590 / 0.638 / 0.656 (mean 0.628, −0.175 vs KD).

KD eval histories on toolcall_ctx2 (steps 25…300):
- seen s1 0.652 0.700 0.762 0.820 0.880 0.890 0.904 0.918 0.924 0.926 0.924 0.928;
  s2 0.630 0.718 0.774 0.856 0.886 0.900 0.904 0.914 0.920 0.916 0.918 0.922;
  s3 0.614 0.720 0.796 0.836 0.882 0.892 0.924 0.934 0.938 0.938 0.938 0.936
- unseen s1 0.392 0.574 0.624 0.712 0.742 0.772 0.774 0.780 0.790 0.792 0.800 0.796;
  s2 0.386 0.522 0.624 0.714 0.762 0.778 0.804 0.814 0.800 0.804 0.808 0.800;
  s3 0.396 0.528 0.652 0.738 0.772 0.796 0.810 0.814 0.826 0.820 0.820 0.824

### 4.9 Tool calling at KD convergence (Nov 30 – Dec 1, RTX 5090s on Vast.ai)

**Reproduction on new hardware (Phase 0).** n100 λ 3 vs KD at 300 steps, 3 seeds on RTX 5090s: unseen
+0.028 / +0.042 / +0.026 (mean +0.032, p ≈ 0.02), as on the L4.

**KD was undertrained, and the schedule is the reason.** The cosine schedule decays to the floor by the last
step, so a longer run is better at the *same* step: KD-600 is already at 0.857 unseen at its step 300 while
KD-300 ends at 0.803. Learning-rate sweep (seed 1, final unseen): lr 1e-5 at 600 / 1200 / 2400 steps
0.863 / 0.871 / 0.870; lr 3e-5 overfits the training tools (seen → 1.0, unseen 0.833 / 0.700 / 0.823 after
an early peak of ~0.88); lr 1e-4 collapses (unseen 0.13). **KD converges at lr 1e-5 by 1200 steps**: mean of
evals from step 400, unseen 0.871 / 0.874 / 0.884 (3 seeds); 2400 steps 0.870 / 0.881 / 0.893 (final-3).
Teacher 0.962, so ~0.08 is never transferred.

**Graph at 600 steps (3 seeds):** unseen last-3 vs KD-600 −0.004 / +0.033 / +0.005 (mean +0.011, n.s.). The
lead is early (+0.016 to +0.023 at steps 50–150) and fades.

**Graph at 1200 steps.** Unseen accuracy, graph − KD on the same seed, averaged over seeds:

| step | 100 | 200 | 300 | 400 | 600 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|---|---|---|
| stop-at-200 (3 seeds) | +0.046 | +0.001 | −0.005 | +0.000 | −0.006 | +0.002 | +0.005 | +0.002 |
| refresh + cap (3) | +0.045 | −0.003 | −0.004 | +0.003 | −0.001 | +0.005 | +0.002 | +0.002 |
| refresh (2 of 3 seeds) | +0.057 | +0.010 | −0.019 | +0.004 | −0.012 | −0.009 | −0.013 | −0.006 |
| pinned (1) | +0.056 | +0.018 | −0.012 | −0.014 | −0.008 | +0.002 | −0.006 | −0.004 |

Mean of evals 400–1200 vs KD: stop-at-200 unseen +0.002 (n.s.), seen **+0.0045 ± 0.0013** (positive in all
3 seeds, ahead at 24–31 of 33 evals per seed, ~25% fewer seen-tool errors, ~59% of the KD–teacher seen gap);
refresh + cap unseen +0.004 (t 0.8), seen +0.003; refresh alone (3 seeds) unseen −0.014 (+0.003 / −0.018 /
−0.026, t −1.6); pinned −0.004. **The cap is what removes the harm**: refresh + cap beats refresh on the same
seeds by +0.008 / +0.021 / +0.023 unseen (mean +0.017, t ≈ 3.6).

- **Pinned neurons go stale** (`experiments/membership_check.py`, 48 test cuts): after 600 steps only
  15–29% of the student's currently most influential neurons are the pinned ones, under KD as much as under
  the graph term. Both students match the teacher better through fresh neurons than through the pinned ones
  (graph-600 0.0216 vs 0.0262; KD-600 0.0296 vs 0.0396); the graph student is 27% closer than KD on fresh
  neurons. Motivated `--membership-refresh-every` (re-anchor every N steps; d5aabd2).
- **Refresh** lowers the measured graph loss ~20% (it drops at each re-anchor, never jumps), but the graph
  gradient is unchanged: |g_graph| ≈ 2.2 throughout in both variants, cos(g_graph, g_KD) ≈ 0, while |g_KD|
  falls 8.6 → 0.2, so late updates are 3–18× graph. A constant-size gradient on a slowly falling loss behaves
  like noise around a floor.
- **The cap is a soft early stop**: with `--graph-grad-cap 1` it binds on 1% of steps 1–100, 30–38% of
  101–300, 83–87% of 301–600 and 94–98% after, scaling the graph gradient to 12–19% late. Late graph loss is
  barely higher (0.0189 vs 0.0181), so the full-size late push was not training the graph objective.
- **Noise and power**: KD's seed-to-seed SD (mean of late evals) is 0.006; paired graph − KD differences vary
  by 0.007, so 3 seeds resolve ~±0.012 and a +0.005 effect needs ~17 seeds. A 500-example eval has SE 0.015;
  same-seed reruns on different machines differed by up to 0.026.
- **Compute**: a graph step costs ~8–12 s on a 5090 vs ~0.35 s for KD (~25×), so at equal compute KD wins.

**Data-efficiency test:** see §4.10.

### 4.10 Tool calling with little data (Dec 1, RTX 5090s): the graph term is worth ~2× the data

`--train-limit N` (3eb084f): nested seeded subsets of the 5,000 training prompts, shared by both arms (seed s
uses the same N prompts in KD and graph runs). Graph arm = pinned membership, full gradient with replay,
100 neurons/node, λ 3, uncapped, 600 steps. Metric = mean of the evals in the second half of training (500 test
prompts per split). Results in `results/toolcall_lowdata/toolcall_5090_n{N}/`; figures and the poster from
`src/experiments/plot_poster.py` (`CIS 6200 Poster/`).

- **KD curve (1200 steps, converged, 3 seeds; unseen / seen):** N 50: 0.442 / 0.580; 100: 0.463 / 0.610;
  200: 0.527 / 0.671; 300: 0.539 / 0.681; 500: 0.618 / 0.737; 1000: 0.755 / 0.845; 2000: 0.858 / 0.955;
  5000: 0.878 / 0.982. At small N, KD's training KL reaches ~1e-3 by step 100 and accuracy stops rising;
  KD-600 and KD-1200 at N 100 are identical (0.463 unseen), so KD has run out of signal, not steps.
- **Graph − KD at matched steps (600) and prompts (seen / unseen):**

  | N | seeds | seen | unseen | KD data to match (unseen / seen) |
  |---|---|---|---|---|
  | 100 | 3 | +0.046 / +0.061 / +0.042 → **+0.050** | +0.071 / +0.030 / +0.080 → **+0.061** | 1.9× / 1.7× |
  | 300 | 3 | +0.050 / +0.064 / +0.037 → **+0.050** | +0.047 / +0.072 / +0.074 → **+0.065** | 1.5× / 1.6× |
  | 1000 | 2 | +0.034 / +0.021 → +0.027 | +0.004 / +0.047 → +0.025 | 1.1× / 1.15× |
  | 5000 | 3 | −0.007 | +0.009 | ≈1× (tie at 1200 steps, §4.9) |

  Every seed at 100 and 300 prompts gains on both splits. The graph loss is still falling at step 600
  (0.05 → 0.021) while KD's KL is ~3e-4.
- **Scrambled teacher graph at 100 prompts (3 seeds, 600 steps):** seen 0.333, unseen 0.191 (0.177 / 0.176 /
  0.220), vs KD 0.609 / 0.463 and graph 0.659 / 0.523. Accuracy falls as training goes on (unseen 0.26 at
  step 100, 0.21 at 300), so the scrambled routing actively misleads. The gain needs the teacher's real routing.
- **Cost:** ~9 s per graph step vs ~0.4 s per KD step on a 5090. The trade is data for compute: useful when
  labelled examples are scarce, not when compute is.
- **Why it helps (from the logged gradient metrics of every run; no new compute):**
  1. *Outputs get memorized, routing does not.* In the 100-prompt GRAD runs the KD loss falls ~10,000× (2.2 →
     3e-4; teacher-forced training accuracy 1.0, same as in the KD runs, 2.5e-4), while the routing loss only
     halves (0.047 → 0.021) and plateaus. KD's gradient falls below the graph's by step 14–16; the graph gradient
     stays ~2.5 at every N and is orthogonal to KD's (cos ≈ 0.00).
  2. *Graph share of the update* (|g_g|² / (|g_g|² + |g_KD|²)), steps 100–600: 0.99 / 0.97 / 0.90 / 0.56 at
     N 100 / 300 / 1000 / 5000 (steps 1–100: 0.74 / 0.50 / 0.17 / 0.13).
  3. *An early lead at every size, kept only when KD stops learning.* GRAD − KD held-out at steps 75–125:
     +0.049 / +0.044 / +0.034 / +0.024; late (300–600): +0.061 / +0.065 / +0.025 / +0.009. Held-out change after
     step 100: KD +0.002 / +0.009 / +0.045 / +0.111, GRAD +0.018 / +0.026 / +0.042 / +0.088. With little data KD is
     done by step 100 and the lead grows; with plenty, KD keeps learning and closes it.
  4. *Content, not gradient volume.* The scrambled target at N 100 takes the same share (0.96 after step 100)
     with a larger gradient (5.2 vs 2.4), pushes the student's distance to the real routing up (0.047 → 0.092;
     GRAD 0.047 → 0.021), and held-out falls 0.26 → 0.19. Neither arm avoids memorizing the outputs.
  Conclusion: GRAD helps when the student has memorized what KD can teach from its few examples; the teacher's
  routing is a richer per-example target that keeps supplying useful, KD-orthogonal signal. Poster figure:
  `plot_poster.why_graph()` (fig_why).
- Engineering: one 5090 host's GPU failed mid-run ("Failed to create GPU mapping"); the retry silently fell
  back to CPU (200 s/step). The run was finished on another machine from its step-550 checkpoint with the
  first machine's caches merged in (`g_merge.py`); new machines were seeded machine-to-machine from a running
  one (code, models, HF cache, caches; ~7 GB, 10 minutes).

### 4.11 Pool-free graphs at N = 100, the graph made cheaper, and float32 weights (Dec 5–6, one RTX 5090 at a time)

Setting: `toolcall_ctx2`, N = 100 training problems, τ = 2, Qwen2.5-1.5B → 0.5B, 600 steps, nodes chosen from
every neuron (no pool, 41cfac8). Numbers are held-out accuracy (`toolcall_ctx2_unseen`), mean of the evals at
steps 300–600 (500 test prompts each) unless stated. Results: `results/toolcall_lowdata/toolcall_5090_n100_v2/`.

**Screen (seeds 1 / 2 / 3, mean).**

| Arm | Held-out | Mean |
|---|---|---|
| KD, 1200 steps | 0.5431 / 0.5523 / 0.5488 | 0.5481 |
| KD, 600 steps | 0.5323 / 0.5402 / 0.5394 | 0.5373 |
| GRAD, pool-based nodes (Dec 4) | | 0.5754 |
| GRAD, pool-free, JSD, λ 3 | 0.5655 / 0.5595 / 0.5958 | 0.5736 |
| GRAD, pool-free, KL distance | 0.5726 / 0.5677 / 0.6031 | 0.5811 |

- GRAD − KD-600 per seed: +0.033 / +0.019 / +0.057; GRAD is above KD-600 at 71 of 75 matched evals.
- Seed 1 only: output node from the last token 0.5654, top-10 teacher edges per row 0.5542, λ 8 0.5691,
  scrambled teacher 0.3797.
- **Fresh problems.** Final students on all 1000 held-out problems: KD-600 0.548, GRAD 0.587, KL distance 0.592.
  On the 500 problems no training eval ever used: KD 0.559, GRAD 0.599, KL distance 0.599 (GRAD − KD per seed
  +0.028 / +0.040 / +0.052). Seen tools, 1000 problems: 0.639 / 0.648 / 0.659.
- **Graph distance to the teacher** (held-out, τ = 2 target): teacher against itself 0.0001, untrained 0.0389,
  KD 0.0275, GRAD 0.0197, λ 8 0.0195, KL distance 0.0194, scrambled 0.0673.
- **Pinned vs fresh membership** (loss with the training-time members / with members re-chosen now): untrained
  0.0379 / 0.0379, KD 0.0303 / 0.0256, GRAD 0.0196 / 0.0180. Fresh and pinned members overlap 0.30 (Jaccard)
  for GRAD and KD alike.

**Decision tokens that carry a choice** (`--decision-name-tokens choice`, ebcd2f2, now the default). A graph is
built at the first tool-name token, at a later name token only while another listed tool still matches what
has been written, and at the first token of each value: 284 / 288 / 282 cuts on seeds 1–3 instead of 393 / 408
/ 396. The literal "first name token only" rule would miss the real tool choice in 13% of calls.

**Fewer targets per row is not faithful** (`row_targets_check.py`, 120 held-out cuts). A row built from a
node's top m members, against all 100:

| m | Row shift (JSD, teacher) | T–S loss untrained / KD / GRAD | Corr. with the full-row loss |
|---|---|---|---|
| 100 | 0 | 0.039 / 0.026 / 0.018 | 1 |
| 50 | 0.004 | 0.046 / 0.033 / 0.024 | 0.80–0.88 |
| 20 | 0.015 | 0.062 / 0.050 / 0.040 | 0.5 |
| 10 | 0.031 | 0.086 / 0.074 / 0.063 | 0.24–0.36 |

Trained anyway as a control (`grad-choice-m10`, seed 1, choice tokens, top 10 targets, 4 graphs per step):
held-out 0.5577, seen 0.6454, against 0.5655 / 0.6378 for exact rows under the old token rule and 0.5323 /
0.6288 for KD-600. The graph share of the update was 3.6 at step 300 (exact rows: 0.69).

**Cheaper ways to merge neuron edges into a supernode row, emulated offline** (`edge_dump.py`,
`edge_merge_analysis.py`: exact neuron-level rows of the two scored nodes, 58 held-out cuts, teacher and three
students). A signed combination of target rows is exactly what one backward pass from the combined target
returns, so every scheme can be scored from the exact edges without running it.

| Scheme | Backward passes per row | Row vs current (JSD) | T–S loss untr. / KD / GRAD | Rank corr. with current loss | KD > GRAD on a cut |
|---|---|---|---|---|---|
| Current: per-member \|edge\|, normalised | 100 | 0 | 0.040 / 0.026 / 0.019 | 1.00 | 97% |
| Signed sum over members (item 20a) | 1 | 0.03–0.05 | 0.084 / 0.077 / 0.064 | 0.24 | 74% |
| Sign-aligned sum (sign of d output / d activation) | 1 | 0.05–0.06 | 0.114 / 0.080 / 0.070 | 0.41 | 81% |
| Signed over each source node's members (forward mode) | K forward | 0.016–0.017 | 0.056 / 0.045 / 0.036 | 0.53 | 88% |
| Signed over both | 1 | 0.11–0.12 | 0.207 / 0.190 / 0.181 | 0.04 | 60% |
| Squared edges (item 20a′), exact | 100 | 0.30–0.34 | 0.113 / 0.102 / 0.118 | 0.37 | 47% |
| Weighted L1 sketch, 16 Cauchy probes | 16 | 0.003 | 0.043 / 0.029 / 0.022 | 0.87 | 97% |
| Top 10 members | 10 | 0.027–0.033 | 0.090 / 0.078 / 0.068 | 0.28 | 76% |
| 10 random members | 10 | 0.019 | 0.058 / 0.044 / 0.036 | 0.60 | 71% |
| 20 members, spread over layers | 20 | 0.009 | 0.048 / 0.036 / 0.027 | 0.77 | 88% |
| 50 random members | 50 | 0.002–0.003 | 0.043 / 0.029 / 0.020 | 0.93 | 95% |

- Summing members with sign cancels most of the row: 24% of the |edge| mass survives a signed sum over a
  row's 100 targets and 14% over a source node's members. No one-pass merge reproduces the current row, and
  squared edges do not even order KD and GRAD students.
- If targets are to be dropped, random or layer-spread members beat the top m at equal cost (the top members
  are not representative of the node); 50 random members is close to exact.
- The Cauchy sketch is the only few-pass scheme near the exact row, but it needs each member's own weight
  (external share / row mass), which costs the passes it is meant to save, or a stale cache.

**The same graph, about 4× faster** (668fd49; `attribution_path_check.py`). Where the time went, per student
graph of 2 scored rows × 100 targets (72 tokens): first pass 0.38 s, of which the forward of one copy per
target is half; double-backward replay 1.0 s.

| Change | Exact? | Effect |
|---|---|---|
| First pass from one forward of the sequence, backward batched over targets (`is_grads_batched`) | yes | student first pass 0.31 → 0.19 s; teacher target 1.19 → 0.44 s |
| Each chunk's forward stops at the highest layer and last token its targets read; no unembedding | yes | ~10% on the 2 scored rows (their targets sit in layers 22–23), 2.3× on all-rows graphs |
| First pass no longer keeps its [targets, sources, d] products | yes | exact all-rows graphs fit: ~175 GB of kept products (computed) → 14 GB peak (measured) |
| Replay on n sampled rows, weighted up (`--graph-replay-rows n`) | loss exact, gradient unbiased | replay 1.0 s → ~0.1 s at n = 16 |

- float32 check, old against new path, every row replayed: loss equal to 6e-8, parameter-gradient cosine
  1.0000000.
- Per student graph: 1.37 s → 1.18 s (every row replayed) → 0.41 s (32 rows) → 0.33 s (16 rows). In training,
  4 graphs per step: student 5 s → ~2 s; a graph at every decision token of the batch (≈ 90): ~26 s per step
  with exact rows, the cost the top-10 approximation had.
- Every supernode's row, exact: student 2.7 s per graph at 14 GB (64 rows replayed), teacher 4.5 s, cached.
- Which rows to replay (`replay_row_sampling.py`, per-row parameter gradients): uniform sampling without
  replacement is as good as anything computable (cosine with the full gradient 0.65 / 0.77 / 0.87 / 0.94 at
  8 / 16 / 32 / 64 rows); sampling by |dL/dA| of a row is worse (0.60 / 0.72 / 0.82 / 0.91), and by the row's
  true gradient norm, which is not known in advance, only slightly better (0.70 / 0.81 / 0.91 / 0.96). Rows'
  gradients are positively correlated (mean pairwise cosine +0.07 to +0.14), so few rows carry the direction.
  For scale: the full graph gradients of two different cuts have cosine 0.23.
- **bf16 rounding is the noise floor.** The same quantity computed with a different chunk size differs by
  8–11% of the summed |edge| at the neuron level, by 3e-4 to 2e-3 in the loss, and the replayed parameter
  gradients have cosine 0.57–0.99 (the |edge| has a kink at zero, and many edges are tiny). The teacher's bf16
  rows are JSD 0.0016 (max 0.005) from its float32 rows, against a teacher–student loss of 0.019–0.039. A
  32-row replay (cosine ~0.70 with the full bf16 gradient) is already at this floor. Float32 teacher targets
  would cost a few minutes once and remove the target-side part; not done.
- **bf16 master weights: most of the student never moves** (`inv_cpu_checks.log`; final checkpoints against the
  base model). Every tool-call run passes `--dtype bfloat16` at lr 1e-5. After 600 steps 18.7% (KD) / 17.4%
  (GRAD) of weight entries differ from the base model at all. Among attention and MLP weights: all of those
  with |w| < 0.001 moved, 72% of those in [0.001, 0.004), and none of the 292M (82%) with |w| ≥ 0.004; no
  norm gain moved. That is the threshold arithmetic gives: for a bf16 weight ≥ 2⁻⁸ half a unit in the last
  place is ≥ 1.5e-5, above an Adam step of 1e-5. It is pipeline bug 2 of §6 measured over a whole run rather
  than one step (`params_changed_step1` is 0.02 in these runs, 0.05 at lr 3e-5, 0.18 at 1e-4, 0.995 with
  float32 weights), and it holds for the SVAMP, mix3 and 22_add runs at this setting too. KD and GRAD share
  it, so their comparison is matched; what is not known is how either changes when every weight can move.
  Float32 master weights are the trainer's default (+4 GB with bf16 autocast). Not yet run.
- Sharing backward passes between the cuts of one prompt (a neuron at a shared prefix position has the same
  inbound edges in every cut): 5.9% of the scored-row targets repeat across a prompt's cuts, 25% with all
  rows. Not built.
- What is left of a graph's cost is the backward itself, ~0.9 ms per top-layer target. Going below it means
  fewer targets (50 random members: 2×, row shift 0.002), which changes the row estimate.

**Float32 master weights** (`--dtype float32`, forward still under bf16 autocast; τ 2, 600 steps; held-out /
seen, mean of the evals at steps 300–600; Dec 5, after the measurement above).

| Run | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Seed 6 | Mean |
|---|---|---|---|---|---|---|---|
| KD, bf16 weights | 0.5323 / 0.6288 | 0.5402 / 0.6512 | 0.5394 / 0.6451 | | | | 0.5373 / 0.6417 |
| GRAD, bf16 weights (exact rows, old token rule) | 0.5655 / 0.6378 | 0.5595 / 0.6602 | 0.5958 / 0.6449 | | | | 0.5736 / 0.6476 |
| **KD, float32 weights** (`kd-fp32`) | 0.5585 / 0.6720 | 0.5869 / 0.6877 | 0.5372 / 0.6112 | 0.6155 / 0.7111 | 0.5911 / 0.6811 | 0.5600 / 0.6809 | **0.5749 / 0.6740** |
| GRAD, float32, exact rows (`grad-choice-fp32`) | 0.5375 / 0.6643 | | | | | | |
| **GRAD, float32, 8 + 24 sampled row members** (`grad-rs824-fp32`, below) | 0.5665 / 0.6957 | 0.5860 / 0.7160 | 0.5532 / 0.6882 | 0.6558 / 0.7325 | 0.6122 / 0.6965 | 0.5865 / 0.7025 | **0.5934 / 0.7052** |
| GRAD (sampled) − KD, float32 | +0.008 / +0.024 | −0.001 / +0.028 | +0.016 / +0.077 | +0.040 / +0.021 | +0.021 / +0.015 | +0.027 / +0.022 | **+0.019 / +0.031** |

- Every weight now trains (entries changed at step 1: 100%, against 2.4% under bf16). Float32 KD converges
  within ~150 steps, in 3 minutes of GPU.
- **Float32 alone moves KD to where bf16 GRAD was**: held-out 0.5373 → 0.5609 on the same three seeds (0.5749
  over six), seen 0.6417 → 0.6570 (0.6740); bf16 GRAD was 0.5736 / 0.6476. Seeds spread far more than under
  bf16: sd 0.028 held-out and 0.033 seen over six seeds, against 0.004 and 0.012.
- **GRAD − KD under float32, six seeds, sampled rows.** Held-out **+0.019** (sd across seeds 0.014, paired
  t = 3.1, 5 of 6 seeds, 62 of 78 matched evals); seen **+0.031** (sd 0.023, t = 3.4, 6 of 6 seeds, 78 of 78
  evals). Over steps 100–200: held-out +0.013 (t = 0.8, 4 of 6 seeds), seen +0.028 (t = 4.1, 6 of 6). Under
  bf16 the gain was +0.036 held-out and +0.006 seen (3 seeds): with every weight training the held-out gain
  is about half as large and a seen-tool gain appears.
- **What the six seeds left open** (followed up Dec 6, last block of this section). With exact rows, seed 1 is
  ahead of KD early (steps 100–200: 0.570 / 0.679 against 0.564 / 0.666) and behind in the window (−0.021
  held-out, ahead at 1 of 13 evals; −0.008 seen), and the sampled-row run on the same seed is 0.029 / 0.031
  above the exact one in the window. Two more exact-row seeds do not repeat this: it was one seed. A repeat of
  the seed-1 KD run on the same machine (`kd-fp32-rep`) gives the same accuracy at every eval up to step 450
  and within 0.006 after (window 0.5583 / 0.6722 against 0.5585 / 0.6720). No scrambled-teacher control under
  float32; deferred until the graph design is settled.

**Fewer members per row, measured on the GPU** (Dec 5 evening; `row_drift_check.py`, `row_cost_check.py`; 40
training cuts, pinned membership, the float32 exact-row run's weights at steps 0 / 100 / 300 / 600). Each of a
scored row's 100 members costs one backward pass and one row of the double backward. The question: how few
can stand in for the row.

A row from m members spread over (position, layer): a systematic sample, redrawn at every visit, every member
equally likely (`--graph-row-sample P,O`, P members of the position node and O of the output node; the
teacher's target stays exact). JSD of the sampled row to the exact one, the same at every checkpoint:

| Members | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 50 |
|---|---|---|---|---|---|---|---|---|
| Position node | 0.013 | 0.0052 | **0.0022** | 0.0014 | 0.0010 | 0.0006 | 0.0004 | 0.0002 |
| Output node | | 0.052 | 0.025 | 0.015 | 0.010 | **0.0055** | 0.0034 | |

- For scale: the teacher–student distance the loss trains on is 0.041 / 0.014 / 0.007 / 0.004 for the position
  node and 0.037 / 0.019 / 0.013 / 0.009 for the output node at steps 0 / 100 / 300 / 600; bf16 rounding is
  0.0016. The position node's members all sit at one token and look alike (one member's own distribution is
  JSD 0.032 from the row); the output node's are spread over ~51 tokens (0.203), so it needs three times as
  many.
- **8 + 24 members (32 of the 200 targets) is the lowest count that keeps the rows**: cosine 0.991 with the
  exact row for both, 0.9 of the top-5 sources shared. At 4 + 12 the error (0.005 / 0.015) is as large as the
  distance being trained from step 100 on.
- The sampling noise does not average out of the loss: the sampled loss is 1.15–1.5× the exact one for the
  position node at 8 and 1.3–1.6× for the output node at 24, more as the student closes in. A graph loss
  reported by a sampled run is not comparable with an exact run's.
- **Anchored rows** (`--graph-row-anchor n`): every member's exact term from a detached pass at an earlier
  visit, corrected by how the sampled members changed since (a difference estimator; exact when nothing has
  moved, re-anchored every n visits of a prompt). It helps once the student has slowed down: with the anchor
  taken at step 100 and used at step 300, the output node is at 0.0067 with 8 members and 0.0028 with 16
  (plain sampling 0.025 / 0.010). In the first 100 steps a member's own distribution moves by 0.05 and a
  step-0 anchor is worse than none (position node, 8 members: 0.0035 against 0.0022). Each re-anchor is an
  exact first pass (0.22 s), so at equal row error it is not cheaper than plain 8 + 24. Built and tested;
  no training run uses it.

| One student graph (float32 weights, bf16 graph, 12 cuts of 51–103 tokens) | s | of which the replay |
|---|---|---|
| Exact rows, every row replayed (all runs above) | 1.32 | 1.09 |
| Exact rows, 32 / 16 sampled rows replayed | 0.42 / 0.32 | 0.19 / 0.10 |
| 8 + 24 sampled members, replayed in two chunks of 16 | 0.26 | 0.18 |
| 8 + 24, one chunk of 32 from one forward (`--graph-replay-shared`) | 0.22 | 0.14 |
| 6 + 18 / 4 + 12 / 2 + 6 | 0.18 / 0.155 / 0.148 | 0.12 / 0.09 / 0.085 |

- The floor is ~0.15 s: the context's forward 0.013, the sampled first pass 0.03, layout and loss 0.02, one
  replay chunk 0.085. A replay chunk (forward 11 ms, backward that keeps its graph 14, edges 2, double backward
  to the weights 52–61) costs the same for 4 as for 16 targets: it is kernel-launch overhead on the CPU, not
  arithmetic.
- **Shared-forward replay** (`--graph-replay-shared`, b391acf): one forward of the sequence per chunk with the
  backward batched over its targets and its graph kept. Same rows bit for bit; the parameter gradient differs
  from the forward-copy path by 1.5e-7 relative in float64, traced to the model's RMSNorm computing in float32
  (6e-16 with the norm in float64). It pays from about 32 targets a chunk (the exact graph: 1.32 → 1.02 s
  in chunks of 64) and on long prompts (8 + 24 on 150–160-token cuts: 0.38 s against 0.47 s; the forward-copy
  chunk of 32 runs out of memory there and halves, 0.67 s); below that the batching overhead loses.
- Parameter gradient against the exact graph's, float32 graphs, 4–5 cuts × 5 draws (±0.1): cosine of one
  draw / of the mean of 5 draws / norm relative to exact.

| Graph | Step 100 | Step 300 | Step 600 |
|---|---|---|---|
| Exact rows, 32 of 200 rows replayed | 0.75 / 0.96 / 1.2 | 0.64 / 0.88 / 1.6 | 0.55 / 0.95 / 1.7 |
| Exact rows, 16 replayed (the paused every-token run) | 0.65 / 0.86 / 1.5 | 0.53 / 0.79 / 1.8 | 0.36 / 0.60 / 2.3 |
| 8 + 24 sampled members | 0.70 / 0.86 / 1.3 | 0.40 / 0.60 / 2.9 | 0.47 / 0.70 / 2.3 |
| 4 + 12 sampled members | 0.57 / 0.85 / 1.6 | 0.29 / 0.46 / 4.8 | 0.16 / 0.25 / 4.3 |
| Exact row values, gradient through 8 + 24 spread members | 0.80 / 0.95 / 1.4 | | 0.65 / 0.94 / 1.4 |

  Early on, 32 sampled members give the direction about as well as a 32-row replay of the exact graph. Late in
  training the noise in the row values themselves adds a part that does not average out (mean of draws 0.70
  against 0.94 with exact row values): that is what the anchor would buy. A spread sample is a better choice
  of rows than a uniform one (0.80 against 0.75 at equal count).
- **In the trainer** (4 graphs per step; wall time per step from a 60-step minus a 20-step run): student graphs
  5.3 s → 1.2 s per step. Of the remaining 2.08 s step, 0.5 s was `--track-grad-metrics` copying the KD gradient
  to the host and back and 0.15 s one `gc.collect()` over the whole Python heap (four times that with
  `--graph-gc prompt`). With `gc.freeze()` before the loop and `--grad-metrics-device cuda` (fa92f44): **1.47 s
  per step, against about 6.2 s** (5.3 s of graphs plus the same overhead); 4 + 12 would be 0.96 s. A 600-step float32 GRAD run: 66.5 min → 17–22 min
  over six seeds ($0.79 → ~$0.24 at $0.71/h); KD is 3.2 min.
- In the seed-1 run the sampled graph term is a stronger, noisier one than λ 3 with exact rows: its gradient
  norm is 1.25–1.6× the exact run's throughout and its share of the update larger (graph / KD norm 0.72
  against 0.50 over steps 26–100, 2.05 against 1.34 over 451–600); the KD loss is the same to 4%.
- Flags of the cheap graph, appended to `kg.sh`: `--graph-row-sample 8,24 --graph-replay-shared
  --grad-metrics-device cuda`.

**Exact rows, a 32-row replay and sampled rows on the same seeds** (Dec 6, seeds 1–3; a second rented RTX
5090, on a Ryzen 7 7800X3D, restored from B2 after the first machine's GPU went to another renter; float32
weights, τ 2, 600 steps; held-out / seen, evals at steps 300–600). The question left by the block above: does
the exact graph lose to its sampled version? KD and the sampled graph were run again on this machine, so
every difference below is between runs of one machine, except exact-row seed 1 (the Dec 5 run, against that
machine's KD).

| Run | Seed 1 | Seed 2 | Seed 3 | Mean | Minus KD, per seed → mean |
|---|---|---|---|---|---|
| KD (`kd-fp32-m2`) | 0.5703 / 0.6775 | 0.5855 / 0.6885 | 0.5285 / 0.6032 | 0.5614 / 0.6564 | |
| GRAD, exact rows (`grad-choice-fp32`) | 0.5375 / 0.6643 (Dec 5) | 0.5709 / 0.7045 | 0.5906 / 0.6451 | 0.5664 / 0.6713 | held-out −0.021, −0.015, +0.062 → **+0.009**; seen −0.008, +0.016, +0.042 → **+0.017** |
| GRAD, exact rows, gradient replayed on 32 of the 200 rows (`grad-r32-fp32`: `--graph-replay-rows 32`) | 0.5423 / 0.6826 | 0.6163 / 0.7251 | 0.5675 / 0.6468 | 0.5754 / 0.6848 | held-out −0.028, +0.031, +0.039 → **+0.014**; seen +0.005, +0.037, +0.044 → **+0.028** |
| GRAD, 8 + 24 sampled row members (`grad-rs824-fp32-m2`) | 0.5665 / 0.6958 | 0.5726 / 0.6955 | 0.5508 / 0.6628 | 0.5633 / 0.6847 | held-out −0.004, −0.013, +0.022 → **+0.002**; seen +0.018, +0.007, +0.060 → **+0.028** |
| KD, lr 5e-6 (`kd-fp32-lr5e-6`) | 0.5437 / 0.6582 | 0.5766 / 0.6554 | 0.5840 / 0.6345 | 0.5681 / 0.6493 | +0.007 / −0.007 |
| KD, lr 2e-5 (`kd-fp32-lr2e-5`) | 0.4992 / 0.6231 | 0.5228 / 0.6586 | 0.4366 / 0.5632 | 0.4862 / 0.6150 | −0.075 / −0.041 |

- **Exact rows do not lose to sampled rows.** Seed 1's deficit against KD is not repeated: seeds 2 and 3 give
  −0.015 and +0.062 held-out. Over three seeds exact − KD is +0.009 held-out (sd 0.046) and +0.017 seen
  (sd 0.025).
- **The seen-tool gain is the part that repeats**: +0.017 (exact rows), +0.028 (32-row replay, ahead at 33 of
  39 evals), +0.028 (sampled rows, 35 of 39); the same three seeds gave +0.043 with sampled rows on Dec 5, and
  six seeds +0.031.
- **The held-out gain is not resolved.** +0.009, +0.014 and +0.002 for the three graphs, with a seed-to-seed
  sd of the paired difference of 0.02–0.05: none is separable from zero or from the others on three seeds. The
  Dec 5 figure of +0.019 over six seeds was +0.008 on seeds 1–3 and +0.029 on seeds 4–6; only seeds 1–3 were
  run again, and they give +0.002. At the 32-row replay's spread (sd 0.037), showing +0.014 at t = 2 takes
  about 30 seeds.
- **Sampled rows are behind early.** Over steps 100–200 the sampled graph is 0.028 below the 32-row replay on
  held-out tools on all three seeds (−0.029, −0.014, −0.041) and 0.011 below KD, where the two exact-value
  graphs are above KD (+0.017 the 32-row replay, +0.014 exact rows). From step 300 its gap to the 32-row
  replay is −0.012 (+0.024, −0.044, −0.017), inside the noise. On seen tools the three graphs do not differ at
  either stage.
- **The size of the graph gradient is not what sets the sampled graph apart.** The 32-row replay has the
  sampled graph's larger gradient (graph / KD norm over steps 451–600: 1.88; sampled 2.02; exact 1.32) with the
  exact loss value (graph loss over those steps 0.0077; exact 0.0065; sampled 0.0103), and it tracks the exact
  runs. The sampled graph's difference is its row values: an estimate of the row scored against the exact
  target (loss inflated 1.3–1.6×, block above).
- **KD's learning rate stays at 1e-5.** 2e-5 is worse at every eval of every seed (−0.075 held-out, −0.041
  seen); 5e-6 is level (+0.007 / −0.007, sd 0.04).
- **Rerun noise.** A run repeated with the same seed is bit-identical up to some step and drifts after it.
  First step whose KD loss differs between the two machines: KD seeds 1–3 at 58, 316, 103; sampled graph seeds
  1–3 at 597, 37, 14 (the Dec 5 repeat on one machine: after step 450). The window means then differ by sd
  0.010 held-out / 0.007 seen for KD (mean +0.001 / −0.001) and for the sampled graph by 0.000 / 0.000,
  −0.013 / −0.020 and −0.002 / −0.025. A one-seed difference under ~0.02 is inside this.
- **Cost on this host** (python-bound: ~45% slower per graph step than the Dec 5 host, $0.51/h against
  $0.71/h, so about the same per run). Exact rows 84 min a run (7.1 s of student graphs a step), 32-row replay
  31 min (2.6 s), sampled 8 + 24 22.6 min (1.8 s), KD 3.5 min. A fresh machine was training 12 min after it
  was rented (2 min 39 s of it the restore from B2).
- Open: which graph the next runs use (the 32-row replay keeps the exact loss at 1.4× the sampled graph's
  time), and whether the held-out comparison is worth the seeds it needs. Not run: graph weight 1.5 and 6 on
  the sampled graph, 4 + 12 members.

**The full adjacency matrix, one run** (Dec 6, seed 1; a third rented RTX 5090 at $0.691/h; commit 256e2c1;
`--graph-rows all --graph-replay-rows 128 --lambda-graph 15 --offload-teacher`). Every position node's row
and the output node's row are scored: 47–150 nodes a graph, so 4,700–15,000 target neurons against 200 for
the two-row loss. The loss is the mean JSD over rows. The weight is 15 because at 3 the all-rows gradient
was 1.5–2.5 where the two-row runs had 7.9–9.5; the graph / KD gradient ratio was 0.31 over steps 1–50 (two
rows, exact: 0.23) and 2.0 at the end (1.4).

| Seed 1, evals at steps 300–600 | Held-out | Seen |
|---|---|---|
| KD, Dec 5 host / overnight host / this host | 0.5585 / 0.5703 / 0.5186 | 0.6720 / 0.6775 / 0.6714 |
| Two rows, exact | 0.5375 | 0.6643 |
| Two rows, 32 replayed | 0.5423 | 0.6826 |
| Two rows, 8 + 24 sampled members | 0.5665 | 0.6958 |
| **Every row (full matrix)** | **0.5714** | **0.6774** |

- **No advantage for the full matrix that one seed can show.** It sits at the top of KD's own range on
  held-out tools and at KD's level on seen tools, below the two cheaper two-row runs there.
- **Rerun noise is larger than the block above says.** KD seed 1 on three hosts: 0.5186, 0.5585, 0.5703
  held-out (this host's run departs from the Dec 5 run at step 15); seen stays within 0.006. A one-seed
  held-out difference under ~0.05 is inside this.
- **Cost:** 2 h 53 min ($2.0), against 31 min for the 32-row replay on the previous host. Teacher targets
  are uncached for the first ~150 steps (~30 s a step), then 15 s a step.
- **The graph loss falls on every row either way.** On 153 held-out decision graphs, mean JSD over all rows:
  untrained student 0.0255, KD 0.0310, two rows (32 replayed) 0.0179, full matrix 0.0131. KD alone moves
  the student away from the teacher's graph here; training two rows moves the other rows most of the way
  (0.0304 → 0.0178, against 0.0129 when they are trained directly).

**Where the full-matrix step goes** (`prof_train.py`, 4 graphs a step, 5 steps after a warm-up). 15.3 s:
first pass 12.8 s (the batched backward 10.7 s, edges from gradients 1.5 s, forwards 0.4 s), replay of 128
rows 2.0 s. The backward is bound by compute, not by launch overhead: 498 chunks of 16 rows take 19 ms each
and 265 chunks of 32 take 40 ms.

| Variant | Graph step, s |
|---|---|
| first-pass chunk 8 / 16 / 32 (default) / 64 / 128 (the last with the batched product) | 15.9 / 14.2 / 15.3 / 18.5 / 22.7 |
| edges from gradients as one batched product (chunk 32; equal to 1.4e-6) | 14.1 |
| replay with a shared forward (same time, peak memory 12.8 GB instead of 19.2 GB) | 15.3 |
| replay in chunks of 8 | 17.8 |

Nothing exact is worth more than ~8%; the lever is the number of rows.

**What the teacher's full-matrix graphs look like** (283 cached training graphs). A node's input is 71% other
nodes, 19% its own position, 10% token embeddings. Rows are peaked but not sparse: the top source holds 14%
of the other-node weight (uniform would be 2.6%), the top 5 hold 45%; 47% of edges are under 1% of their row
and hold 10% of the weight. The strong edges make sense: argument name ← tool name (`percent` ← `_tip` 0.34),
a copied token ← its source (0.053 against 0.017 by chance; the top source in 26% of 738 rows), the decision
token ← the tokens its answer comes from (numbers 0.082 against 0.031, looked-up words 0.053 against 0.017,
in the top 3 for 68–69%), and multi-hop chains are visible. Section markers (`Tools`, `Context`, `Request`,
`Call`, and their colons) take 27% of all node-to-node weight.

**Which edges differ, and which distance flags a wrong decision** (`graph_distance --dump-graphs`,
`graph_edges.py`, `graph_edges_ci.py`, `cut_hits.py`; 50 held-out problems = 153 decision graphs; seed-1
students: untrained, KD (this host's weak run), two rows 32 replayed, full matrix; outputs in
`diagnostics/graph_edges_s1.txt` and `graph_edges_ci_s1.txt`, dumps on B2).

Relative difference Σ|t − s| / Σ(t + s) and share of the all-rows loss, by the kind of source token:

| Source | Teacher weight | Untrained | KD | Two rows | Full matrix |
|---|---|---|---|---|---|
| section marker | 0.200 | 0.20 (22% of loss) | 0.26 (29%) | 0.12 (12%) | 0.10 (12%) |
| punctuation | 0.132 | 0.16 (12%) | 0.19 (12%) | 0.16 (16%) | 0.13 (15%) |
| own position | 0.225 | 0.12 (12%) | 0.13 (11%) | 0.10 (11%) | 0.09 (12%) |
| other content | 0.333 | 0.19 (38%) | 0.19 (33%) | 0.17 (41%) | 0.14 (42%) |
| output node (all positions) | 0.007 | 0.80 (7%) | 0.81 (6%) | 0.72 (9%) | 0.67 (11%) |

- **Filler edges are not the ones that already match.** Marker edges are where the KD student differs most
  (it gives markers 0.140 of the weight, the teacher 0.200), and on the decision token's row the filler-only
  distance is 0.068 against 0.041 for content. Graph training fixes them first: afterwards markers are the
  best-matched kind and content the worst.
- **Large edges are not better matched than small ones** before graph training (relative difference 0.20–0.22
  in every weight bin for the KD student).
- **96% of the all-rows loss is on rows other than the decision token's and the output node's** (KD student: Tools
  section 24%, Context 38%, Request 25%, Call 9%, decision token 2%, output node 2%).

AUC of each distance for a wrong decision (teacher-forced next token; 25–31 of 153 wrong per trained
student, 21–28 of them looked-up words), mean of the three trained students, bootstrap over decisions:

| Distance | AUC (95%) | Within decision kind | Untrained student |
|---|---|---|---|
| Output row from the last token, content sources only | 0.76 (0.68–0.83) | 0.69 | 0.88 |
| Output row from the last token | 0.69 (0.61–0.76) | 0.62 | 0.86 |
| Decision row, content sources only | 0.65 (0.55–0.73) | 0.61 | 0.91 |
| Decision row | 0.55 (0.46–0.63) | 0.53 | 0.90 |
| Every row, equal weight (the trained full-matrix loss) | 0.53 (0.45–0.61) | 0.54 | 0.71 |
| Every row, weighted by influence on the decision | 0.53 (0.45–0.61) | 0.53 | 0.88 |
| Output (all positions) + decision (the trained two-row loss) | 0.49 (0.41–0.58) | 0.48 | 0.77 |
| Output row from all positions | 0.46 (0.38–0.54) | 0.48 | 0.33 |
| Decision row, the teacher's 10 largest sources | 0.43 (0.35–0.51) | 0.41 | 0.85 |
| Decision row, filler sources only | 0.36 (0.29–0.43) | 0.34 | 0.74 |

("Content only" drops the row's own position, section markers and punctuation as sources and renormalises.
Content-only minus the whole decision row: +0.10, interval +0.06 to +0.14.)

- **Both trained losses are at chance for the student's errors**; the filler part of a row is below chance,
  and the content part carries what signal there is. Keeping the teacher's largest edges is worse than
  keeping the whole row, because the largest edges are mostly markers.
- **The output node should come from the last token.** Taken from all positions, 96% of its neurons sit
  elsewhere (73% more than 20 tokens back); its row puts 24% on the first two tokens and 35% on markers,
  reads the answer's source tokens at chance (0.022 against 0.016, top 3 in 7%), moves 0.031 between two
  decisions of one prompt (the decision row moves 0.078), and as a source column it is 0.7% of the teacher's
  weight but 6–11% of the full-matrix loss. Taken from the last token it reads the answer's source tokens at
  3× chance (0.049; top 3 for 86% of numbers and 74% of words), moves 0.086 between decisions, and is the
  distance that tracks errors best. Its teacher row is nearly the decision token's row (JSD 0.003, 19 of 100
  neurons shared), so it is a second choice of members for the same row rather than a new one.
- Caveats: one seed's students, a hand-written filler list for this prompt format, and a distance that flags
  errors is not yet a loss whose gradient fixes them. Not trained yet: the last-token rows with content
  sources only.

**An automatic filler mask on the last-token rows** (Dec 6 evening, seeds 1–3; a fourth rented RTX 5090 on a
Ryzen 7 7800X3D at $0.49/h; commit dd8f285; `--graph-filler-frequency 0.75 --output-node-positions last
--graph-replay-rows 32 --lambda-graph 5`). A token string found in at least 75% of the training examples
(prompt + answer) is filler; the decision token's row and the output node's row are compared only on the other
tokens' nodes, renormalised, without the last position's own node or the output node. On toolcall_ctx2 the
frequencies have a gap: 14 format tokens at 0.84–1.00 (`Tools`, `Context`, `Request`, `Call`, `:`, `.`, `,`,
`)`, `);`, the two newline forms, `'s`, ` is`, `<|im_end|>`), then ` manager` at 0.53–0.65 and tool-name
prefixes such as ` get` / ` set` near 0.5, so 0.75 gives the same list for every training subset. Offline
(`filler_mask_check.py`, frequencies from the held-out prompts) the automatic mask flags a wrong decision as
well as the hand list: decision row 0.66–0.68 against 0.65, last-token output row 0.78–0.79 against 0.76.
Weight 5 because at 3 the masked gradient was ~0.6× the unmasked two-row one.

| Steps 300–600, held-out / seen | Seed 1 | Seed 2 | Seed 3 | Mean | Minus KD (sd) |
|---|---|---|---|---|---|
| KD | 0.5674 / 0.6895 | 0.5532 / 0.6898 | 0.5294 / 0.6055 | 0.5500 / 0.6616 | |
| Masked rows, output node last | 0.5277 / 0.7083 | 0.5883 / 0.7389 | 0.4932 / 0.6682 | 0.5364 / 0.7051 | −0.014 (0.042) / **+0.044** (0.023) |
| Unmasked rows, output node last (weight 3) | 0.5312 / 0.6778 | 0.5694 / 0.7148 | 0.5300 / 0.6471 | 0.5435 / 0.6799 | −0.007 (0.027) / +0.018 (0.027) |

- **Seen tools: the mask is worth +0.025 over the unmasked rows on every seed** (+0.031, +0.024, +0.021; sd
  0.005) and +0.044 over KD (3 of 3). **Held-out tools: no gain from either** (inside seed noise).
- The masked loss falls 0.019 → 0.0016 on the training prompts while the unmasked loss on the same rows stays
  at 0.036 → 0.032: the student learns the content routing and leaves the filler edges alone.
- **The content routing transfers to held-out prompts only in part** (153 held-out decisions; KD reruns that
  keep their weights, seeds 1–2). Distance on content sources: untrained 0.048, KD 0.038 / 0.035, masked 0.015 /
  0.014 / 0.014, against 0.0016 on the training prompts. Single decisions right given the gold prefix: KD
  0.78 / 0.79, masked 0.84 / 0.85 / 0.81; whole-call held-out accuracy does not follow. The content distance
  still flags the masked students' errors (AUC 0.73–0.84; whole rows 0.40–0.42).
- The control differs from the masked arm in weight (3 against 5) as well as the mask. 31–33 min a graph run,
  KD 3.5 min.

**Scrambled target and the weight confound** (Dec 7, seeds 1–3; a fifth rented RTX 5090, 7800X3D, $0.49/h;
commit d5d36f7; steps 300–600, held-out / seen).

| Run | Seed 1 | Seed 2 | Seed 3 | Mean | Minus this machine's KD |
|---|---|---|---|---|---|
| KD (`kd-fp32-m4`) | 0.5383 / 0.6634 | 0.5908 / 0.6866 | 0.5474 / 0.6295 | 0.5588 / 0.6598 | |
| Masked rows, **scrambled** target, weight 5 | 0.2198 / 0.5285 | 0.1655 / 0.5545 | 0.1763 / 0.4842 | 0.1872 / 0.5224 | −0.372 / −0.138 |
| Unmasked rows, output node last, weight 5 | 0.4900 / 0.6643 | 0.5731 / 0.7054 | 0.5651 / 0.6620 | 0.5427 / 0.6772 | −0.016 / +0.017 |
| (Dec 6) masked rows, real target, weight 5 | 0.5277 / 0.7083 | 0.5883 / 0.7389 | 0.4932 / 0.6682 | 0.5364 / 0.7051 | −0.022 / +0.045 (sd 0.007) |

- **The target's content matters.** With each teacher row permuted (`--scramble-teacher-graph`) the same loss
  at the same weight costs 0.37 held-out and 0.14 seen; the real target is +0.35 / +0.18 above it on every
  seed. The scrambled loss trains (0.126 → 0.069) and pulls the student away from the real graph (0.048 →
  0.086). So the term is not a generic regulariser, and a wrong routing target is actively harmful.
- **The seen-tool gain of the mask is not the weight.** Unmasked rows give +0.017 at weight 5 and +0.018 at
  weight 3; masked rows are +0.028 above the unmasked rows at equal weight (+0.044, +0.034, +0.006).
- Held-out: no arm is above KD. KD itself moved +0.009 held-out / −0.002 seen between the two machines (per
  seed sd 0.034 / 0.025).

**Where the held-out errors are** (153 held-out decisions with the gold prefix, `cut_hits_mask.json`; KD
reruns of seeds 1–2, masked seeds 1–3). Numbers 1.00 for every model; one-hop context lookups KD 0.83–0.92,
masked 0.92–1.00; the first tool-name token KD 0.90–0.94, masked 0.86–0.90; **two-hop lookups through
"X's manager" (52 decisions): teacher 0.94, KD 0.48–0.52, masked 0.58–0.71.** Nearly all remaining errors are
two-hop lookups, and that is where the masked graph loss helps. Not yet split that way: the 500-problem
accuracy.

**Do two-hop decisions need more rows than the last token's?** (`src/experiments/hop_rows.py` on the all-rows
dump, 52 two-hop held-out decisions, seed 1, no training.) Edges are total effects, so the teacher's decision
row itself reads the chain: bridge name 0.060 of its content weight, answer token 0.055, the request's
"manager" 0.085. The request tokens' rows read the bridge and subject names (the first hop). Two-hop
decisions right: KD 0.52, two rows 0.63, full matrix 0.60 (unmasked), so training every row did not help
more. In the KD student the request rows' content distance flags two-hop errors better than the decision row
(AUC 0.76 against 0.59, 25 errors). That motivated `--graph-source-rows K` (9fb2d97): with the mask, also
score the rows of the K content tokens the teacher's decision row reads most (chosen from the teacher's
graph, not the prompt format); the last-token rows keep half of the loss.

**Graph weight, schedule and source rows on the masked loss** (Dec 7–8, a sixth rented RTX 5090, 7800X3D,
$0.51/h; commits 6cfdce8 and 9fb2d97; steps 300–600, held-out / seen, each minus the same machine's KD
`kd-fp32-m5` on the same seed).

| Run | Seeds | Mean | Minus KD, held-out | Minus KD, seen |
|---|---|---|---|---|
| KD | 1–6 | 0.5748 / 0.6759 (seeds 1–3: 0.5594 / 0.6619) | | |
| Masked, weight 5, **graph term off after step 150** (`--graph-stop-step 150`) | 1–6 | 0.6067 / 0.7149 | **+0.032** (sd 0.034; −0.020, +0.070, +0.038, +0.030, +0.009, +0.063) | **+0.039** (sd 0.026; −0.005, +0.045, +0.075, +0.031, +0.046, +0.042) |
| Masked, weight 2, all steps | 1–3 | 0.5756 / 0.7006 | +0.016 (sd 0.043) | +0.039 (sd 0.022) |
| Masked, weight 5, plus 6 source rows, all steps | 1–3 | 0.5676 / 0.7114 | +0.008 (sd 0.048; −0.046, +0.044, +0.026) | +0.050 (sd 0.027) |
| (Dec 6) masked, weight 5, all steps, against `kd-fp32-m3` | 1–3 | 0.5364 / 0.7051 | −0.014 (sd 0.042) | +0.044 (sd 0.022) |

- **Stopping the graph term at step 150 is the first setting above KD on held-out tools**: +0.032 over six
  paired seeds, 5 of 6 positive, standard error 0.014 (t ≈ 2.3, short of p 0.05 two-sided with 5 degrees of
  freedom). The seen gain is kept (+0.039, 5 of 6, t ≈ 3.7). The masked loss is 0.03 at the start and 0.009
  at step 150; run to step 600 it reaches 0.002–0.004 on the training prompts.
- The order full weight all steps (−0.014) < weight 2 (+0.016) < early stop (+0.032) fits the reading that
  the late graph steps fit the 100 training prompts' graphs at the cost of held-out tools. The three-seed
  arms cannot be separated from each other.
- Source rows (all 600 steps): the largest seen gain, no held-out gain. Not yet run with the early stop.
  66 minutes a run against 17–18 (the teacher's target holds every row).

**Stop-step sweep and source rows with the early stop** (Dec 8, a seventh rented RTX 5090, 7800X3D, $0.51/h;
commit 2aadf23; masked loss, weight 5, seeds 1–3; steps 300–600, held-out / seen, minus this machine's KD
`kd-fp32-m6` on the same seed).

| Graph term off after step | Mean | Minus KD, held-out | Minus KD, seen |
|---|---|---|---|
| KD | 0.5478 / 0.6574 | | |
| 75 | 0.5906 / 0.6857 | +0.043 (+0.011, +0.047, +0.070) | +0.028 (−0.007, +0.027, +0.065) |
| 150 (`stop150b`) | 0.5934 / 0.7133 | +0.046 (+0.005, +0.070, +0.062) | +0.056 (+0.040, +0.037, +0.090) |
| 300 | 0.5816 / 0.7069 | +0.034 (+0.019, +0.053, +0.029) | +0.050 (+0.043, +0.034, +0.072) |
| 150, plus 6 source rows | 0.6063 / 0.7038 | **+0.059** (+0.030, +0.070, +0.075) | +0.047 (+0.019, +0.044, +0.076) |

- **Every early-stop arm is above KD on held-out tools on every seed** (12 of 12). Stop at 150 pooled with the
  six pairs above: nine seed pairs on two machines (seeds 1–3 appear on both), **+0.036 held-out** (sd 0.033,
  8 of 9, t ≈ 3.3) and **+0.045 seen** (sd 0.027, 8 of 9, t ≈ 5.0).
- The stop step is not sharp: 75, 150 and 300 are within three-seed noise of each other on held-out; 75 keeps
  less of the seen gain. Only running the graph term to step 600 loses the held-out gain (−0.014).
- Source rows with the early stop have the highest held-out mean (+0.059, +0.013 over the two-row loss at the
  same stop step, three seeds: not separable). 24 minutes a run against 11.
- **Per decision** (`diagnostics/cut_hits_stop_n200.json`, 613 decisions of 200 held-out problems, gold
  prefix; weights of seed 1 for every arm, later seeds were pruned before the eval). Two-hop lookups (179):
  teacher 0.950, KD 0.525, stop 75 0.531, stop 150 0.581, stop 300 0.598, source rows 0.553 (stop 75 seed 2:
  0.637 against KD 0.531). One-hop (46): KD 0.935, graph arms 0.935–0.978. Tool-name tokens (219): KD 0.954,
  graph arms 0.927–0.954. Numbers and copies 1.00. The gain is on the two-hop lookups; on one seed the source
  rows do not add to it.

**Source rows against two rows, and the scrambled control, at stop 150** (Dec 8, an eighth rented RTX 5090,
7800X3D, $0.51/h; commit 5eef1a8; masked loss, weight 5, graph term off after step 150; seeds 4–6 against
this machine's KD `kd-fp32-m7`; steps 300–600, held-out / seen). The disk filled late in the queue (step
checkpoints were not cleaned between runs); seed 6 of the source-rows and scrambled arms were rerun clean.

| Run | Seed 4 | Seed 5 | Seed 6 | Mean | Minus KD |
|---|---|---|---|---|---|
| KD | 0.6155 / 0.7111 | 0.5909 / 0.6769 | 0.5612 / 0.6792 | 0.5892 / 0.6891 | |
| Two rows | 0.6289 / 0.7426 | 0.6352 / 0.7060 | 0.5989 / 0.7202 | 0.6210 / 0.7229 | +0.032 / +0.034 |
| Two rows + 6 source rows | 0.6749 / 0.7458 | 0.6774 / 0.7374 | 0.6311 / 0.7302 | 0.6611 / 0.7378 | **+0.072** / +0.049 |
| Two rows, **scrambled** target | 0.5206 / 0.6800 | 0.4906 / 0.6505 | 0.4178 / 0.6292 | 0.4764 / 0.6532 | −0.113 / −0.036 |

Pooled over seeds 1–6 (seeds 1–3 against `kd-fp32-m6`, 4–6 against `kd-fp32-m7`, each on its own machine):

| | Held-out | Seen |
|---|---|---|
| Two rows minus KD | +0.039 (sd 0.026, 6 of 6, t 3.7) | +0.045 (sd 0.023, 6 of 6, t 4.8) |
| Source rows minus KD | **+0.065** (sd 0.019, 6 of 6, t 8.3) | +0.048 (sd 0.020, 6 of 6, t 5.9) |
| Source rows minus two rows | **+0.027** (sd 0.017, 6 of 6, t 3.8; +0.025, +0.001, +0.013, +0.046, +0.042, +0.032) | +0.003 (4 of 6) |

- With the Dec 7 pairs, two rows minus KD is +0.035 held-out over 12 seed pairs on three machines (11 of 12,
  t 4.2) and +0.042 seen (11 of 12, t 6.2).
- **The source rows add held-out accuracy on top of the two rows** (every seed) and nothing on seen tools.
  Scoring the hop before the decision is what the multi-hop concern predicted would matter; it does, once the
  graph term stops early.
- **The scrambled target loses 0.11 held-out and 0.04 seen** with the same 150 steps at the same weight, so
  the early-stop gain is the teacher's routing and not 150 steps of some extra gradient.
- Per decision (613 decisions of 200 held-out problems, `diagnostics/cut_hits_ctl_n200_s{4,5,6}.json`; KD and
  two-row weights of seed 6 and scrambled weights of seed 5 lost to the full disk). Two-hop lookups (179),
  teacher 0.950: seed 4 KD 0.648, two rows 0.659, source rows 0.709, scrambled 0.553; seed 5 KD 0.570, two
  rows 0.659, source rows 0.676; seed 6 source rows 0.676, scrambled 0.514. One-hop and tool-name decisions
  are within ±0.04 of KD for the real-target arms.
- Current recipe: mask at frequency 0.75, weight 5, last-token rows plus 6 source rows, graph term off after
  step 150. 24–28 minutes a run against 8 for KD.

**Picking decision tokens, source tokens and the loss form without the prompt format** (Dec 8–9, offline, a
ninth rented RTX 5090, $0.51/h; no training run except one recipe student for the dumps). Scripts:
`token_scores.py`, `routing_signal.py`, `paired_seeds.py`, `decision_rules.py` (all under `src/experiments/`).
Data: `diagnostics/token_scores_{unseen,seen}.json` (every answer token of 500 problems),
`cut_hits_an_n200.json`, an all-rows graph dump at the 613 hand-rule decisions of 200 held-out problems and a
two-row dump at every answer token of 60 problems (734 tokens), each with the untrained student and KD seeds
4 and 5 (`kd-fp32-m7`). A setting is judged by whether the teacher–student graph distance is larger where the
student's token is wrong. Three readings: AUC over all decisions, AUC within decision kind (tool name / number
/ copy / one-hop / two-hop, pooled), and a **paired test**: on the 67 decisions one KD seed gets right and the
other wrong (58 of them two-hop), how often the wrong seed is farther from the teacher (chance 0.50 ± 0.06).
The paired test holds the decision fixed, so difficulty cancels; it is the one to trust. Teacher content mass
alone (no student involved) has AUC 0.83 for student errors, so the unpaired AUCs partly measure difficulty.

*Decision tokens* (500 held-out problems, 6,454 answer tokens; the hand rule keeps 3.07 a problem and covers
90% of the KD student's wrong tokens; the rest are 33 `,` errors):

| Score of a token | AUC for "hand-rule token" | AUC for "KD student wrong" |
|---|---|---|
| Untrained student's KL to the teacher | 0.67 | 0.73 |
| Prompt swap (teacher's KL between the real prompt and another problem's prompt, same answer prefix) | 0.93 | 0.78 |
| min(prompt swap, untrained-student KL) | 0.88 | 0.87 |
| Current student's KL to the teacher | 0.80 | 1.00 |

- Top-3 a problem by the min score covers 83% of wrong tokens, top-4 88%. On the 734-token dump a threshold
  of 1.0 on the min score keeps 3.08 tokens a problem (hand rule 3.17), covers 72% / 96% of the two seeds'
  wrong tokens (hand rule 78% / 100%), and the graph distance separates wrong from right on the kept tokens
  as well as on the hand-rule tokens (output row AUC 0.74 / 0.82 against 0.71 / 0.80). So a rule that never
  sees the format picks about the same tokens with about the same signal.
- Using the current student's KL: wrong tokens have median KL 5.6, right tokens' 99th percentile is 0.43.
  A threshold of 0.5 (τ 2) keeps 0.7–0.8 tokens a problem, 44–47% of them wrong, and covers 96–100% of the
  wrong tokens. The worry that KL also keeps "the student just thinks differently" tokens is real but small
  here: 139 of 350 tokens above KL 0.1 are student-right; 39% of the KL mass at τ 2 sits on student-right
  tokens (14% at τ 1). The teacher is wrong on 31 of 6,454 tokens and the student is right on 21 of those, so
  teacher-wrong positions should be skipped. For chain-of-thought answers this worry is larger (parked).
- Graphs at every answer token put 96% of the trained loss on tokens the student already gets right; the
  hand rule or the min-score rule bring that to 90%, the student-KL threshold would bring it near 50%.

*Source tokens* (which columns a row is compared on; 613 decisions, KD seed 4 / seed 5):

| Source rule, decision row, JSD | AUC | Within kind | Two-hop |
|---|---|---|---|
| Whole row | 0.40 / 0.39 | 0.44 / 0.41 | 0.51 / 0.49 |
| Frequency mask (trained) | 0.73 / 0.68 | 0.60 / 0.52 | 0.69 / 0.61 |
| Share variability, cv > 0.8 (format-free) | 0.72 / 0.71 | 0.60 / 0.55 | 0.65 / 0.61 |
| Untrained-student surprisal > 1 | 0.46 / 0.45 | 0.47 / 0.45 | 0.55 / 0.54 |
| Teacher's top-10 sources | 0.20 / 0.17 | 0.29 / 0.26 | 0.31 / 0.30 |

- **Share variability replaces the frequency mask.** A token string whose share of the teacher's decision row
  barely changes from prompt to prompt (coefficient of variation ≤ 0.8 over the graphs it appears in, judged
  only if it is in ≥ 20% of them) is dropped. It agrees with the frequency mask (AUC 0.94 for
  filler-versus-content) and gives the same error signal, also in the paired test (output row 0.61 with either
  mask; with cubed shares 0.73 with either). It needs teacher graphs only. Surprisal does not work.
- **Why the teacher's top-k sources are inverted.** Two things. Unmasked, the top-10 are 59% filler on
  decisions the student gets right and 39% on the ones it gets wrong, and the filler columns disagree more
  where the student is right (AUC 0.23–0.26): filler disagreement is a difference in style, largest on easy
  decisions. Masked, the teacher's top-3/5/10 content sources are still inverted (paired 0.28–0.39): a wrong
  student matches the teacher on the sources the teacher reads and errs by reading a source the teacher does
  not, which a teacher-chosen column set cannot see. Taking the union of the teacher's and the student's top-3
  turns it around (paired 0.69 decision row, 0.72 output row).
- Source rows alone do not flag errors (within kind 0.47–0.57 for 3 to all source rows), although training on
  them adds +0.027 held-out. Offline flagging and training value are not the same thing; nothing here
  replaces a run.

*Loss form* (masked; paired test, then within-kind AUC averaged over the two seeds):

| | Decision row | Output row |
|---|---|---|
| JSD (trained) | 0.46, 0.56 | 0.61, 0.66 |
| KL | 0.54, 0.54 | 0.60, 0.64 |
| L1 | 0.46, 0.52 | 0.51, 0.61 |
| Shares squared, then JSD (MCD's weighting) | 0.57, 0.61 | 0.69, 0.73 |
| Shares cubed, then JSD | 0.57, 0.67 | 0.73, 0.76 |
| Shares to the 4th, then JSD | 0.64, 0.70 | 0.76, 0.77 |
| Union of both models' top-3 sources, JSD | 0.69, 0.68 | 0.72, 0.74 |
| KD loss at the token (reference) | 0.96 | |

- **The trained decision-row loss does not tell a wrong seed from a right one on the same decision** (0.46);
  the output row does a little (0.61). Sharpening the shares before normalising (a power of 2–4, or keeping
  only the top sources of either model) lifts both rows, the output row to 0.73–0.76. This is the one clear
  lead for the loss: the routing signal is in the few dominant sources and JSD over ~60 content columns
  dilutes it.
- L2 is worse than JSD (unpaired 0.53 / 0.52 against 0.73 / 0.68). Wasserstein over source position is below
  chance (0.41 / 0.34): position distance is not meaningful between our nodes. MCD's single distribution over
  every row with top-k edges is at chance unmasked (0.41–0.48) and 0.54–0.56 masked with 1,000 edges: one
  distribution over all rows lets the many non-decision rows dominate. Of MCD's loss, only the squared
  weights carry over.
- Every reading is of a KD student's graphs after training; none says what a gradient on the sharpened loss
  does. Candidate runs: (1) cubed shares on the scored rows; (2) cv mask + min-score decision tokens in place
  of the two format rules; (3) decision tokens by the current student's KL. Not run yet.

**Format-free rules, sharpening and graphs per step in training** (Dec 9, a tenth rented RTX 5090, 7800X3D,
$0.494/h; commits 4bbef54, c482976; seeds 4–6 against this machine's KD `kd-fp32-m8`; weight 5, 6 source
rows, graph term off after step 150; steps 300–600, held-out / seen). New flags: `--graph-position
scored-tokens` (decision tokens where min(teacher prompt-swap KL, untrained-student KL) > 1 and the teacher
is right), `--graph-filler-variability 0.8` (source mask from the teacher's graphs), `--graph-row-power`
(shares raised to a power before the distance), `--n-graph-problems` (graph term on whole problems of the
batch, every decision token of each), `--track-token-kl`.

| Run | Seed 4 | Seed 5 | Seed 6 | Mean | Minus KD |
|---|---|---|---|---|---|
| KD | 0.6155 / 0.7111 | 0.5929 / 0.6655 | 0.5592 / 0.6780 | 0.5892 / 0.6849 | |
| Recipe: hand tokens, frequency mask, 4 graphs a step | 0.6605 / 0.7491 | 0.6606 / 0.7346 | 0.6105 / 0.7063 | 0.6438 / 0.7300 | +0.055 / +0.045 |
| Scored tokens, frequency mask | 0.6954 / 0.7535 | 0.6234 / 0.7083 | 0.6180 / 0.7137 | 0.6456 / 0.7252 | +0.056 / +0.040 |
| Scored tokens, variability mask | 0.6495 / 0.7377 | 0.6165 / 0.6994 | 0.6549 / 0.7308 | 0.6403 / 0.7226 | +0.051 / +0.038 |
| … shares cubed | 0.6571 / 0.7183 | 0.6148 / 0.7045 | 0.6174 / 0.7102 | 0.6297 / 0.7110 | +0.041 / +0.026 |
| … 4 whole problems a step (~10 graphs) | 0.6871 / 0.7520 | 0.6345 / 0.7118 | 0.6222 / 0.7152 | 0.6479 / 0.7264 | +0.059 / +0.042 |
| … 16 whole problems a step (~42 graphs) | 0.6492 / 0.7483 | | | | +0.034 / +0.037 |

- **The format-free rules hold the gain.** Every arm is above KD on every seed, held-out and seen; the arms
  differ from each other by less than their seed spread (sd 0.012–0.039 on three seeds), so none is shown
  better than another. The score rule picks 260 tokens on the 100 training problems, the hand rule 277, 191
  in common. The variability mask on the training graphs has 33 strings; besides the template it holds four
  person names (' Kim', ' Ivy', ' Sol', ' Wes') and a few tool-signature words, which did not cost accuracy.
- **Sharpening did not help in training** (+0.041 / +0.026, the lowest arm), against the offline lead. The
  cubed loss is ~7 times larger at the same weight (0.081 against 0.012 at step 75; graph gradient 4.7 times
  the KD gradient before the clip, against 0.4), so the arm also tests a much heavier graph term; a
  weight-matched run would separate the two. Not pursued.
- **More graphs a step does not add.** About 10 graphs a step (4 whole problems) is +0.059 / +0.042, the same
  as 4 random tokens; about 42 graphs (16 problems, one seed) is +0.034 / +0.037, inside the seed range. The
  term costs 4 s a step at 4 graphs, 10 s at ~10, 45 s at ~42 (runs of 17, 37 and 99 minutes).
- **The current student's KL cannot pick decision tokens during training** (`--track-token-kl`, per answer
  token of the KD batch, τ 2). Tokens a problem with KL > 0.5: 10.1 at step 0 (26% of them decision tokens),
  3.0 over steps 5–15, 0.9 over steps 20–30 (4–16% decision tokens), none from step 50. The student fits the
  100 training problems before the routing it lacks on held-out prompts shows up as training-set KL. The
  graph arms follow the same curve.
- Recipe going forward: scored decision tokens, variability mask, 6 source rows, plain JSD, weight 5, graph
  term off after step 150, graph term on 4 whole problems a step. Weights of the three seeds and of the KD
  seeds are on B2 for the outside-dataset test.

**Outside the training distribution** (Dec 9, an eleventh rented RTX 5090, about 50 minutes; commits 99a5fe0,
0c5a2db; evaluation only). The three GRAD students of the format-free recipe (`grad-m8-sc-var-g4`, seeds 4–6)
against their KD twins (`kd-fp32-m8`), the teacher and the untrained student.
`experiments/make_transfer_sets.py` writes the sets, `experiments/external_eval.py` scores them;
`diagnostics/external_eval_m8.json`. Means of three seeds; the last column is GRAD minus KD per seed.

| Set (n) | Teacher | Untrained | KD | GRAD | GRAD − KD (seeds 4, 5, 6) |
|---|---|---|---|---|---|
| toolcall_ctx2, seen tools (500) | 0.990 | 0.000 | 0.683 | 0.730 | +0.054 +0.050 +0.036 |
| toolcall_ctx2_unseen (500) | 0.954 | 0.000 | 0.586 | 0.647 | +0.068 +0.056 +0.058 |
| Every lookup two hops, seen tools (500) | 0.946 | 0.000 | 0.331 | 0.417 | +0.054 +0.104 +0.098 |
| Every lookup two hops, held-out tools (500) | 0.914 | 0.000 | 0.347 | 0.443 | +0.086 +0.086 +0.114 |
| Three hops, seen tools (500) | 0.180 | 0.000 | 0.184 | 0.197 | +0.020 +0.000 +0.020 |
| Three hops, held-out tools (500) | 0.208 | 0.000 | 0.207 | 0.229 | +0.040 +0.010 +0.016 |
| Unseen cities / people / owners, held-out tools (500) | 0.940 | 0.000 | 0.573 | 0.629 | +0.076 +0.070 +0.024 |
| Eight listed tools, held-out tools (500) | 0.922 | 0.000 | 0.509 | 0.571 | +0.072 +0.040 +0.074 |
| BFCL simple (332): function / whole call | 0.997 / 0.449 | 0.813 / 0.000 | 0.998 / 0.450 | 0.991 / 0.450 | −0.007 / 0.000 (means) |
| BFCL multiple (162): function / whole call | 0.969 / 0.506 | 0.512 / 0.000 | 0.938 / 0.453 | 0.920 / 0.447 | −0.019 / −0.006 |
| BFCL live multiple (915): function / whole call | 0.906 / 0.260 | 0.280 / 0.006 | 0.598 / 0.157 | 0.561 / 0.163 | −0.037 / +0.006 |
| GSM8K (300), chat prompt | 0.700 | 0.430 | 0.077 | 0.061 | −0.007 −0.067 +0.027 |
| SVAMP (300), chat prompt | 0.810 | 0.500 | 0.111 | 0.114 | −0.003 +0.000 +0.013 |

- The tcx sets keep the training prompt format and change one thing each. toolcall_ctx2 itself was generated
  with every referable value looked up and 60% of lookups two-hop, so "ctx2 mix" below means that.
- **The gain carries to every variant of the task**, every seed: largest where every lookup is two-hop
  (+0.085 seen tools, +0.095 held-out tools, against +0.047 / +0.061 on the standard sets), and it holds with
  entities never seen in training (+0.057) and with eight listed tools (+0.062).
- **Three hops: the teacher cannot do it** (0.18–0.21; it was trained on one and two), so there is no routing
  to transfer and both students sit at the teacher's level.
- **BFCL: no difference.** Converted to the training prompt (function signatures without descriptions, one
  call, scalar arguments), graded as function name right / whole call acceptable. Whole-call accuracy is the
  same for KD and GRAD on all three categories (within ±0.006); GRAD is slightly lower on picking the function
  on the live set (−0.037, driven by seed 5 at −0.095). BFCL has no context lookups; its arguments are stated
  in the request, the part KD already learns.
- **Both students lost most of their general ability**: GSM8K 0.43 → 0.08 / 0.06, SVAMP 0.50 → 0.11 / 0.11.
  600 steps of full-weight KD on one prompt format did that; the graph term neither helps nor hurts (three
  seeds, n 300: differences inside the noise). Not a GRAD effect, but a caveat on any claim about these students
  beyond the task.
- A first pass scored the students 0 on BFCL and math: `eval_model` leaves the model in train mode, and a
  train-mode `generate` under gradient checkpointing emits garbage after the first token. Fixed (0c5a2db) and
  rerun; the tool-call rows were unaffected (they go through `eval_model`, which sets eval mode itself).

**CLUTRR: the recipe on a public multi-hop dataset** (superseded: KD here was untuned, see the next block; Dec 9–10, a twelfth rented RTX 5090; commits 73d2b04,
b8e6822, 2c71870, 79e8a36; `results/clutrr/clutrr_5090_v1`). Asked after the BFCL tie: every positive result so
far was on data we generated. CLUTRR (kinship relation between two people in a short story, one of 18 relation
words, 2–4 composed relations in the official training set) needs routing through context and is not ours.

- Splits (`experiments/make_clutrr.py`, no story in two parts): `sft` 9,003 stories for the teacher only,
  `train` 1,000 as the distillation pool (runs take `--train-limit 100`), `clutrr_val` 500 for step selection,
  `test` 1,500 (500 per hop count), `clutrr_long` 826 official test stories of 5–10 hops.
- Teacher: Qwen2.5-1.5B, float32, lr 2e-5, 1,500 steps on `sft`: 0.991 test (0.994 / 0.984 / 0.994 at 2 / 3 / 4
  hops), 0.21 on 5–10 hops. A first teacher with bf16 weights at lr 1e-5 stalled at 0.69 and was discarded.
- Student capacity: the 0.5B fine-tuned on the same 9,003 stories reaches 0.990, on the 1,000-story pool 0.940.
- Protocol (the Dec 4 one): fine-tune the student on the gold answers of its 100 stories (600 steps, lr 1e-5,
  validation flat from step 100, final checkpoint used), then KD or GRAD from that checkpoint on the same 100
  stories, 600 steps. GRAD = the format-free tool-call recipe unchanged (scored tokens, variability mask 0.8, 6
  source rows, JSD, weight 5, stop 150), except that every story has one decision token so all ~31 graphs of the
  batch are built each step (39 s a step, about 1 h 35 min a run; KD 16 min).
- `sft.py` ignored `--train-limit` until 2c71870; the "1,000-story" student above is that accident.

Test accuracy on all 1,500 stories (`diagnostics/hop_acc_n100.json`), 100 training stories:

| | Seed 1 | Seed 2 | Seed 3 | Mean | 2 hops | 3 hops | 4 hops | 5–10 hops |
|---|---|---|---|---|---|---|---|---|
| Fine-tuning only | 0.386 | 0.303 | 0.355 | 0.348 | 0.395 | 0.321 | 0.328 | 0.226 |
| KD | 0.484 | 0.387 | 0.468 | 0.446 | 0.494 | 0.413 | 0.432 | 0.280 |
| GRAD | 0.562 | 0.509 | 0.571 | 0.547 | 0.582 | 0.509 | 0.551 | 0.299 |
| GRAD − KD | +0.078 | +0.122 | +0.103 | **+0.101** | +0.088 | +0.096 | +0.119 | +0.019 |

- GRAD is above KD on every seed and every hop count of the trained range; the gain is about as large as KD's
  own gain over fine-tuning (+0.098). Validation (500 stories) agrees: KD 0.488 / 0.442 / 0.452, GRAD 0.536 /
  0.554 / 0.574.
- 5–10 hops: the teacher is at 0.21, and the students are within seed noise of each other (+0.059, +0.004,
  −0.006), as on our three-hop set.
- KD from the raw student instead of the fine-tuned one (seed 1): 0.476 against 0.486 on the first 500 test
  stories, so the warm start does not change KD's endpoint here.
- Still missing on this dataset: the scrambled-target control, more seeds, and a baseline other than KD.
- Student weights are only on the stopped machine (B2 is over its 60 GB budget).

**CLUTRR with a tuned KD baseline, and a cheap graph** (Dec 10, a thirteenth rented RTX 5090; reruns in
`results/clutrr/clutrr_5090_v1r`, the v1 student weights were lost with their machine). The +0.10 above was
against KD at the tool-call settings (τ 2, lr 1e-5). That KD was far from tuned on CLUTRR, so that number is
superseded by this section.

*KD tuning* (seed 1, 100 stories, warm-started student; validation 500 / first 500 test stories at the last
step):

| τ | lr | steps | Validation | Test |
|---|---|---|---|---|
| 1 | 1e-5 | 600 | 0.370 | 0.340 |
| 2 | 1e-5 | 600 / 1,200 | 0.488 / 0.520 | 0.486 / 0.478 |
| 2 | 3e-5 | 600 / 1,200 | 0.518 / 0.542 | 0.460 / 0.522 |
| 2 | 1e-4 | 600 | 0.398 | 0.416 |
| 4 | 1e-5 | 600 | 0.564 | 0.572 |
| 4 | 3e-5 | 600 / 1,200 | 0.584 / 0.606 | 0.608 / 0.600 |
| 8 | 1e-5 | 600 | 0.652 | 0.628 |
| **8** | **3e-5** | **600** / 1,200 | **0.736** / 0.708 | **0.706** / 0.718 |
| 8 | 6e-5 | 600 | 0.730 | 0.722 |
| 8 | 1e-4 | 600 | 0.732 | 0.742 |
| 16 | 1e-5 | 600 | 0.628 | 0.612 |
| 16 | 3e-5 | 600 | 0.730 | 0.716 |

Temperature is the main lever (0.37 → 0.65 from τ 1 to 8 at fixed lr); at τ 8–16 and lr 3e-5–1e-4 everything
is within ~0.01 on validation and longer training adds nothing. Base for KD and GRAD from here: **τ 8, lr 3e-5,
600 steps**. τ also sets the graph target, so every GRAD run was redone on this base.

*GRAD on the tuned base.* "Cheap" = the recipe with the graph term on 8 stories of the batch
(`--n-graph-problems 8`) and 8 sampled members per position node, 24 for the output node
(`--graph-row-sample 8,24`): 2.5 s of graph time a step for 150 steps, an 18-minute run against 9 for KD (both
mostly evaluation). All 1,500 test stories (`diagnostics/hop_acc_tuned.json`):

| | S1 | S2 | S3 | S4 | S5 | S6 | Mean | 2 hops | 3 hops | 4 hops | 5–10 hops |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fine-tuning only | 0.386 | 0.303 | 0.355 | 0.387 | 0.333 | 0.349 | 0.352 | | | | 0.230 |
| KD (tuned) | 0.713 | 0.567 | 0.665 | 0.713 | 0.564 | 0.631 | 0.642 | 0.611 | 0.635 | 0.680 | 0.299 |
| GRAD, cheap | 0.823 | 0.753 | 0.801 | 0.807 | 0.803 | 0.791 | 0.796 | 0.774 | 0.799 | 0.815 | 0.282 |
| GRAD − KD | +0.109 | +0.185 | +0.136 | +0.093 | +0.239 | +0.160 | **+0.154** | | | | −0.018 |

- Six of six seeds, standard error 0.022 (t ≈ 7). GRAD's spread across seeds (0.75–0.82) is much smaller than
  KD's (0.56–0.71): KD depends on which 100 stories it gets, GRAD much less.
- Scrambled teacher graph (seed 1, cheap arm): 0.519, i.e. 0.19 **below** KD. The gain is the graph's content.
- Cost levers, seed 1 (full test): dense recipe (31 graphs, 100 members, 18.6 s a step, 61-minute run) 0.782;
  8 graphs with all members (5.2 s) 0.805; all graphs with sampled members (8.6 s) 0.808; cheap (2.4 s) 0.823.
  Nothing is lost by the cheap graph; the dense one is not better.
- 5–10 hops: no difference (the teacher is at 0.21).
- `clutrr_rob` (CLUTRR's robustness configuration) is unusable: its story text and labels disagree on who is
  whose relative ("[Robert] and his son [John]" with the proof `(John, son, Robert)`), the teacher scores
  0.125 on it. Dropped.

*Sweep on the cheap arm* (validation / first 500 test, last step; reference cheap arm seed 1 0.820 / 0.820,
seed 2 0.754 / 0.774; tuned KD 0.736 / 0.706 and 0.568 / 0.586):

| Change | Seed 1 | Seed 2 |
|---|---|---|
| Graph stop step 300 / 600 (150) | 0.822 / 0.822, 0.828 / 0.826 | |
| Graph weight 1 (5) | 0.772 / 0.806 | 0.788 / 0.788 |
| Graph weight 2.5 | 0.830 / 0.824 | 0.798 / 0.780 |
| Graph weight 10 | 0.786 / 0.784 | |
| No source rows (6) | 0.784 / 0.806 | 0.756 / 0.752 |
| 12 source rows | 0.794 / 0.812 | 0.772 / 0.786 |
| 4 graphs a step (8), 1.4 s | 0.802 / 0.798 | 0.808 / 0.820 |
| 16 graphs a step, 4.5 s | 0.806 / 0.794 | |

Nothing moves the result by more than seed noise (~0.03): the graph phase can stop at 150, weights 1–5 are
equivalent (10 slightly worse), source rows are worth ~0.02 at most, 4 graphs a step are enough. Recipe left
as it is.

*Speed profile* (`clprof.sh`, prof_train.py; dense recipe, ~31 graphs a step, 25 s on this machine): first
pass 64% (the batched backward, ~0.6 ms a target, 770 targets a graph), replay 23%, membership 5%, cache
clearing 3%. The backward is bound by compute: first-pass chunks of 128 / 256 / 512 are slower (32 / 39 / 40 s a
step); a single replay chunk and `--graph-gc step` save ~1.5 s. No exact lever is left; the levers are graphs a
step and members a row, which is what the cheap arm uses.

*Data amount, a first probe* (seed 1 only; τ and lr as tuned at 100 stories; first 500 test stories /
validation at the last step):

| Stories | Fine-tuning only | KD (tuned) | GRAD, cheap | GRAD − KD (test) |
|---|---|---|---|---|
| 50 | 0.312 / 0.354 | 0.508 / 0.540 | 0.596 / 0.576 | +0.088 |
| 100 | 0.376 / 0.392 | 0.706 / 0.736 | 0.820 / 0.820 | +0.114 |
| 200 | 0.528 / 0.540 | 0.890 / 0.884 | 0.918 / 0.922 | +0.028 |
| 400 | 0.754 / 0.750 | 0.948 / 0.962 | 0.960 / 0.966 | +0.012 |

The gain is a low-data one: largest where KD is far from the teacher (50–100 stories) and gone, within one
seed's noise, once KD is within a few points of it (400). One seed, and KD untuned away from 100 stories.

*Data amount, three seeds* (seeds 1-3, first 500 test stories, last step; KD / GRAD cheap): 50 stories
0.441 / 0.544 (+0.10, 3/3); 100 (six seeds, full test) 0.642 / 0.796 (+0.15); 200 0.866 / 0.912 (+0.05, 3/3);
400 0.949 / 0.955 (+0.01, 2/3). KD's temperature re-checked away from 100 stories (seed 1): at 50 stories τ 4 /
8 / 16 = 0.496 / 0.508 / 0.504, at 400 τ 4 / 8 = 0.918 / 0.948; τ 8 stays.

### CLUTRR: Meta Circuit Distillation baseline and a second model pair (2026-12-11)

*MCD* (`--mcd-weight`, `src/training/mcd.py`): a port of the reference code (github.com/luoyashuo/
meta_circuit_distillation, 2fcdac0) whose loss and gradient match a literal copy of its loop to 1e-10:
linear transcoders on the first and last MLP, cross matrix W_dec(first) W_enc(last), the teacher's top-64
edges per answer token, softmax, sliced Wasserstein, weight 1e5 ramped over 100 steps, student transcoders
retrained every 500 steps; the gradient reaches only the first layer. Added beside the same tuned KD
(τ 8, lr 3e-5). Transcoders train 1000 steps on the run's stories (unexplained variance 0.09 first layers,
0.03 / 0.26 teacher / student last). Weight on seed 2: 1e4 0.438, 1e5 0.408, 1e6 0.434 vs paired KD 0.448;
a 1e-9 control reproduces KD exactly (0.448), so the term, not the code path, is what moves accuracy.

*Students regenerated.* The seed 1-6 fine-tuned students of the six-seed result were never uploaded (the
sync only took `<run>/final_checkpoint`) and were lost with the machine; seeds 1-3 were retrained with the
same command. Same-seed fine-tuning is not bit-reproducible, and KD is sensitive to the start: on the new
seed-2 student KD ends at 0.448 against 0.586 on the old one, while dense GRAD gives 0.742 on the new.
Every comparison below is paired on the same student. (The fine-tuning script now uploads its student.)

Qwen2.5-1.5B -> 0.5B, 100 stories, seeds 1-3 on the regenerated students (test first 500 / validation):

| Arm | Seed 1 | Seed 2 | Seed 3 | Mean test |
|---|---|---|---|---|
| KD (τ 8) | 0.706 / 0.736 | 0.448 / 0.468 | 0.680 / 0.686 | 0.611 |
| KD + MCD (1e5) | 0.630 / 0.676 | 0.408 / 0.438 | 0.630 / 0.618 | 0.556 (−0.055, 0/3 above KD) |
| KD + GRAD, cheap | 0.810 / 0.804 | 0.790 / 0.776 | 0.772 / 0.750 | 0.791 (+0.179, 3/3) |
| KD + GRAD, dense | — | 0.742 / 0.726 | 0.788 / 0.784 | |

*Second model pair: Llama-3.1-8B-Instruct -> Llama-3.2-1B-Instruct* (8x, another family and tokenizer).
Teacher fine-tuned on the same sft split (bf16 weights, lr 2e-5, 1500 steps; full-precision Adam on 8B does
not fit one 96 GB card): 0.992 on the test (0.996 / 0.984 / 0.996 at 2 / 3 / 4 hops), 0.992 validation. BOS
checked: training and eval prompts both start with exactly one `<|begin_of_text|>`. Students fine-tuned on
their 100 stories: 0.444 / 0.394 / 0.340. Same KD settings (τ 8, lr 3e-5, not re-tuned for this pair), same
cheap GRAD recipe:

| Arm | Seed 1 | Seed 2 | Seed 3 | Mean test |
|---|---|---|---|---|
| KD (τ 8) | 0.560 / 0.588 | 0.550 / 0.596 | 0.642 / 0.644 | 0.584 |
| KD + MCD (1e5) | 0.562 / 0.576 | 0.580 / 0.616 | 0.626 / 0.668 | 0.589 (+0.005) |
| KD + GRAD, cheap | 0.688 / 0.700 | 0.682 / 0.684 | 0.730 / 0.750 | 0.700 (+0.116, 3/3) |

GRAD's gain carries to the second family at a similar size (+0.12 to +0.18 on three seeds); MCD at its
published weight is at or below KD on both pairs. Graph time on the 8B teacher: 2.3 s a step (cheap arm).

*Was MCD given a fair chance?* Three further checks (2026-12-11):

1. Weight, seeds 1 and 3 (Qwen, KD base; test first 500): seed 1 KD 0.706 vs MCD 1e4 / 1e5 / 1e6 = 0.658 /
   0.630 / 0.582; seed 3 KD 0.680 vs 0.660 / 0.630 / 0.508; seed 2 (above) 0.448 vs 0.438 / 0.408 / 0.434.
   Every weight on every seed is below KD; smaller weights are closer to KD, i.e. the term only subtracts.
2. Their base loss (cross-entropy on the teacher's top answer, `--kd-target argmax`; on CLUTRR that is the
   gold answer 99% of the time), seeds 1-3, from students at 0.376 / 0.330 / 0.358: CE alone 0.390 / 0.292 /
   0.258, CE + MCD (1e5) 0.346 / 0.232 / 0.288. At 100 stories hard labels do not train the student at all,
   and MCD does not rescue them; the teacher's soft distribution is what KD (and GRAD) build on.
3. Does MCD's target carry teacher information in the student's basis? (`experiments/mcd_feature_alignment.py`,
   transcoders trained as in a run; `diagnostics/mcd_alignment_*.json`, ~7.9k tokens):

| | Qwen 1.5B -> 0.5B (s2) | Llama 8B -> 1B (s1) |
|---|---|---|
| Transcoder unexplained variance, first / last layer (teacher; student) | 0.085 / 0.033; 0.094 / 0.26 | 0.031 / 0.010; 0.017 / 0.033 |
| Mean \|corr\| of teacher feature i with student feature i | 0.063 | 0.067 |
| Mean \|corr\| of teacher feature i with its best student match | 0.28 | 0.26 |
| Teacher top-64 edges also in the student's own top 64 | 0% | 0% |
| MCD loss on the real target / on index-permuted targets | 0.96 | 1.12 |

The transcoders fit well, but the index that MCD uses to pair teacher and student features pairs unrelated
features (correlation at the level of the best match is 4x higher), and the student is no closer to the real
target than to a randomly relabelled one. The target is in effect a scrambled graph, which matches the
outcome: like GRAD's scrambled control (0.519 vs KD 0.642), MCD lands at or below KD. This is a property of
independent dictionaries matched by index, not of the training budget; GRAD avoids it by pairing nodes by
token position and comparing routing shares, not feature identities.

Not done: KD lr re-tuned for the Llama pair, more seeds on the new students, the scrambled control on
the Llama pair.

### CLUTRR: other base objectives, scrambled control and KL distance, forgetting (2026-12-12)

One rented RTX 5090 (instance 65414935, about 7.5 h, ~$4.50). Qwen2.5-1.5B -> 0.5B, 100 stories, the
regenerated fine-tuned students of seeds 1-3 (same students as kdre / mcdw1e5 / g8re), 600 steps, lr 3e-5, first
500 test stories at the last step. Code f572991 (`--kd-loss`, `--on-policy-frac`, `--graph-temperature`).

*Base objectives* (each replaces the forward-KL KD term; the graph term and its settings unchanged, graph target
at τ 8):

- OPD (on-policy distillation, Thinking Machines / MiniLLM-style): `--kd-loss rkl --on-policy-frac 1`, reverse
  KL on the student's own samples (temperature 1, at most 8 new tokens, cut at EOS).
- GKD: `--kd-loss jsd --kd-beta 0.5 --on-policy-frac 0.5` (generalized JSD, half the batches student-sampled).
- DistiLLM: `--kd-loss srkl --kd-skew 0.1` (skew reverse KL, off-policy; no adaptive student-generated-output
  schedule).

τ screen, seed 1 (test): OPD τ 8 0.764 / τ 1 0.334; GKD 0.742 / 0.320; DistiLLM 0.686 / 0.370. τ 8 for all.

| Base | Alone, s1 / s2 / s3 | Mean | + GRAD (cheap), s1 / s2 / s3 | Mean | Gain |
|---|---|---|---|---|---|
| KD (forward KL; kdre / g8re) | 0.706 / 0.448 / 0.680 | 0.611 | 0.810 / 0.790 / 0.772 | 0.791 | +0.179 (3/3) |
| OPD | 0.764 / 0.432 / 0.596 | 0.597 | 0.840 / 0.756 / 0.794 | 0.797 | +0.200 (3/3) |
| GKD | 0.742 / 0.420 / 0.662 | 0.608 | 0.710 / 0.746 / 0.690 | 0.715 | +0.107 (2/3) |
| DistiLLM | 0.686 / 0.458 / 0.672 | 0.605 | 0.828 / 0.786 / 0.758 | 0.791 | +0.185 (3/3) |

- The gain holds on every base objective: 11 of 12 seed pairs. None of the newer objectives beats tuned KD alone
  here (all ~0.60); with the graph term they reach ~0.79, GKD 0.72. Largest gains on the hard seed-2 student
  (+0.32 to +0.34 for every base). The one loss is GKD seed 1 (−0.032).

*Scrambled control, seeds 1-3* (`--scramble-teacher-graph`, cheap recipe): 0.502 / 0.362 / 0.530, mean 0.465,
−0.146 below KD on all three seeds (GRAD 0.791). Confirms the seed-1 result on the original students (0.519).

*KL instead of JSD as the graph distance* (`--graph-loss-type kld`): 0.776 / 0.730 / 0.730, mean 0.745, below
JSD (0.791) on all three seeds. JSD stays. (On tool calling, Dec 5, KL was +0.0075 above JSD, within noise.)

*Forgetting* (`external_eval.py --own-sets --skip-bfcl --math-limit 300 --arc-limit 500`, chat prompts; students
averaged over seeds 1-3; `results/clutrr/clutrr_forgetting/{qwen,llama}.json`):

| | Teacher | Base | Fine-tuned | KD | KD+MCD | KD+GRAD |
|---|---|---|---|---|---|---|
| Qwen GSM8K | 0.000 | 0.430 | 0.109 | 0.001 | 0.003 | 0.001 |
| Qwen SVAMP | 0.000 | 0.500 | 0.211 | 0.002 | 0.026 | 0.003 |
| Qwen ARC-Challenge | 0.196 | 0.410 | 0.461 | 0.083 | 0.223 | 0.172 |
| Llama GSM8K | – | – | 0.168 | 0.000 | 0.000 | 0.000 |
| Llama SVAMP | – | – | 0.353 | 0.000 | 0.000 | 0.000 |
| Llama ARC-Challenge | – | – | 0.427 | 0.000 | 0.000 | 0.000 |

- The CLUTRR training itself destroys general ability: the teacher (9k stories) scores 0 on math, the 100-story
  fine-tuning already halves it, and every distilled student is near 0. The graph term neither causes nor
  prevents it. The distilled Llama students return empty replies to chat prompts (EOS first); the fine-tuned
  Llama student loaded the same way answers, so it is not a loading fault. Llama base and teacher not scored
  (base is gated without the token; the 8B teacher did not fit beside the training queue).

**bf16 runs on hold** (seed 1). A graph at every decision token of the batch (exact rows, 16-row replay) was
started Dec 5 4:18 pm EST and paused at its step-125 checkpoint (held-out 0.524, seen 0.610; KD bf16 at step
125: 0.510 / 0.604); the checkpoint is on B2. It and the three runs queued behind it (every supernode's row,
32-row replay, every row replayed) were planned before the float32 result, which changes what they would be
compared with. Not resumed.

---

## 5. Cross-cutting findings

1. **Orthogonal gradients.** In nearly every configuration cos(g_graph, g_KD) ≈ 0, with 40–60% of steps
   negative. The exception is an un-fine-tuned student on bare arithmetic (+0.85 at step 1), where the graph
   points the same way KD does.
2. **KD already transfers the graph.** KD alone moves the student's graph toward the teacher's (22_add 6-block
   supergraph; tool-call gate 0.046 → 0.031; mix3 KD reaches the same graph-distance floor as gold-label
   training). An auxiliary only helps where KD leaves structure untransferred, which happened on held-out
   tools.
3. **Error signal ≠ useful gradient.** Several targets *detect* student errors (AUC 0.7–0.84), but their
   gradients do not point toward fixing them; KD's own per-problem loss usually detects them better
   (AUC 0.84–0.99 on the Llama tasks).
4. **Optimise the real objective.** Free membership plus the partial gradient is not a descent direction on
   long prompts (graph loss rises; runaway spikes). Pinned membership plus the full gradient trains the loss.
   That is necessary but not sufficient.
5. **Granularity.** 10 neurons/node covers ~1–2% of attribution. On tool calls, 10/node with the full
   gradient tied KD at λ 1 and hurt at λ 3. 100/node at λ 3 gave the first held-out gain.
6. **Graph share.** Shares above ~1 of the update (λ 8 at n10, λ 80 on mix3, λ 40 on tool calls) cost
   accuracy everywhere. The n100 positive ran at ~0.5.
7. **Baselines.** Use argmax KD where the teacher's top-1 is reliable; train KD to convergence (mix3 needed
   1200 steps, SVAMP 150, tool calls 1200); compare at equal steps with the same seed.
8. **Short schedules flatter auxiliary losses.** With a cosine schedule decaying to the floor at the last
   step, a short run's learning rate runs out before KD has learned; an auxiliary that speeds early learning
   then looks like a gain. Every tool-call gain (+0.032 at 300 steps, +0.011 at 600) shrank to ~0 at 1200.
9. **What the graph term does on tool calls**: a large, consistent early acceleration (+0.05 held-out at step
   100), carried by the teacher's specific routing (scrambled: −0.18), which KD alone recovers within
   ~200 steps. It is sample-efficient per step and compute-inefficient per FLOP.

---

## 6. Engineering notes

- **Full-gradient memory (replay), commits 951c0e0 and 9666a9e.** Each row chunk of the attribution is its own
  batch-expanded forward plus a create-graph backward. Keeping them all made memory scale with the number of
  rows (OOM at 30 neurons/node on the 22 GB L4). Replay computes the rows without a graph, then in backward
  recomputes each chunk with a graph and backprops sum(rows · dL/dA). By the chain rule this is the same
  gradient (synthetic check 1e-16), at the memory of one chunk. Chunks halve on OOM and the retry is exact.
  100 neurons/node then fits in 10–21 GB.
- **Attribution cost (668fd49, Dec 5).** Same edges, ~4× less time per student graph (§4.11): the first
  pass forwards the sequence once and batches only the backward over targets; chunks are sorted by (layer,
  position) and their forward stops where their targets stop reading; a pass nothing is backpropagated through
  keeps no autograd products; `--graph-replay-rows n` replays the double backward on n sampled rows. Dec 5
  evening: `--graph-row-sample P,O` attributes a fresh spread sample of each scored node's members (8 + 24
  keeps the rows; another ~5× per graph), `--graph-replay-shared` replays a chunk from one forward. Traps:
  (i) never truncate a forward to one token: torch 2.14 routes the resulting outer-product `bmm` to a Triton
  kernel that needs a C compiler; (ii) an expanded first pass on a student keeps 0.4 GB per 16 targets
  through the source vectors unless it is detached as it goes; (iii) in bf16 the same graph computed with a
  different chunk size is a different graph at the 10% per-edge level, so equality checks belong in float32.
- `--offload-teacher` (3202f43): teacher targets and KD logits first, teacher to host RAM for the student
  phase; bit-identical.
- `--graph-restrict-rows`: only scored rows are attributed (~10× faster).
- Checkpoint and resume (c651750, 13f2d88, 9295850): periodic resumable checkpoints (weights, Adam state, RNG,
  history, weight fingerprint) written after each eval. The pinned-membership reference reloads the untrained
  student on resume. Saves are skipped when the disk lacks room. Each save overwrites the previous-but-one
  checkpoint in place rather than deleting it: on Google Drive a deleted file keeps counting against the
  quota from the trash, while an in-place overwrite adds nothing (measured: +2.9 GB at each of the first two
  saves, then flat), so saving every 25 steps costs ~6 GB per run. Resume is exact: resuming a run's own
  step-2 checkpoint reproduced the RNG state, the batches and step 3 bit-for-bit; step 4 differs only by GPU
  nondeterminism (KL 1.2562 vs 1.2548). Colab reset the runtime repeatedly during the tool-call runs; seed 2
  finished through one reset by resuming from step 100.
- Speed (L4): a KD-only run takes minutes (mix3: 0.5 s/step); graph n100 replay ~40 s/step (~3.4 h per
  300-step run).
- **Rented RTX 5090s (Vast.ai, from 2026-11-30).** Graph steps are single-thread CPU bound (Python at 100%,
  GPU ~45%): 5090 on an EPYC 9474F host 18–19 s/step, on an i7-14700K ~11 s/step, A100 SXM on an EPYC 7702
  27.5 s/step; pick hosts with fast single cores. Peak ~22–26 GB, so one run per card. Setup recreates the
  Drive root as a plain directory at the same path (teacher-cache keys include the teacher path) and ships
  `src/` with `git -c core.autocrlf=false archive` (CRLF changes the cache digest). One host stopped two
  instances by itself; another had a foreign process on the GPU (16 GB, 100%) that OOM'd our jobs.
- **Speedups (d37d913), from a cProfile of the 5090 run:** `--graph-gc step` (a full gc.collect walked the
  in-memory teacher cache, 0.43 s × 8 per step), pinned memberships on disk (`MembershipCache`, keyed on the
  teacher key + student settings + GPU), a stable tensor sort for the DLA supernode, a vectorised
  aggregation (one host sync and one matmul; equal to the old loop to 1e-16), and no `--offload-teacher` on
  32 GB cards: 16.2 → 12.0 s/step on a 5090, ~8 s on fast-core hosts. Old vs new code on one GPU differed no
  more than old vs old (KL 2.8% vs 2.7%, teacher targets 4/80 vs 5/80 outside tolerance), so the cache was
  restamped rather than rebuilt. Building teacher targets is itself non-deterministic (~6% of entries flip a
  near-tied neuron), so the 2-probe cache check can reject a valid cache across GPUs or by chance.
- New flags: `--membership-refresh-every N`, `--lambda-graph-final L` (d5aabd2), `--keep-checkpoint-every K`
  (0d4c67f; resumable `checkpoint-step<N>` copies for branching variants), `--train-limit N` /
  `--train-subset-seed` (3eb084f).
- **Pool removal and code cleanup (2026-12-05).** `src/` went from 79 Python files (30,750 lines) to 30
  (10,807); `graph_kd.py` from 1,912 lines to 1,314 and `graph_loss/` from 10,606 to 2,425. What changed in the method: members
  are chosen from every neuron (§2), so `--teacher-prop-neurons` / `--student-prop-neurons`,
  `--graph-neuron-selection` and `--graph-supernode-type` no longer exist (a launch line that still passes
  them stops with "unrecognized arguments"), and one `--nodes-per-label` serves both models. Checks, all on
  tiny Qwen2-architecture models on the laptop CPU:
  - New code against the old code run with the pool set to every neuron (`prop` 1.0): identical memberships;
    teacher adjacency within 3e-8; graph loss within 1e-7 relative and gradient direction within 2e-13 of
    cosine 1 for pinned replay / full / partial gradients, unpinned, scrambled, top-5 KLD, all rows and two
    depth bands.
  - The old and new `graph_kd.py` end to end with an fp32 teacher: KD and graph loss equal to four digits
    over three optimizer steps. Resume reproduced the uninterrupted run's next step exactly.
  - First GPU run (RTX 5090, N = 100, τ = 2, seed 1, commit `41cfac8`) against the pool-based run with the
    same seed: step-1 KL 12.7105 in both, the same baselines (teacher 0.990 seen / 0.954 held-out, student
    0), the same share of parameters changed at step 1 (2.4%), the same memory (peak 19.7 GB at step 1,
    25 GB at most) and the same student graph time (5–7 s per step). The step-1 graph loss is 0.031
    against 0.046, as expected from a different construction (full nodes, a different output node).
  - Still not run: `dump_decision_graphs.py`, `graph_distance.py`, `membership_check.py` (they need a GPU
    and trained students).
  
  Three things were dropped that changed no number: logit rows were attributed for every graph and never
  read by the loss; the student's supernode adjacency was aggregated twice per graph; a per-graph summary
  forced host syncs. One thing changes numbers at rounding level only: the teacher's reference logits now
  come from the forward its nodes are chosen on (one teacher forward less per prompt). With a bf16 teacher
  they sit within one bf16 unit of the old ones, which on a near-flat tiny model moved a few boundary
  neurons; before, the token set handed to the student could also differ from the one the teacher's own
  nodes were scored on when logits tied at bf16 precision. Both now come from one selection.
  Run keys of the other trainers (standard KD, SFT, CKA, TinyBERT) are unchanged.

**Bookkeeping (from 2026-12-04, user rule).** Every result must trace to the code that made it.
1. **Before any run:** if code changed, commit and push it first. The run records that commit.
2. **Every trainer records code provenance** in its history config (`run_config_record` → `src/provenance.py`):
   - `code_commit`;
   - `code_dirty`: src/ differs from the commit;
   - `code_hash`: sha256 of every .py under src/, with CRLF folded to LF;
   - `code_source`: git or build_info;
   - `code_on_remote`.
   
   A dirty, unknown or unpushed state prints a warning at run start. Provenance is not part of the run key,
   so old runs keep their keys. `python src/provenance.py show` prints it for any checkout or machine.
3. **Machines without .git (Vast)** get code from `scripts/ship_src.sh | ssh <host> 'tar x -C <repo>'`.
   - It refuses if src/ has uncommitted changes or HEAD is not pushed.
   - It ships `git archive HEAD src` plus `src/BUILD_INFO.json` (commit, code hash, pushed flag).
   - If files on the machine no longer match the shipped hash, the run is marked dirty.
   - Colab clones use git directly.
4. **Run index: `results/index.jsonl`** (committed). One line per run:
   - trainer, dataset, N, steps, seed, lr, τ, λ and the graph settings;
   - commit, hash, dirty flag, laptop file and Drive `save_dir`;
   - per eval split: final, best (and step) and late = mean of the evals in the second half.
   
   Rebuild it after pulling results, then commit it: `python src/experiments/build_run_index.py`. Query it
   with `--where trainer=grad train_limit=100 temperature=2`. Runs recorded before this date show
   `code_commit: "pre-provenance"`; 372 were indexed at creation.
5. **Full history JSONs stay on Drive** (source of truth) **and the laptop mirror.** They are about 0.7 MB
   per run and not in git. The notes cite run folders and commits.

**Pipeline bugs that invalidated results (each found and fixed).**
1. bf16 gradient accumulation rounded away the graph term (76074e9).
2. bf16 weights drop updates at low lr (only ~2% of parameters move per step at 1e-5); check
   `params_changed_step1`.
3. Eval used 1 generated token and last-"=" parsing (4a6724f).
4. BOS mismatch between training and eval, April → 2026-09-17 (9412f66).
5. KD scored the BOS position (`--kl-tokens`).
6. Run keys were not identities; result files were overwritten by re-issued sweeps.
7. A resumed λ 0.3 run loaded weights and optimizer state from different saves (now fingerprinted).
8. `generate()` under gradient checkpointing in train mode decoded without context (e52fc6e).
9. Stale student MLP cache for factor labels (`--student-mlp-cache-refresh`; removed with the ANOVA code).
10. Changing the eval frequency changes the training trajectory (KD-1200: 0.676 vs 0.660).

---

## 7. Open items

- Tool calls, data efficiency (§4.10): does it hold on other tasks (bind / chainlong / mix3 at 100 prompts)?
  A third seed at 1,000 prompts; 50 and 200 prompts to fill in the curve. Confirming the seen-tool gain of
  early-only graph at full data needs more seeds and a per-example (McNemar) test on the full 1000-example
  test sets from saved final models.
- Later, with the parameter sweeps that push the graph term to saturation: graph KD at 100 prompts on a
  1200-step schedule (the 600-step runs level off at ~0.51 held-out while the graph loss is still falling,
  0.038 → 0.021), to see whether a longer schedule extracts more from the same examples.
- Untested on tool calls: a λ sweep at n100 (1, 3, 8), 100+ neurons per node on mix3 / SVAMP.
- Check later: `--graph-rows last` vs all rows. Every tool-call run so far scores only two rows of the supergraph
  (into the output node and into the last token's node; `--graph-restrict-rows` skips attributing the rest), so
  token-to-token routing such as Raj's → manager is never trained. All rows costs roughly 10× per step; worth
  testing at low data (100 prompts), where the graph term helps.
- 22_add paper: ANOVA graph seeds 2–3, scrambled ANOVA ×3, SFT under standard BOS as a second column,
  stretched-schedule KD at equal compute. The ANOVA code is no longer in the tree; these need a checkout of
  `fb94db6`.
- Temperature also sets the graph target. `--temperature` is passed to the graph term, where the salient
  logits and their weights are taken at τ. On the 433 saved toolcall_ctx2_unseen teacher cuts, τ = 1
  attributes a single token in 423; at τ = 4 the top token is below 0.95 mass in all 433, so every graph
  attributes the 10-token cap; at τ = 2 at least 45 attribute more than one (a lower bound, from the saved
  top-256 logits). The tuned-τ GRAD runs (§7.1 baseline) therefore changed the graph target along with the
  KD temperature, on separate teacher caches. Decide whether the graph should keep τ = 1 whatever KD uses
  (a method change; not made).
- Write-up framing: what attribution-graph distillation transfers and when. The gradient gate is a cheap
  pre-run check; the held-out tool-call gain (if it replicates) is the positive.

### 7.1 Experiments suggested by Meta Circuit Distillation (Luo et al., NeurIPS 2026)

MCD is the closest prior work: transcoder attribution graphs plus a sliced-Wasserstein loss, added to any KD
objective. Paper: `Meta Circuit Distillation.pdf` in the repo root. Code: github.com/luoyashuo/meta_circuit_distillation.

**How MCD differs from GRAD.** Its graph is much narrower than ours.
- Transcoders sit on the first and last MLP layer only.
- An edge is layer-0 feature activation × ⟨w_dec,i^(0), w_enc,j^(L)⟩: a weight-only direct path at the
  same token. There is no attention, no intermediate layer and no cross-token edge.
- The gradient reaches the student only through its layer-0 features (their eq. 9).
- Teacher and student features are matched by slot index across independently trained transcoders.
- Their limitations section names attention circuits and intermediate pathways as future work.

**MCD's results.**
- Qwen3-8B → 1.7B (students 0.6B–4B) and Gemma3-4B → 1B, on 20k UltraChat prompts.
- LLM-judged win rates improve by +0.3 to +4 points.
- GSM8K +0.6 and MATH500 +0.3–0.4. These have no error bars and are inside one standard error (~1.1 and
  ~2.2 points). Our mix3 ties were the same size (§4.6).

**Gaps in their evidence.**
- No shuffled-circuit control.
- λ, K and the retraining interval were swept on the reported test benchmarks.
- The theorem subtracts 4096-d teacher MLP outputs from 2048-d student ones.
- The paper does not cite Circuit Tracing (Ameisen et al. 2025) or Biology (Lindsey et al. 2025).

**Every run in this plan follows the §6 bookkeeping rule.** Code is committed and pushed before the run, the
run records its commit, and `results/index.jsonl` is rebuilt and committed after results are pulled.

**Baseline for every trial below.** Both GRAD and KD run at their own best temperature. At 100 prompts
(3 seeds, held-out):
- KD at τ 1 / 2 / 4: 0.463 / 0.553 / 0.539.
- GRAD at τ 1 / 2 / 4: 0.523 / 0.575 / 0.561.
- GRAD − KD at matched τ: about +0.02 held-out; seen tools tie.

The τ = 1 KD runs stop learning by step ~50 (train KL 9e-4, teacher-forced accuracy 1.0); higher τ keeps
signal. The τ = 1 data-efficiency curve in §4.10 is therefore against a weak KD baseline. Screen each trial at
100 prompts with seed 1, then run 3 seeds for the winners.

*Ideas taken from MCD, applied to our graphs:*
1. **Teacher top-K edges per row** (`--graph-edge-topk`, K ∈ {5, 10, 20}). MCD found K = 32 best and all
   edges worst. Our rows have about one column per prompt token, so top-K keeps the teacher's dominant sources.
2. **Squared, renormalised edge weights** instead of |edge| shares (their eq. 6). This concentrates the
   target on dominant paths. It is a small option in `loss.py`.
3. **Optimal transport with a meaningful ground metric.** MCD's SWD runs over arbitrary feature indices; in
   the released code it reduces to a random-projection distance on one vector. Our position-supernode
   columns are token positions, so the 1-D Wasserstein distance along the prompt is exact and cheap (a
   difference of CDFs).
   - Routing to the token next to the gold fact then costs less than routing to a distractor sentence.
   - Variant: a fact-level ground metric, with distance 0 inside one fact sentence.
   - The output-node column has no position, so it needs a separate mass term.
   - Implement as a new `--graph-loss-type`.
4. **Periodic re-anchoring at low data** (`--membership-refresh-every 100` / `200`). MCD's periodic
   transcoder retraining was its largest ablation effect: without it, results fall below the base. Ours tied
   at full data (§4.9) and is untested at 100 prompts.
5. **Graph ramp** (MCD ramps its loss in over 100 steps). Ours is `--lambda-graph 0 --lambda-graph-final L`,
   a linear ramp over the whole run. An earlier version of this item named `--graph-warmup-steps 100`; that
   flag was a graph-only phase with no KD backward, the opposite of a ramp, and is removed. This is low
   priority: GRAD's lead appears earliest (steps 75–125), so a ramp may cost more than it gives.
6. **Transcoder features as nodes** inside our position supernodes: the top 100 features per token instead
   of neurons. This needs transcoders at every layer of both models; MCD trains each in about one epoch, and
   public transcoders exist for some small models. It is a larger build, after the screen.

*Controls and baselines the comparison needs:*
7. **Same-token-only GRAD.** Keep only edges whose source and target sit at the same position, plus the
   output node. This is an MCD-like graph inside our pipeline. Prediction: the held-out gain disappears if
   cross-token routing is what transfers.
8. **MCD as a baseline on our task**, plus MCD with the teacher's feature slots randomly permuted (the
   control their paper lacks). Their code supports Qwen3, Gemma3 and Llama3, not Qwen2.5. Either port the
   loss into `graph_kd.py`, or add a Qwen3 pair: Qwen3-4B → 0.6B runs their code as released.
9. **Scrambled teacher graph at the tuned temperature**, to re-check §4.10's −0.27 against the stronger
   baseline.
10. **An explicit iso-compute KD row.** At 100 prompts KD-1200 = KD-600, so the extra steps buy nothing;
    state this as a table row, as MCD does.

*Reporting rules (where MCD falls short):* tune on a validation split, not the reported test sets; report
seeds and paired tests for every table; run a scrambled-target control for every graph variant that wins.

**Protocol change (Dec 4, user): fine-tune the student before distilling.** This follows the MiniLLM / GKD
protocol.
1. Fine-tune the student on the gold calls of the same N training prompts. Keep the best checkpoint on a
   fixed validation split that is disjoint from every training subset.
2. Start KD, GRAD and CKA from that checkpoint, on the same N prompts.
3. Report "fine-tuning only" as a baseline row.

Why:
- Every §4.10 run started from the untouched student, which scores 0.0, so the first ~25 steps were mostly
  format learning.
- After the warm start, output KD has little left to give on the N prompts. Any held-out gain from GRAD
  then has to come from the teacher's routing.

The **teacher stays fine-tuned on the task.** It has to emit the synthetic call format. MiniLLM, GKD,
DistiLLM and Circuit Distillation all fine-tune their teachers too; MCD uses an off-the-shelf instruct
teacher only because its benchmarks are general instruction following. Optional variant: warm start on the
plain tool-call set (`generate_tool_dataset.py` without `--context`), which teaches format and tool choice
but no lookups.

**Decisions (Dec 4, user).**
- Build graphs only at real decision tokens: the first tool-name token plus the first token of each value.
  Later, rank tokens by teacher–student KL instead (item 17).
- Remove the candidate pools (item 14). **Done 2026-12-05:** a position node is the top 100 neurons at its
  token over all layers, the output node the top 100 over all neurons. Two member rules still to compare
  against that:
  - a fixed number of neurons per depth band at each token, binned by relative depth so 24- and 28-layer
    models match (exists: `--graph-position-bands b`, 100 per band);
  - the smallest set covering a fixed share of the token's total influence, capped for memory (not built).
- Test every output-node option in item 13 against the current node.

*Graph construction trials (Dec 4):*
11. **Full supernode adjacency.** Compare every supernode row, not just the output-node and last-token
    rows, so token→token routing (Raj's → manager → Mei) is trained. Clean the edges as MCD does: square
    them, or keep the teacher's top-K per row.
    - Cost scales with the number of target neurons; sources come free from each backward pass.
    - Keep 100 members per supernode as sources but use only the top 10–20 as targets (~10× today's
      targets), or sample a few extra rows per step.
    - All rows ran out of memory on 32 GB (§7.2), so this needs memory work or a 96 GB card.
12. **Distance screen.** Every tool-call run used JSD on |edge| shares.
    - Options that already exist but were never tried on tool calls: `kld`, `mse-norm`, and `rel-mse`
      with `--supergraph-aggregation raw-signed`, which keeps edge sign.
    - New options: squared-and-renormalised weights, teacher top-K, and the 1-D Wasserstein over token
      positions (item 3).
13. **Output node.** It is the top 100 neurons by direct-logit match (DLA), from every neuron at *any*
    position (`--output-node-positions all`, the default since 2026-12-05). The score of neuron j at token
    p uses only its activation there and its fixed projection onto the salient logits, so the last token
    has no privilege. Measured on the untrained student (40 decision-token cuts, mean 77 tokens; member
    choice only, no training):

    | output node | at the last token | tokens it spans | distinct (layer, neuron) | in last 2 layers |
    | --- | --- | --- | --- | --- |
    | 3% pool (old) | 7% | 45 | 48 | 47% |
    | every neuron, any token (default) | 2% | 51 | 30 | 78% |
    | every neuron, last token only | 100% | 1 | 100 | 53% |

    - The default node is about 30 late-layer neurons repeated across about 51 tokens. A write at an
      earlier token cannot reach the attributed logits directly, so this node mostly measures where a few
      logit-aligned neurons happen to be active. The pool had hidden some of this: it shares only 31 of
      100 neurons with the pool-based node (sd 12).
    - The last-token node shares 2 of 100 neurons with the default one, and 21 with the last-token
      position node.
    - This says what the nodes are, not which one trains better. Both are in the 2026-12-05 screen.

    Variants:
    - (a) DLA neurons at the last position only. **Exists:** `--output-node-positions last`.
    - (b) One logit node equal to the attribution target itself (the teacher-probability-weighted top
      logits minus the mean). Its row is every supernode's edge into the output, as in circuit tracing.
      Logit rows are no longer attributed (nothing read them, removed 2026-12-05), so this needs one
      extra target per graph.
    - (c) One logit node per teacher top token, or a contrast node logit(gold) − logit(strongest
      distractor). This shows which supernodes push toward Delhi rather than Dallas.
    - (d) No output node: the last-token row only.
14. **Symmetric member selection. Done 2026-12-05; the premise written here before was wrong.** This item
    said the teacher's graph contained its whole 1% pool as sources, about 25× more per position than the
    student's. It did not: both graphs always held supernode members only. The real asymmetry was node
    size. Nodes were filled from the pools (teacher 1%, student 3%), so 30% of the teacher's nodes and 11%
    of the student's were short of 100 members (§2), and a short source node carries less column mass for
    a reason that has nothing to do with routing. Both sides now take the top 100 per token from every
    neuron in one step, and every node has 100 members. Teacher targets and pinned memberships are rebuilt
    (cache version 2).
15. **Direct-effect edges.** Today an edge is a *total* effect: the gradient runs through attention
    patterns, norms and every intermediate MLP, so s→u→t is counted in both s→t and u→t.
    - Stop the first-order gradient through intermediate MLP blocks, so edges are direct effects as in
      circuit tracing. This matters most for item 11.
    - Keep the second-order path live, "frozen in the Jacobian, live in the value", so training still
      reaches the path's weights.
16. **Frozen attention patterns, in the same live-value way.** The existing `--freeze-attention` detaches
    the pattern. That would also stop the graph gradient from reaching W_Q / W_K, which is exactly the
    routing machinery. A plain detach is useful only as a contrast arm. Earlier, the RMSNorm freeze piled
    edge mass onto BOS, so that one is low priority.
17. **Choose the 4 graphed decision tokens by teacher–student disagreement** (KL at that token) instead of
    uniformly at random.
18. **Graph every decision token in the batch** (user, Dec 4). This means about 130 graphs per step instead
    of 4. At today's ~1.55 s per student graph (median 6.2 s per step for 4 graphs, 5090, seed-1 N=100 run)
    that is ~200 s per step, about 33 h per 600-step run. Cost controls:
    - Count only real choices: the first token of the tool name plus the first token of each value
      (~2.7 per call instead of 4.1). Later tool-name tokens are fixed once the first is chosen.
    - Fewer target neurons per scored supernode (item 19).
    - Run the graph term on all decision tokens of a subset of the batch's prompts.
    
    With the first two, the estimate is ~26 s per step (~4 h per run). Compare against 4 random tokens with
    everything else equal. A 16-per-step screen (seed 1) was not better than 4.
19. **Keep every member as a source but only the top m as targets.** Cost scales with targets: one backward
    pass per target, and a second one for the full gradient. Each source adds only a dot product, since one
    backward pass from a target gives the gradient at every earlier layer and token.
    - A row then averages the inbound routing of T's top-m members instead of all 100. That is noisier and
      biased toward T's most influential neurons.
    - The rule is identical for teacher and student, so the comparison stays consistent.
    - Check first, offline on cached graphs: compare rows built with m ∈ {10, 20, 50} targets against
      m = 100 by JSD. If the gap is well below the teacher–student JSD (~0.02–0.03), use the smaller m.
    - Use the same m for every row, so rows are equally reliable in the loss mean.
    - **Measured Dec 5 (§4.11): not faithful below m = 50**, and the top members are the wrong ones to keep:
      random or layer-spread members give a closer row at equal cost.
    - **Measured Dec 5 evening (§4.11): a fresh spread sample per visit is faithful at 8 members of the position
      node and 24 of the output node** (`--graph-row-sample 8,24`; row JSD 0.002 / 0.0055 from exact), a
      student graph at 0.22 s instead of 1.32 s. The same m for every row is the wrong rule: the output node's
      members are three times as unlike each other as a position node's.
20. **Faster edges.** *Status Dec 5 (§4.11): (b) is built, with truncated chunks and a sampled replay, ~4×
    per graph with the same edges. (a) and (a′) were scored offline from exact neuron edges and do not
    reproduce the current row: a signed sum keeps 24% of the |edge| mass, and squared edges do not order KD
    and GRAD students. (c) is untested.* Each target neuron currently costs its own forward and backward pass. The graph
    batch runs one copy of the sequence per target, and the full gradient replays it. The 100 members of a
    supernode share everything except the final read direction. Options, largest saving first:
    - **(a) Supernode-level targets.** Signed edges are linear in the target, so the raw-signed row of
      supernode T comes exactly from one backward pass of f_T = mean of its members' f_i. That is 1
      backward per row instead of 100, and the full K×K adjacency then costs about K backwards, fewer than
      today's 2 rows. The current |edge| aggregation normalises each member separately and is not linear.
    - **(a′) Squared edges without cancellation (MCD's squaring).** Backward-pass k random-sign
      combinations f_r = Σ r_i f_i, with r_i = ±1. Then E[(g_r · v_s)²] = Σ_i A_is² for every source at
      once.
      - Cost is k backwards per row, with k ≈ 4–8 for the student; the teacher can use many probes, since
        it is cached once.
      - Each edge estimate is unbiased; the normalised-row loss on top is slightly biased, so measure the
        variance offline first.
      - The arithmetic-era signed target looked like sign noise, which is why (a′) matters.
    - **(b) One shared forward.** Replace the per-target copies with batched vector–Jacobian products
      (`torch.autograd.grad(..., is_grads_batched=True)`, i.e. vmap). This is exact and saves the repeated
      forward, roughly a third of the first-order cost. Check that it works with `create_graph` / replay
      and the math attention kernel.
    - **(c) A linearised replacement for attribution.** Freeze attention patterns and norms, and treat MLP
      outputs as leaves (items 15–16). The backward pass then has no MLP Jacobians, and the edges are
      direct effects.
    
    With (a) / (a′), cost no longer scales with supernode size. The 100-member cap and the 300-member
    out-of-memory error came from per-member targets, so larger or threshold-sized supernodes become
    affordable. Teacher graphs are computed once and cached, so the speedups matter mainly for the student.

**Methods testbed: `toolcall_ctx2`.** It stays the dataset for the graph-method trials:
- It is the only task with a confirmed, scrambled-controlled GRAD gain.
- Prompts are short: Qwen tokens median 61, 10th–90th percentile 50–108, with ~4.1 decision tokens per call.
- The fine-tuned teacher (0.99 / 0.96) and the teacher caches already exist.
- Test prompts are unlimited, and difficulty is a generator flag.

The bottleneck for method screening is statistical power, not compute: the margin over tuned KD (~+0.02)
is about the size of seed noise. Remedies:
- Evaluate on 1000 test prompts per split instead of 500.
- Compare arms paired on the same prompts and seed (McNemar).
- Track lower-noise readouts: two-hop accuracy and routing distance to the teacher.
- Screen at N = 50, where the τ = 1 gain was largest.
- If the margin is still too small to separate methods, generate a harder sibling: every lookup two-hop,
  more distractor facts. It needs one teacher fine-tune plus the §7 gate.

Public routing benchmarks (CLUTRR, entity tracking) come after the recipe is fixed.

### 7.2 Settings chosen under compute limits (current tool-call config)

These were set to fit one 32 GB RTX 5090 (peak ~25 GB) at ~8–12 s per graph step. Revisit them with a 96 GB
card or memory work.

| Setting | Current | Unconstrained | Why / evidence |
|---|---|---|---|
| Rows scored | 2 (output node + last token), and only those rows attributed (`--graph-rows last --graph-restrict-rows`) | All rows, i.e. token→token edges such as Raj's → manager | No longer a memory limit (668fd49): exact all-rows graphs cost 2.7 s per student graph at 14 GB, ~15 s per step at 4 graphs. First run Dec 5 (§4.11) |
| Neurons per supernode | 100 | 300+ | 300 ran out of memory at student-graph batch 6 on 32 GB (Dec 2). Going 10 → 100 raised the captured effect from ~7% to ~29% |
| Graphs per step | 4 decision tokens of ~90 choice tokens in the batch | Every one | 16 per step (seed 1) was not better: +0.038 / +0.045 vs +0.046 / +0.071. Every decision token costs ~26 s per step with exact rows and a 16-row replay; first run Dec 5 (§4.11) |
| GRAD schedule | 600 steps (~80 min) | 1200, like KD | The graph loss is still falling at 600 (0.038 → 0.021) |
| Member selection | Top 100 per token over all layers by influence; output node top 100 by direct logit match; chosen from every neuron on both sides (no pool since 2026-12-05) | Depth-banded or coverage-sized nodes (§7.1 Decisions); output-node variants (item 13) | Until Dec 5 nodes were filled from per-layer pools (teacher 1%, student 3%), which left 30% / 11% of nodes short of 100. Not a compute limit: scoring every neuron costs one forward and backward |
| Model pair | Qwen2.5-1.5B → 0.5B | A 7–8B teacher | Fits one 32 GB card |
| Members attributed per scored row | Screening runs from Dec 5 evening: 8 of the position node's 100 and 24 of the output node's, a fresh spread sample per visit (`--graph-row-sample 8,24`). Runs before that: all 100 + 100 | All | A 600-step run is 17–22 min instead of 66. Dec 6, three seeds: exact rows with the gradient replayed on 32 rows (`--graph-replay-rows 32`, 1.4× the sampled graph's time) do at least as well and are ahead early on held-out tools; which of the two screening uses is open (§4.11). Sampled rows are JSD 0.002 / 0.0055 from exact, but the graph gradient is noisier (norm ~1.5× the exact run's) and the reported graph loss is 1.3–1.6× the exact one (§4.11) |
| Graph-setting screens | 1 seed | 3 | Cost |
| Eval | 500 test prompts per split (±~0.015) | 1000 | Eval time |

Settings that save memory or time without changing results:
- Replay full gradient: the same gradient to 1e-16.
- Shared-forward first pass and truncated chunks (668fd49): the same edges (float32: loss to 6e-8, gradient
  cosine 1.0000000).
- Row chunking (student-graph batch 16, teacher 8), halving on out-of-memory.
- Teacher targets cached and reused across runs.
- Pinned memberships cached on disk.
- `--graph-gc step`.
- `--graph-replay-shared` (b391acf): each replay chunk from one forward with the backward batched over its
  targets. Same rows; gradient equal to float32 rounding inside the model's RMSNorm. Pays from about 32 targets
  a chunk, and uses less memory.
- `gc.freeze()` before the training loop and `--grad-metrics-device cuda` (fa92f44): 0.15 s and 0.5 s less per
  step on the 0.5B student.
- No `--offload-teacher` on 32 GB cards.

---

## 8. Where things are

- **Code:** `src/training/` (trainers: `graph_kd.py` and the baselines), `src/graph_loss/` (attribution
  graphs and loss), `src/experiments/` (diagnostics for the current method; see its README),
  `src/generate_tool_dataset.py` (tool-call datasets).
- **Removed code (2026-12-05).** The tree keeps only the current iteration, because old commits keep the
  rest: delete what is not needed and fetch it from git when it is. The last commit with every earlier
  construction, generator, diagnostic and plot script is **`fb94db6`**.
  - Read a file: `git show fb94db6:src/graph_loss/anova_node_labels.py`.
  - Bring one back: `git checkout fb94db6 -- src/<path>`.
  - Reproduce an old run: check out the commit in its `code_commit` (runs before 2026-12-04 show
    `pre-provenance`; use `fb94db6` or the commit dated just before the run).
  - The dataset loader and graders for the older datasets (integer, CoT, equation answers) are still in
    `src/utils.py`, so the baselines and evals still run on them.
- **Run index (committed):** `results/index.jsonl`, one line per run with config, commit and headline
  numbers. Rebuild it with `src/experiments/build_run_index.py` (§6 Bookkeeping).
- **Results on the laptop (not committed):**
  - `results/toolcall_5090/`: every 5090 tool-call run (JSON histories, curves, `membership_check_s1.json`).
  - `results/toolcall_lowdata/`: low-data runs, baselines, temperature runs and screens.
- **Results in the repo:** `results/` (`anova_study`, `baselines`, `standard_kd`, `sft`, `bos_mechanism`,
  `swap_graph`, `mix3`, `flops`).
- **Results on Drive** (`Math Circuit Distillation (ESE 5460)/FINAL_RESULTS/`): tool-call runs only since
  the 2026-12-05 cleanup. `toolcall/` (first runs; `toolcall/models/` holds the teachers and KD students),
  `toolcall_5090_*` (low-data, temperature, sweep and screen runs; `toolcall_5090_n100_v2` = pool-free
  code), `graph_dumps`, `graph_diag`, `vast_logs`. Each run directory has `<name>.json` (full history:
  per-step losses, gradient metrics, evals, config) and `training_curves.png`.
- **Teacher target caches:** Drive `cache/` (version 2 only). **Datasets:** Drive `datasets/` (the six
  tool-call sets).
- **Drive archive:** `archive_pre_toolcall/` holds everything from the earlier iterations, moved and not
  deleted: `FINAL_RESULTS/` (`22_add`, `graph_anova_study` and `standard_kd` with the three 22_add models,
  `factors` with the mix3 models, `svamp*`, `mix3`, `families`, `lowdata`, `bind`, `chain*`, heatmaps),
  `datasets/`, `cache_v1/` (teacher targets built with the candidate pool), `results/`, `sft_models/`,
  `notebooks/`. A run of an old commit needs its folders moved back, or `DIR_ROOT` pointed at the archive.
- **Student weights of finished sweep runs are not kept.** On 2026-12-05 the `final_checkpoint` of 34
  tool-call runs (31 GB) went to the Drive trash; every run's history JSON stayed. Kept: all of
  `toolcall/models/` and the KD / GRAD pair in `toolcall_5090_n100_ckpt`. `CLEANUP_2026-12-05.txt` in the
  project folder lists every move and removal.
- **Paper:** `latex/graph_distillation/paper.tex` (22_add result; outdated, and its plot scripts are among
  the removed code).

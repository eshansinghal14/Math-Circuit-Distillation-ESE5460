# experiments/

Diagnostics and tooling for the current method (tool-call data, position supernodes plus an output node).
Nothing here is imported by the training or graph-building code. Run them as modules from `src/`:

```
python -m experiments.<name> --help
```

Each script's module docstring explains how to read its output.

| script | what it does | needs a GPU |
| --- | --- | --- |
| `precompute_teacher_targets.py` | Builds the teacher's graph target for every training prompt (or every decision-token cut) once and stores it in the cache `graph_kd` reads. Pass the same teacher-side flags as the training run; both print the cache file they use. | yes for real models |
| `dump_decision_graphs.py` | Dumps each listed model's decision-token supergraphs on test prompts in the teacher-cache format, with its greedy call and whether it is right. Input to the two `toolcall_*` scripts. | yes |
| `toolcall_graph_compare.py` | From those dumps: how far each model's two scored rows are from the teacher's (JSD), and whether that distance tracks its errors. | no |
| `toolcall_routing_content.py` | From teacher targets: how much of the scored rows' inbound share comes from the lookup chain, the distractor facts, the tool list and the request. | no |
| `graph_distance.py` | The gate: scores models with the trainer's graph loss against the teacher's target, without training. Tells whether KD alone already brings the student's graph to the teacher's. | yes |
| `membership_check.py` | Do pinned memberships go stale? Graph loss through the pinned members versus members re-chosen on the trained student, and their overlap. Takes `graph_kd`'s own arguments. | yes |
| `kd_grad_tokens.py` | Which prompt tokens the KD gradient reaches at a decision token. | yes |
| `kd_grad_vs_routing.py`, `kd_vs_route_roles.py` | Compare that KD gradient with the teacher graph's routing, by fact and by token role. | no |
| `baseline_acc.py` | Test accuracy of any models on any datasets with the trainers' eval. | yes for real models |
| `build_run_index.py` | Rebuilds `results/index.jsonl`, one line per run with its config, code commit and headline numbers. Run and commit it after pulling results. | no |
| `plot_poster.py` | Poster figures from the tool-call run histories. | no |

Scripts for earlier iterations (ANOVA / arithmetic / SVAMP diagnostics, the paper's plot scripts, the swap
graph) were removed on 2026-12-05. They are in commit `fb94db6`:
`git show fb94db6:src/experiments/<name>.py`.

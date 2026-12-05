"""The new attribution path (shared-forward first pass, truncated chunks, sampled replay) against the old one.

Run from the code dir on the GPU. OLD = a forward copy per target on the whole prompt through every layer and the
unembedding, products for the source-vector backward kept. NEW = the committed defaults.
  1. float32 student: loss and full parameter gradient, OLD vs NEW (must agree to rounding).
  2. bf16, as trained: teacher targets OLD vs NEW; seconds per student graph and peak memory.
  3. every supernode's row: seconds per graph, peak memory.
"""
import argparse
import gc
import random
import sys
import time
import traceback

import torch

sys.path.insert(0, ".")
from utils import load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student, subset_train_data  # noqa: E402
import graph_loss.training as GT  # noqa: E402
import graph_loss.attribution.attribute as AT  # noqa: E402
import graph_loss.attribution.context as CTX  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402

NEW = {"on": True}
_orig = CTX.HFAttributionContext.compute_neuron_rows


def _rows(self, rows, *, create_graph, math_attention=None, truncate=True, detach=False):
    return _orig(self, rows, create_graph=create_graph, math_attention=math_attention,
                 truncate=NEW["on"], detach=detach and NEW["on"])


CTX.HFAttributionContext.compute_neuron_rows = _rows
cos = torch.nn.functional.cosine_similarity


def use(new):
    NEW["on"] = new
    AT._SHARED_FORWARD["ok"] = new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-cuts", type=int, default=8)
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    set_bos_mode("on")
    dev = torch.device("cuda")
    train, _ = load_data("toolcall_ctx2", test_limit=10)
    sub = subset_train_data(train, 100, 1)
    teacher, tok = load_model(args.teacher)
    teacher.eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    t_ad = HFLlamaGraphAdapter(teacher, tok, dev)
    cut_p, cut_a, _ = decision_token_cuts(tok, list(sub.keys()), list(sub.values()))
    idx = sorted(random.Random(0).sample(range(len(cut_p)), args.n_cuts))
    cuts = [(cut_p[i], cut_a[i]) for i in idx]

    def cfg(dtype=torch.bfloat16, replay_rows=0, batch=16, rows="last", tbatch=8):
        return GT.GraphAuxConfig(
            graph_dtype=dtype, top_k_logits=0.95, temperature=2.0, teacher_graph_batch_size=tbatch,
            student_graph_batch_size=batch, nodes_per_label=100, graph_loss_type="jsd",
            dataset_name="toolcall_ctx2", graph_rows=rows, restrict_target_rows=True,
            full_graph_gradient=True, full_graph_gradient_replay=True, replay_rows=replay_rows)

    def teacher_targets(new, rows="last", n=None):
        use(new)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tg = [GT._compute_teacher_target(p, a, t_ad, cfg(rows=rows), dev) for p, a in cuts[:n]]
        torch.cuda.synchronize()
        return tg, (time.perf_counter() - t0) / len(tg)

    targets_old, t_old = teacher_targets(False)
    targets, t_new = teacher_targets(True)
    targets, t_new = teacher_targets(True)
    print("=== teacher target (2 scored rows), bf16")
    print(f"  seconds per graph: old {t_old:.3f}, new {t_new:.3f}")
    d = [float((a[0].supernode_adjacency_matrix.float() - b[0].supernode_adjacency_matrix.float()).abs().max())
         for a, b in zip(targets_old, targets)]
    same = all(a[0].supernodes == b[0].supernodes for a, b in zip(targets_old, targets))
    print(f"  same member neurons: {same} | largest change of a row share: mean {sum(d) / len(d):.1e}, max {max(d):.1e}",
          flush=True)

    def runner(student, s_ad):
        params = [p for p in student.parameters() if p.requires_grad]

        def one(i, c, tg=None):
            student.zero_grad(set_to_none=True)
            (sg, ids, dla), (p, a) = (tg or targets)[i], cuts[i]
            loss, _ = GT.compute_prompt_graph_loss(prompt=p, student_adapter=s_ad, config=c, teacher_supergraph=sg,
                                                   logit_token_ids=ids, teacher_dla_logits=dla, answer=a)
            loss.backward()
            return float(loss.detach())

        def flat():
            return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).float().flatten()
                              for p in params])
        return one, flat

    if "fp32" not in args.skip:
        try:
            s32, _ = load_student(args.student, "float32")
            s32.train()
            one, flat = runner(s32, HFLlamaGraphAdapter(s32, tok, dev))
            print("\n=== float32 student, old vs new path (2 scored rows, every row replayed)")
            for i in range(4):
                use(False)
                l0 = one(i, cfg(torch.float32, batch=8))
                g0 = flat()
                use(True)
                l1 = one(i, cfg(torch.float32, batch=8))
                g1 = flat()
                print(f"  cut {i + 1}: loss {l0:.8f} vs {l1:.8f} (diff {abs(l0 - l1):.1e}) | gradient cos "
                      f"{float(cos(g0, g1, dim=0)):.7f}, |diff|/|g| {float((g0 - g1).norm() / g0.norm()):.1e}", flush=True)
                del g0, g1
            del s32, one, flat
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()

    student, _ = load_student(args.student, "bfloat16")
    student.train()
    one, flat = runner(student, HFLlamaGraphAdapter(student, tok, dev))
    print("\n=== bf16 student: seconds per graph (2 scored rows x 100 targets; mean over cuts), peak memory, loss")
    for name, new, c in (("OLD, every row replayed", False, cfg()),
                         ("NEW, every row replayed", True, cfg()),
                         ("NEW, 64 rows replayed", True, cfg(replay_rows=64)),
                         ("NEW, 32 rows replayed", True, cfg(replay_rows=32)),
                         ("NEW, 16 rows replayed", True, cfg(replay_rows=16)),
                         ("NEW, 16 rows replayed, replay chunk 32", True, cfg(replay_rows=16, batch=32)),
                         ("NEW, 8 rows replayed", True, cfg(replay_rows=8))):
        try:
            use(new)
            one(0, c)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ls = [one(i, c) for i in range(len(cuts))]
            torch.cuda.synchronize()
            print(f"  {name:40s} {(time.perf_counter() - t0) / len(cuts):6.3f}s  peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:5.1f} GB  mean loss {sum(ls) / len(ls):.5f}", flush=True)
        except Exception:
            traceback.print_exc()

    if "all" not in args.skip:
        print("\n=== every supernode's row (--graph-rows all), NEW path")
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            tg_all, t = teacher_targets(True, rows="all", n=3)
            n_t = int(tg_all[0][0].supernode_adjacency_matrix.shape[0])
            print(f"  teacher target: {t:6.2f}s per graph ({n_t} rows), peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:5.1f} GB", flush=True)
            for name, c in (("student, 64 rows replayed", cfg(rows="all", replay_rows=64)),
                            ("student, 128 rows replayed", cfg(rows="all", replay_rows=128)),
                            ("student, 256 rows replayed", cfg(rows="all", replay_rows=256))):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ls = [one(i, c, tg_all) for i in range(3)]
                torch.cuda.synchronize()
                print(f"  {name:40s} {(time.perf_counter() - t0) / 3:6.2f}s per graph  peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:5.1f} GB  loss {', '.join(f'{x:.5f}' for x in ls)}",
                      flush=True)
        except Exception:
            traceback.print_exc()
    print("FINAL_CHECK_DONE")


if __name__ == "__main__":
    main()

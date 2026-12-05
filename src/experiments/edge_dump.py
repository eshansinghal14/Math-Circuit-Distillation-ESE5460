"""Dump the neuron-level inbound edges of the two scored supernodes, for offline checks of cheaper ways to merge them.

Run from src/ on the GPU machine. Per model and held-out decision-token cut: A [targets, sources] (the exact rows the
trainer attributes: one backward per target), the membership, and each target's activation and
d(attributed prediction)/d(activation), so merged-target variants can be emulated without new backward passes.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, ".")
from utils import load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student  # noqa: E402
import graph_loss.training as GT  # noqa: E402
from graph_loss.create_graph import create_graph  # noqa: E402
from graph_loss.freeze import without_gradient_checkpointing  # noqa: E402
from graph_loss.graph import last_row_supernodes  # noqa: E402
from graph_loss.hf_adapter import HFLlamaGraphAdapter  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402


def member_signs(adapter, input_ids, dtype, logit_ids, ref_logits, temperature, locs):
    """(activation, d prediction / d activation) of the neurons in ``locs`` [k, 3], as attribute.score_neurons scores."""
    batch = input_ids.unsqueeze(0)
    mlp_in, mlp_out, handles = {}, {}, []
    handles.append(adapter.embed_tokens.register_forward_hook(lambda m, i, o: o.detach().requires_grad_(True)))
    for idx, layer in enumerate(adapter.layers):
        handles.append(layer.mlp.register_forward_pre_hook(
            lambda m, inputs, idx=idx: mlp_in.__setitem__(idx, inputs[0].detach())))
        handles.append(layer.mlp.register_forward_hook(lambda m, i, o, idx=idx: mlp_out.__setitem__(idx, o)))
    try:
        with torch.enable_grad(), without_gradient_checkpointing(adapter.model), adapter.autocast_context(dtype):
            logits = adapter.model(input_ids=batch, attention_mask=torch.ones_like(batch), use_cache=False
                                   ).logits[0, -1].float()
            ref = (ref_logits if ref_logits is not None else logits).detach().float().to(logits.device)
            probs = torch.softmax(ref / temperature, -1)
            ids = logit_ids.to(logits.device).long().reshape(-1)
            w = probs[ids]
            w = w / w.sum().clamp(min=1e-12)
            target = (w * logits[ids]).sum() - logits.mean()
            grads = torch.autograd.grad(target, [mlp_out[i] for i in range(adapter.n_layers)], allow_unused=True)
    finally:
        for h in handles:
            h.remove()
    act, dl = torch.zeros(len(locs)), torch.zeros(len(locs))
    with torch.no_grad():
        for layer in sorted(set(locs[:, 0].tolist())):
            sel = (locs[:, 0] == layer).nonzero().flatten()
            acts, out_rows = adapter.layer_activations(layer, mlp_in[layer][0])
            g = grads[layer][0].to(out_rows.dtype)
            pos, neu = locs[sel, 1].to(acts.device), locs[sel, 2].to(acts.device)
            act[sel] = acts[pos, neu].float().cpu()
            dl[sel] = (g[pos] * out_rows[neu]).sum(-1).float().cpu()
    return act, dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--dataset", default="toolcall_ctx2_unseen")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--out", default="/content/edge_dump")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    set_bos_mode("on")
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    _, test = load_data(args.dataset)
    every = sorted(test.items())
    items = every[::max(1, len(every) // args.n)][: args.n]
    teacher, tok = load_model(args.teacher)
    models = {"teacher": teacher}
    for spec in args.model:
        label, path = spec.split("=", 1)
        models[label] = load_student(path, "bfloat16")[0]
    adapters = {}
    for label, m in models.items():
        m.eval()
        for p_ in m.parameters():
            p_.requires_grad_(False)
        adapters[label] = HFLlamaGraphAdapter(m, tok, dev)

    def build(label, prompt, logit_ids=None, dla=None):
        with torch.enable_grad():
            return create_graph(adapters[label], prompt, nodes_per_label=100, attribution_targets=logit_ids,
                                dla_model_logits=dla, top_k_logits=0.95, temperature=args.temperature,
                                batch_size=args.batch, dtype=None if label == "teacher" else torch.bfloat16,
                                build_create_graph=False, detach_result=True, target_rows="last")

    cuts = []
    for prompt, answer in items:
        cut_p, _, ks = decision_token_cuts(tok, [prompt], [answer])
        cuts += [(cp, prompt, k) for cp, k in zip(cut_p, ks)]
    print(f"{len(items)} problems, {len(cuts)} cuts", flush=True)
    dumps = {label: [] for label in models}
    t0 = time.perf_counter()
    for n, (cp, prompt, k) in enumerate(cuts):
        t_res = build("teacher", cp)
        entry = GT._teacher_target_entry(t_res.supergraph, t_res.logit_token_ids, t_res.target_position_logits)
        _, logit_ids, dla = GT._teacher_target_from_entry(entry, dev)
        for label in models:
            res = t_res if label == "teacher" else build(label, cp, logit_ids, dla)
            sn = res.supergraph.supernodes
            labels = [l[0] for l in res.supergraph.supernode_labels]
            scored = sorted(last_row_supernodes(res.supergraph.supernode_labels))
            targets = sorted({i for t in scored for i in sn[t]})
            locs = res.graph.neuron_locations.cpu()
            ad = adapters[label]
            act, dl = member_signs(ad, ad.ensure_tokenized(cp), None if label == "teacher" else torch.bfloat16,
                                   logit_ids, None if label == "teacher" else dla, args.temperature,
                                   locs[targets])
            dumps[label].append({
                "cut": cp, "problem": prompt, "k": k, "labels": labels, "scored": scored, "supernodes": sn,
                "targets": targets, "locations": locs.to(torch.int32), "n_neurons": int(res.graph.n_neurons),
                "A": res.graph.adjacency_matrix[targets].float().cpu(),
                "W": res.supergraph.supernode_adjacency_matrix[scored].float().cpu(),
                "act": act, "dlogit_dact": dl,
            })
            if label != "teacher":
                del res
        del t_res
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(cuts)} cuts, {time.perf_counter() - t0:.0f}s", flush=True)
    for label, rows in dumps.items():
        torch.save(rows, os.path.join(args.out, f"{label}.pt"))
        print("wrote", label, len(rows))
    print("DUMP_DONE")


if __name__ == "__main__":
    main()

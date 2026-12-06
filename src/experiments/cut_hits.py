"""Per decision token (the cuts graph_distance graphs): is each model's teacher-forced next token right, and its KD loss.

    cd src && python /content/cut_hits.py <teacher> <n> <out.json> label=path [label=path ...]

Same problems and cuts as graph_distance --decision-tokens --n <n> on toolcall_ctx2_unseen.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from utils import PromptAnswerDataset, collate_fn, load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student, student_autocast  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402

teacher_path, n, out_path, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
DATASET = "toolcall_ctx2_unseen"
set_bos_mode("on")
dev = torch.device("cuda")
_, test = load_data(DATASET)
every = sorted(test.items())
items = every[::max(1, len(every) // n)][:n]
teacher, tok = load_model(teacher_path)
teacher.eval()


def answer_input(prompt, answer):
    b = collate_fn([PromptAnswerDataset(DATASET, {prompt: answer}, tok)[0]], pad_id=tok.eos_token_id)
    return b["input_ids"].to(dev), int(b["response_mask"][0].nonzero()[0])


cuts = [decision_token_cuts(tok, [p], [a], "choice") for p, a in items]
t_logp, gold, rows = [], [], []
for index, ((prompt, answer), (cut_p, cut_a, ks)) in enumerate(zip(items, cuts)):
    ids, first = answer_input(prompt, answer)
    with torch.no_grad():
        lp = teacher(ids).logits[0, [first - 1 + k for k in ks]].float().log_softmax(-1)
    t_logp.append(lp)
    gold.append(ids[0, [first + k for k in ks]])
    for i, (cp, ca) in enumerate(zip(cut_p, cut_a)):
        rows.append({"problem": index, "prompt": cp, "answer": str(ca), "gold": tok.decode([int(gold[-1][i])]),
                     "teacher_p_gold": float(lp[i, gold[-1][i]].exp()), "teacher_hit": bool(lp[i].argmax() == gold[-1][i])})
del teacher
torch.cuda.empty_cache()
out = {"n": n, "cuts": rows, "models": {}}
for spec in specs:
    label, path = spec.split("=", 1)
    model, _ = load_student(path, "float32")
    model.eval()
    hits, kls, pg = [], [], []
    for (prompt, answer), (cut_p, cut_a, ks), lp, g in zip(items, cuts, t_logp, gold):
        ids, first = answer_input(prompt, answer)
        with torch.no_grad(), student_autocast():
            logits = model(ids).logits[0, [first - 1 + k for k in ks]].float()
        ls = logits.log_softmax(-1)
        for i in range(len(ks)):
            hits.append(bool(ls[i].argmax() == g[i]))
            kls.append(float((lp[i].exp() * (lp[i] - ls[i])).sum()))
            pg.append(float(ls[i, g[i]].exp()))
    out["models"][label] = {"hit": hits, "kl": kls, "p_gold": pg}
    print(f"{label:6s} decisions right {sum(hits)}/{len(hits)} = {sum(hits) / len(hits):.3f} | mean KD loss {sum(kls) / len(kls):.4f}", flush=True)
    del model
    torch.cuda.empty_cache()
print("teacher decisions right", sum(r["teacher_hit"] for r in rows), "/", len(rows))
json.dump(out, open(out_path, "w"), indent=1)
print("wrote", out_path)

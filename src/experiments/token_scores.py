"""Format-free scores for every answer token and every prompt token of a dataset's test problems.

    cd src && python experiments/token_scores.py <teacher> <dataset> <n> <out.json> label=path [label=path ...]

Answer tokens (teacher-forced on the gold answer), per token k:
  hand       1 if the hand-written rule (training.graph_kd.decision_token_cuts, "choice") picks it
  t_ent      entropy of the teacher's next-token distribution
  t_hit      teacher's argmax is the gold token
  swap       KL(teacher | real prompt  ||  teacher | another problem's prompt, same answer prefix), mean of
             N_SWAP other problems: how much the prediction depends on this prompt's content
  per model: kl (KL teacher || model, tau 1), kl2 (tau 2), hit, p_gold, ent
Prompt tokens, per position i >= 1: the token's negative log-likelihood under the teacher and under each
model (surprisal: template tokens are predictable, content is not).
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from utils import PromptAnswerDataset, collate_fn, load_data, load_model, set_bos_mode  # noqa: E402
from training.utils import load_student, student_autocast  # noqa: E402
from training.graph_kd import decision_token_cuts  # noqa: E402

teacher_path, DATASET, n, out_path, specs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
N_SWAP = 3
set_bos_mode("on")
dev = torch.device("cuda")
_, test = load_data(DATASET)
every = sorted(test.items())
items = every[::max(1, len(every) // n)][:n]
teacher, tok = load_model(teacher_path)
teacher.eval()


def answer_input(prompt, answer):
    b = collate_fn([PromptAnswerDataset(DATASET, {prompt: answer}, tok)[0]], pad_id=tok.eos_token_id)
    ids = b["input_ids"].to(dev)
    mask = b["response_mask"][0]
    return ids, int(mask.nonzero()[0]), int(mask.sum())


def kl(lp, lq):
    return (lp.exp() * (lp - lq)).sum(-1)


def run(model, ids, autocast):
    with torch.no_grad():
        if autocast:
            with student_autocast():
                return model(ids).logits[0].float()
        return model(ids).logits[0].float()


problems, t_logits = [], []
for index, (prompt, answer) in enumerate(items):
    ids, first, n_ans = answer_input(prompt, answer)
    logits = run(teacher, ids, False)
    ans_pos = [first - 1 + k for k in range(n_ans)]
    lp = logits[ans_pos].log_softmax(-1)
    gold = ids[0, first:first + n_ans]
    _, _, hand_ks = decision_token_cuts(tok, [prompt], [answer], "choice")
    swaps = torch.zeros(n_ans, device=dev)
    for j in range(1, N_SWAP + 1):
        other = items[(index + j * 7) % len(items)][0]
        ids2, first2, n2 = answer_input(other, answer)
        assert n2 == n_ans
        lp2 = run(teacher, ids2, False)[[first2 - 1 + k for k in range(n_ans)]].log_softmax(-1)
        swaps += kl(lp, lp2) / N_SWAP
    # prompt-token surprisal: logits at i-1 predict token i, i = 1 .. first-1
    plp = logits[: first - 1].log_softmax(-1)
    p_nll = (-plp.gather(1, ids[0, 1:first, None])[:, 0]).tolist()
    problems.append({
        "prompt": prompt, "answer": str(answer), "first": first,
        "prompt_tokens": [tok.decode([int(t)]) for t in ids[0, :first]],
        "answer_tokens": [tok.decode([int(t)]) for t in gold],
        "prefix": [tok.decode(gold[:k].tolist()) if k else "" for k in range(n_ans)],
        "hand": [int(k in set(hand_ks)) for k in range(n_ans)],
        "t_ent": (-(lp.exp() * lp).sum(-1)).tolist(),
        "t_hit": (lp.argmax(-1) == gold).tolist(),
        "t_p_gold": lp.gather(1, gold[:, None])[:, 0].exp().tolist(),
        "swap": swaps.tolist(),
        "prompt_nll": {"teacher": p_nll},
        "models": {},
    })
    t_logits.append(logits[ans_pos].cpu())
    if index % 50 == 0:
        print(f"teacher {index + 1}/{len(items)}", flush=True)
del teacher
torch.cuda.empty_cache()

for spec in specs:
    label, path = spec.split("=", 1)
    model, _ = load_student(path, "float32")
    model.eval()
    hits = total = 0
    for (prompt, answer), prob, tl in zip(items, problems, t_logits):
        ids, first, n_ans = answer_input(prompt, answer)
        logits = run(model, ids, True)
        sl = logits[[first - 1 + k for k in range(n_ans)]]
        gold = ids[0, first:first + n_ans]
        tl = tl.to(dev)
        ls, lt = sl.log_softmax(-1), tl.log_softmax(-1)
        prob["models"][label] = {
            "kl": kl(lt, ls).tolist(),
            "kl2": kl((tl / 2).log_softmax(-1), (sl / 2).log_softmax(-1)).tolist(),
            "hit": (ls.argmax(-1) == gold).tolist(),
            "p_gold": ls.gather(1, gold[:, None])[:, 0].exp().tolist(),
            "ent": (-(ls.exp() * ls).sum(-1)).tolist(),
        }
        plp = logits[: first - 1].log_softmax(-1)
        prob["prompt_nll"][label] = (-plp.gather(1, ids[0, 1:first, None])[:, 0]).tolist()
        hits += sum(prob["models"][label]["hit"])
        total += n_ans
    print(f"{label:14s} answer tokens right {hits}/{total} = {hits / total:.3f}", flush=True)
    del model
    torch.cuda.empty_cache()

os.makedirs(os.path.dirname(out_path), exist_ok=True)
json.dump({"dataset": DATASET, "n": len(items), "problems": problems}, open(out_path, "w"))
print("wrote", out_path)

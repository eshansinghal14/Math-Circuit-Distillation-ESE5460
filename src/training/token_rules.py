"""Format-free rules for where the graph term looks (2026-12-09).

Decision tokens (--graph-position scored-tokens): an answer token gets a graph when both
  swap     KL(teacher | this prompt || teacher | another training prompt, same answer prefix), the mean over
           N_SWAP other prompts: the prediction depends on this prompt's content, and
  raw KL   KL(teacher || the student before training) at that token: the student does not have it for free
exceed --decision-score-threshold, and the teacher's own top token there is the gold one.

Source mask (--graph-filler-variability): a token string whose share of the teacher's decision row barely
changes from graph to graph (coefficient of variation <= the threshold, judged only when the string is in
at least MIN_PRESENCE of the graphs) is filler; the scored rows are compared on the other sources.

Neither reads the prompt format. Offline on toolcall_ctx2_unseen the first keeps about the tokens of the
hand rule (decision_token_cuts) and the second about the tokens of the frequency mask, with the same error
signal (docs/RESEARCH_NOTES.md 4.11).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

import torch

from graph_loss.graph import OUTPUT_NODE_LABEL, label_token, last_row_supernodes
from utils import PromptAnswerDataset, collate_fn

N_SWAP = 3
MIN_PRESENCE = 0.2
KL_FLAG = 0.5     # token_kl_stats: a token counts as "far from the teacher" above this KL


def _kl(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
    return (lp.exp() * (lp - lq)).sum(-1)


def score_answer_tokens(teacher, student, tok, dataset_name: str, train_data: Dict[str, Any],
                        device: torch.device, autocast) -> Dict[str, Dict[str, list]]:
    """prompt -> {"swap", "raw_kl", "t_hit"}, one value per answer token, teacher-forced on the gold answer.

    ``student`` is the run's student before any step; ``autocast`` its forward context. KLs at temperature 1.
    """
    items = list(train_data.items())

    def answer_logits(model, prompt, answer, ctx):
        b = collate_fn([PromptAnswerDataset(dataset_name, {prompt: answer}, tok)[0]], pad_id=tok.eos_token_id)
        ids = b["input_ids"].to(device)
        mask = b["response_mask"][0]
        first, n = int(mask.nonzero()[0]), int(mask.sum())
        with torch.no_grad():
            if ctx is None:
                logits = model(ids).logits[0].float()
            else:
                with ctx():
                    logits = model(ids).logits[0].float()
        return logits[first - 1:first - 1 + n].log_softmax(-1), ids[0, first:first + n]

    scores: Dict[str, Dict[str, list]] = {}
    for index, (prompt, answer) in enumerate(items):
        lp, gold = answer_logits(teacher, prompt, answer, None)
        swap = torch.zeros(lp.shape[0], device=lp.device)
        used = 0
        for j in range(1, N_SWAP + 1):
            other = items[(index + j * 7) % len(items)][0]
            if other == prompt:
                continue
            lp2, _ = answer_logits(teacher, other, answer, None)
            if lp2.shape[0] != lp.shape[0]:
                continue
            swap += _kl(lp, lp2)
            used += 1
        ls, _ = answer_logits(student, prompt, answer, autocast)
        scores[prompt] = {
            "swap": (swap / max(used, 1)).tolist(),
            "raw_kl": _kl(lp, ls).tolist(),
            "t_hit": (lp.argmax(-1) == gold).tolist(),
        }
    return scores


def select_scored_tokens(scores: Dict[str, Dict[str, list]], threshold: float) -> Dict[str, List[int]]:
    """prompt -> answer-token indices with min(swap, raw KL) > threshold where the teacher is right.

    A problem with none keeps its single highest-scoring token, so every problem can be drawn.
    """
    out: Dict[str, List[int]] = {}
    for prompt, s in scores.items():
        score = [min(a, b) if hit else float("-inf") for a, b, hit in zip(s["swap"], s["raw_kl"], s["t_hit"])]
        ks = [k for k, v in enumerate(score) if v > threshold]
        if not ks and score:
            ks = [max(range(len(score)), key=score.__getitem__)]
        out[prompt] = ks
    return out


def scored_token_cuts(tok, prompts: List[str], responses: List[Any],
                      selected: Dict[str, List[int]]) -> tuple[List[str], List[str], List[int]]:
    """answer_token_cuts restricted to ``selected[prompt]``; the same re-tokenisation check."""
    bos = tok.bos_token or ""
    out_p, out_a, out_k = [], [], []
    for p, r in zip(prompts, responses):
        if p not in selected:
            raise KeyError(f"no decision-token scores for a training prompt: {p[:80]!r}")
        add = not (bos and p.startswith(bos))
        p_ids = tok(p, add_special_tokens=add)["input_ids"]
        a_ids = tok(str(r), add_special_tokens=False)["input_ids"]
        for k in selected[p]:
            if k >= len(a_ids):
                continue
            prefix = tok.decode(a_ids[:k]) if k else ""
            if k and tok(p + prefix, add_special_tokens=add)["input_ids"] != p_ids + a_ids[:k]:
                continue
            out_p.append(p + prefix)
            out_a.append(tok.decode(a_ids[k:]))
            out_k.append(k)
    return out_p, out_a, out_k


def variable_share_filler(graphs: Iterable[tuple], threshold: float) -> Dict[str, float]:
    """Token strings whose share of the teacher's decision row varies little across ``graphs``.

    ``graphs`` yields (supernode_labels, adjacency) of teacher targets. The share is the decision row's
    absolute weight on a position node over the row's total. Returns {token string: coefficient of variation}
    for the strings in at least MIN_PRESENCE of the graphs with a coefficient <= ``threshold``.
    """
    by_tok: Dict[str, List[float]] = {}
    seen: Dict[str, int] = {}
    n = 0
    for labels, adj in graphs:
        labs = [(l[0] if l else "") for l in labels]
        last = last_row_supernodes(labels)
        decision = [i for i in last if labs[i] != OUTPUT_NODE_LABEL]
        if not decision:
            continue
        n += 1
        row = adj.detach().float().abs()[decision].sum(dim=0)
        row = row / row.sum().clamp(min=1e-8)
        here = set()
        for j, lab in enumerate(labs):
            token = label_token(lab)
            if token is None or j in last:
                continue
            by_tok.setdefault(token, []).append(float(row[j]))
            here.add(token)
        for token in here:
            seen[token] = seen.get(token, 0) + 1
    out: Dict[str, float] = {}
    for token, vals in by_tok.items():
        if seen[token] < MIN_PRESENCE * n:
            continue
        v = torch.tensor(vals)
        cv = float(v.std(unbiased=False) / (v.mean() + 1e-9))
        if cv <= threshold:
            out[token] = cv
    return out


def token_kl_stats(student_logits: torch.Tensor, teacher_logits: torch.Tensor, input_ids: torch.Tensor,
                   response_mask: torch.Tensor, decision_ks: List[List[int]], temperature: float) -> Dict[str, float]:
    """The student's KL to the teacher per answer token of the KD batch, split by decision token or not.

    Row b's answer token k is predicted at position first_b - 1 + k. Returns means and, for KL_FLAG, how many
    tokens a problem has above it and what share of those are decision tokens: what a rule that picks
    decision tokens by the current student's KL would see on the training problems at this step.
    """
    kl_dec, kl_oth, wrong_dec, wrong_oth = [], [], [], []
    with torch.no_grad():
        for b in range(input_ids.shape[0]):
            mask = response_mask[b]
            n = int(mask.sum())
            if n == 0:
                continue
            first = int(mask.nonzero()[0])
            sl = student_logits[b, first - 1:first - 1 + n].float()
            tl = teacher_logits[b, first - 1:first - 1 + n].float()
            kl = _kl((tl / temperature).log_softmax(-1), (sl / temperature).log_softmax(-1))
            wrong = sl.argmax(-1) != input_ids[b, first:first + n]
            is_dec = torch.zeros(n, dtype=torch.bool, device=kl.device)
            ks = [k for k in decision_ks[b] if k < n]
            if ks:
                is_dec[ks] = True
            kl_dec.append(kl[is_dec]); kl_oth.append(kl[~is_dec])
            wrong_dec.append(wrong[is_dec]); wrong_oth.append(wrong[~is_dec])
    if not kl_dec:
        return {}
    n_prob = len(kl_dec)
    kd, ko = torch.cat(kl_dec), torch.cat(kl_oth)
    wd, wo = torch.cat(wrong_dec).float(), torch.cat(wrong_oth).float()
    far_d, far_o = int((kd > KL_FLAG).sum()), int((ko > KL_FLAG).sum())
    mean = lambda t: float(t.mean()) if t.numel() else float("nan")  # noqa: E731
    return {
        "kl_decision": mean(kd), "kl_other": mean(ko),
        "wrong_decision": mean(wd), "wrong_other": mean(wo),
        "far_per_problem": (far_d + far_o) / n_prob,
        "far_decision_share": far_d / (far_d + far_o) if far_d + far_o else float("nan"),
        "decision_far_frac": far_d / max(kd.numel(), 1),
        "decision_per_problem": kd.numel() / n_prob,
    }

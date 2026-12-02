import json
import math
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Read by the CUDA caching allocator when it first initialises, so it has to be
# set before the first allocation; this module is the first project import of
# every trainer. Expandable segments stop long-context batches (a 1.5k-token
# eval prefill next to a 9-token arithmetic one) from fragmenting the pool:
# the HotpotQA baseline eval died with 11 GB reserved-but-unallocated.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import DataLoader, Dataset

HF_READ_TOKEN = os.environ.get("HF_READ_TOKEN", "") or os.environ.get("HF_TOKEN", "")

DIR_ROOT = "/content/drive/My Drive/Math Circuit Distillation (ESE 5460)"

_logged_in = False

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def _normalize_numeric_str(s: str) -> str:
    s = str(s).strip()
    if not s:
        return s
    try:
        x = float(s)
        if math.isfinite(x) and x == int(x):
            return str(int(x))
        return str(x)
    except ValueError:
        return s


def _clean_num(s: str) -> str:
    return _normalize_numeric_str(s.replace(",", ""))


def extract_local_dataset_answer(text: str) -> Optional[int]:
    matches = re.findall(r"=\s*(-?\d+)", text)
    if matches:
        try:
            return int(matches[-1])
        except ValueError:
            return None
    return None


def extract_leading_int(text: str) -> Optional[int]:
    """First integer in a generated continuation, anchored at its start.

    Used to grade the local arithmetic datasets: the prompt ends at ``=`` so the
    answer is the first thing the model emits. Anchoring at the start (after
    optional whitespace) means trailing junk - a stray extra digit chunk after a
    newline, an echoed second equation - cannot change the parsed answer, and
    reading the whole continuation means an answer the model chunks digit by
    digit is still captured in full. Returns None when the continuation does not
    begin with an integer.
    """
    m = re.match(r"\s*(-?\d+)", text or "")
    return int(m.group(1)) if m else None


# CoT datasets (answer_type "cot" in meta.json, e.g. svamp_cot) end every
# response with this sentence; the number in it is the graded answer and the
# token the graph term attributes from (--graph-position final-answer).
FINAL_ANSWER_RE = re.compile(r"The answer is\s*(-?\d+)")


def extract_cot_answer(text: str) -> Optional[int]:
    """The integer in the first "The answer is N" of a continuation, else None."""
    m = FINAL_ANSWER_RE.search(text or "")
    return int(m.group(1)) if m else None


# Equation-only datasets (answer_type "eq", e.g. svamp_eq): the response is
# "<expression> = N" and nothing else. The graded answer is the number after the
# first "=" of the continuation, which is also the token the graph term
# attributes from: there it is the arithmetic, not a copy of an earlier N.
EQ_ANSWER_RE = re.compile(r"=\s*(-?\d+)")


def extract_eq_answer(text: str) -> Optional[int]:
    """The integer after the first "=" of a continuation, else None."""
    m = EQ_ANSWER_RE.search(text or "")
    return int(m.group(1)) if m else None


def split_final_answer(response: str) -> Tuple[str, str]:
    """``(prefix, number)``: the response text before the final answer number, and
    the number. ``prefix`` keeps the space before the number, so in the Llama-3
    tokenisation ``prompt + prefix`` ends exactly where the number's token starts.
    A response without "The answer is N" is cut at its last "= N" (answer_type eq)."""
    matches = list(FINAL_ANSWER_RE.finditer(response or ""))
    if not matches:
        matches = list(EQ_ANSWER_RE.finditer(response or ""))
    if not matches:
        raise ValueError(f"no 'The answer is N' or '= N' in response {response!r:.120}")
    m = matches[-1]
    return response[: m.start(1)], m.group(1)


def extract_gsm8k_answer(text: str) -> Optional[str]:
    text = (text or "").strip()
    m = re.search(r"####\s*(" + _NUM + r")", text)
    if m:
        return _clean_num(m.group(1))
    return None


def extract_svamp_answer(text: str) -> Optional[str]:
    text = (text or "").strip()
    matches = re.findall(r"=\s*(" + _NUM + r")", text)
    if matches:
        return _clean_num(matches[-1])
    return None


_ANSWER_TYPE_CACHE: Dict[str, str] = {}


def dataset_answer_type(dataset: str) -> str:
    """``"int"``, ``"text"``, ``"cot"``, ``"eq"`` or ``"call"`` for a local dataset, from ``datasets/<name>/meta.json``.

    Explicit rather than inferred from the gold's Python type: load_split already
    coerces an all-digit answer to int, so a context-grounded dataset whose answer
    happens to be "1990" would silently take the arithmetic path. Datasets without
    a meta.json are arithmetic, which is every dataset that predates this.
    """
    if dataset in _ANSWER_TYPE_CACHE:
        return _ANSWER_TYPE_CACHE[dataset]
    path = os.path.join(DIR_ROOT, "datasets", dataset, "meta.json")
    kind = "int"
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                kind = str(json.load(f).get("answer_type", "int")).lower()
        except Exception:
            kind = "int"
    _ANSWER_TYPE_CACHE[dataset] = kind
    return kind


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_answer_text(s: str) -> str:
    """SQuAD-style normalisation: lowercase, drop articles and punctuation, squash space."""
    s = s.lower()
    s = _PUNCT.sub(" ", s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def extract_text_answer(text: str) -> Optional[str]:
    """The model's answer from a continuation: the first non-empty line, normalised.

    Generation is greedy and the prompt ends at "A:", so the answer is the first
    thing emitted; cutting at the newline stops a rambling continuation or a
    follow-up question from being scored.
    """
    for line in text.splitlines():
        norm = normalize_answer_text(line)
        if norm:
            return norm
    return None


def parse_response(text: str, dataset: str) -> Optional:
    if dataset == "gsm8k":
        return extract_gsm8k_answer(text)
    if dataset == "svamp":
        return extract_svamp_answer(text)
    return extract_local_dataset_answer(text)


def patch_tokenizer_no_special_tokens(tokenizer):
    if getattr(tokenizer, "_math_circuit_no_special_tokens_patched", False):
        return tokenizer
    orig_call = tokenizer.__call__
    orig_encode = tokenizer.encode

    def _call(*args, **kwargs):
        kwargs.setdefault("add_special_tokens", False)
        return orig_call(*args, **kwargs)

    def _encode(*args, **kwargs):
        kwargs.setdefault("add_special_tokens", False)
        return orig_encode(*args, **kwargs)

    tokenizer.__call__ = _call
    tokenizer.encode = _encode
    tokenizer._math_circuit_no_special_tokens_patched = True
    return tokenizer


def load_model(model_name, *, dtype: torch.dtype = torch.bfloat16):
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    try:
        from huggingface_hub.utils import disable_progress_bars as _hfhub_disable
        _hfhub_disable()
    except Exception:
        pass

    from huggingface_hub import login
    from transformers import AutoModelForCausalLM, AutoTokenizer

    global _logged_in
    if not _logged_in and HF_READ_TOKEN:
        login(HF_READ_TOKEN)
        _logged_in = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve model path: explicit local path → HF hub → DIR_ROOT/<model_name>
    _explicit_local = model_name.startswith("/") or model_name.startswith(".") or os.path.isdir(model_name)
    if _explicit_local:
        load_path = model_name
        local_kwargs = {"local_files_only": True}
    else:
        dir_root_path = os.path.join(DIR_ROOT, model_name)
        if os.path.isdir(dir_root_path):
            load_path = dir_root_path
            local_kwargs = {"local_files_only": True}
        else:
            load_path = model_name
            local_kwargs = {}

    _prev_tqdm = os.environ.get("TQDM_DISABLE")
    os.environ["TQDM_DISABLE"] = "1"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            load_path,
            torch_dtype=dtype,
            **local_kwargs,
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(load_path, **local_kwargs)
    finally:
        if _prev_tqdm is None:
            os.environ.pop("TQDM_DISABLE", None)
        else:
            os.environ["TQDM_DISABLE"] = _prev_tqdm
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    # A tokenizer that declares a BOS token but never inserts it itself (SmolLM2: bos "<|im_start|>", which
    # add_special_tokens does not add) is treated like Qwen's, which has none. Every path keys on bos_token_id -
    # training sequences (tokenize_prompt_answer), eval, the graph adapter's prepend and position-0 masking - and
    # with the declaration left in, eval ran without BOS while the adapter prepended one and the training check
    # demanded one. Llama / Gemma insert their BOS and are unchanged; Qwen declares none.
    if tokenizer.bos_token_id is not None:
        probe = tokenizer("a", add_special_tokens=True)["input_ids"]
        if not probe or probe[0] != tokenizer.bos_token_id:
            tokenizer.bos_token = None
    return model, patch_tokenizer_no_special_tokens(tokenizer)


# Local arithmetic answers are at most 4 digits. Llama 3 tokenises digits in
# chunks of 1-3, so the worst case is one digit per token plus a leading-space
# token; 8 leaves headroom. gsm8k / svamp generate a rationale and need far more.
LOCAL_EVAL_TOKENS = 8
HF_EVAL_TOKENS = 256


# A CoT response on svamp_cot is the equation plus "The answer is N." (~15-30
# tokens); 64 leaves room for a longer derivation from a fine-tuned model.
COT_EVAL_TOKENS = 64
# "<expression> = N": SVAMP equations are 3-9 tokens before the result.
EQ_EVAL_TOKENS = 24
# Tool calls (answer_type "call", generate_tool_dataset.py): the longest gold call,
# three arguments, is ~20 Qwen tokens.
CALL_EVAL_TOKENS = 40


def default_eval_tokens(dataset_name: str) -> int:
    if dataset_name in _HF_DATASETS:
        return HF_EVAL_TOKENS
    if dataset_answer_type(dataset_name) == "cot":
        return COT_EVAL_TOKENS
    if dataset_answer_type(dataset_name) == "eq":
        return EQ_EVAL_TOKENS
    if dataset_answer_type(dataset_name) == "call":
        return CALL_EVAL_TOKENS
    return LOCAL_EVAL_TOKENS


@torch.no_grad()
def eval_model(model, tokenizer, test_dataset, dataset_name: str, batch_size: int,
               max_eval_tokens: Optional[int] = None) -> float:
    """Greedy-decode every test prompt and score the parsed answer against gold.

    ``max_eval_tokens=None`` resolves to :func:`default_eval_tokens`. For the local
    arithmetic datasets the continuation alone is decoded and graded by
    :func:`extract_leading_int`; the prompt echo is never parsed, so a truncated
    digit-by-digit answer or a second echoed equation cannot flip the score.

    Memory: prompts are batched longest first, so the padded length of each
    batch is as small as it can be and the first batch is the worst case; a
    batch that runs out of GPU memory is retried at half the size for the rest
    of the eval. ``batch_size`` is therefore an upper bound. Every prompt is
    still decoded greedily on its own row, so the score does not depend on
    the batching; on the fixed-length arithmetic sets nothing changes at all.
    """
    if max_eval_tokens is None:
        max_eval_tokens = default_eval_tokens(dataset_name)
    is_hf = dataset_name in _HF_DATASETS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    answer_type = dataset_answer_type(dataset_name)
    correct = total = 0
    samples = sorted(test_dataset.samples, key=lambda s: len(s["formatted_prompt"]), reverse=True)
    bos = tokenizer.bos_token or ""
    try:
        i = 0
        while i < len(samples):
            batch = samples[i : i + batch_size]
            prompts = [s["formatted_prompt"] for s in batch]
            golds = [s["answer"] for s in batch]
            # Same rule as tokenize_prompt_answer: BOS leads the prompt unless the
            # text (a chat template) already carries it.
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True,
                add_special_tokens=bos_in_eval() and not (bos and prompts[0].startswith(bos)),
            ).to(device)
            try:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_eval_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            except torch.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                del inputs
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [eval] OOM on a batch of {batch_size} x {len(prompts[0])} chars; "
                      f"continuing at batch {batch_size // 2}")
                batch_size //= 2
                continue
            i += len(batch)
            prompt_len = inputs["input_ids"].shape[1]
            if is_hf:
                # gsm8k / svamp extraction keys on markers ("####", the last "=")
                # that may sit in the prompt echo, so decode the full text.
                texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            else:
                texts = tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
            for text, gold in zip(texts, golds):
                if is_hf:
                    pred = parse_response(text, dataset_name)
                    gold_parsed = gold if isinstance(gold, int) else parse_response(str(gold), dataset_name)
                elif answer_type == "cot":
                    pred = extract_cot_answer(text)
                    gold_parsed = gold if isinstance(gold, int) else extract_cot_answer(str(gold))
                elif answer_type == "eq":
                    pred = extract_eq_answer(text)
                    gold_parsed = gold if isinstance(gold, int) else extract_eq_answer(str(gold))
                elif answer_type in ("text", "call"):
                    pred = extract_text_answer(text)
                    gold_parsed = normalize_answer_text(str(gold)) or None
                else:
                    pred = extract_leading_int(text)
                    gold_parsed = gold if isinstance(gold, int) else extract_leading_int(str(gold))
                if pred is not None and gold_parsed is not None and pred == gold_parsed:
                    correct += 1
                total += 1
    finally:
        tokenizer.padding_side = original_side
    model.train()
    return correct / max(total, 1)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_HF_DATASETS = ("gsm8k", "svamp")


BOS_MODES = ("on", "off", "legacy")
_BOS_MODE = "on"


def set_bos_mode(mode: str) -> None:
    """Where the leading BOS appears. Process-wide, applied before anything is built.

    ``on`` (the default) puts BOS in the training sequence, at eval and in the
    attribution adapter. Every result after 2026-09-17 used this.

    ``legacy`` reproduces the convention every result *before* 2026-09-17 was
    recorded under: the training sequence carries no BOS while eval_model
    (``add_special_tokens=True`` since 2026-04-20) and the adapter both do. It is
    a mismatch, deliberately, because that is what those runs trained under -- the
    KD term optimised a distribution the student was never scored on and the graph
    term was the only part of the objective that saw the evaluated format.

    ``off`` removes BOS everywhere. Self-consistent, but no recorded result used
    it, and it is not a sensible training setting: Llama-3 is pretrained with BOS,
    its first token is an attention sink, and removing it at eval costs the
    untrained student most of its accuracy (0.653 to 0.015 on 22_add).
    """
    global _BOS_MODE
    if mode not in BOS_MODES:
        raise ValueError(f"bos mode must be one of {BOS_MODES}, got {mode!r}")
    _BOS_MODE = mode


def bos_mode() -> str:
    """The active mode; see :func:`set_bos_mode`."""
    return _BOS_MODE


def bos_in_training() -> bool:
    """Whether the training sequence built by tokenize_prompt_answer leads with BOS."""
    return _BOS_MODE == "on"


def bos_in_eval() -> bool:
    """Whether eval_model and the attribution adapter lead the prompt with BOS."""
    return _BOS_MODE != "off"


def tokenize_prompt_answer(tokenizer, formatted_prompt: str, answer_text: str):
    """The one tokenisation of a training sequence: ``(prompt_ids, answer_ids)``.

    ``prompt_ids`` is what :func:`eval_model` feeds the model at test time
    (``add_special_tokens=True``, so Llama's ``<|begin_of_text|>`` leads it) and
    what the attribution adapter builds graphs on (it prepends BOS when missing);
    ``answer_ids`` is the answer text followed by EOS, no specials. Every place
    that builds a training sequence -- :class:`PromptAnswerDataset` for the KD,
    SFT and representation terms, and ``graph_loss.training`` for the graph term
    -- goes through here, so the three cannot drift apart again. A chat template
    already carries the BOS string in its text and must not get a second one.

    Until 2026-09-17 the dataset passed ``add_special_tokens=False``, so the KD
    and SFT terms trained a no-BOS distribution the student was never evaluated
    on while the graph term alone saw the evaluated format.
    """
    bos = tokenizer.bos_token or ""
    # A chat template already carries the BOS string in its text; it keeps its own
    # either way, so --no-bos cannot strip one the template put there.
    text_has_bos = bool(bos and formatted_prompt.startswith(bos))
    add_bos = bos_in_training() and not text_has_bos
    prompt_ids = tokenizer(
        formatted_prompt, return_tensors="pt", padding=False, add_special_tokens=add_bos,
    )["input_ids"].squeeze(0)
    answer_ids = tokenizer(
        answer_text + tokenizer.eos_token, return_tensors="pt", padding=False, add_special_tokens=False,
    )["input_ids"].squeeze(0)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    expect_bos = bos_in_training() or text_has_bos
    if bos_id is not None and prompt_ids.numel():
        leads = int(prompt_ids[0]) == int(bos_id)
        if expect_bos and not leads:
            raise RuntimeError(
                f"training sequence for {formatted_prompt!r:.60} does not start with BOS (id {bos_id}); "
                "eval_model and the attribution adapter both prepend it, so training must too"
            )
        if not expect_bos and leads:
            raise RuntimeError(
                f"training sequence for {formatted_prompt!r:.60} starts with BOS (id {bos_id}) under "
                f"under --bos-mode {bos_mode()}, which builds the training sequence without one"
            )
    if bos_id is not None and prompt_ids.numel() > 1 and int(prompt_ids[1]) == int(bos_id):
        raise RuntimeError(f"training sequence for {formatted_prompt!r:.60} has two BOS tokens")
    return prompt_ids, answer_ids


class PromptAnswerDataset(Dataset):
    """Tokenized prompt-answer dataset for SFT."""

    def __init__(self, dataset: str, data: Dict[str, Union[int, str]], tokenizer) -> None:
        use_chat = dataset in _HF_DATASETS
        self.samples: List[Dict[str, Any]] = []
        for prompt, answer in data.items():
            answer_text = str(answer) if isinstance(answer, int) else answer
            if use_chat and getattr(tokenizer, "chat_template", None):
                try:
                    formatted_prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    formatted_prompt = prompt + "\n\nA:"
            else:
                formatted_prompt = prompt
            prompt_ids, answer_ids = tokenize_prompt_answer(tokenizer, formatted_prompt, answer_text)
            self.samples.append({
                "input_ids": torch.cat([prompt_ids, answer_ids]),
                "prompt_len": int(prompt_ids.size(0)),
                "prompt": prompt,
                "formatted_prompt": formatted_prompt,
                "answer": answer,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def collate_fn(examples: List[Dict[str, Any]], pad_id: int) -> Dict[str, Any]:
    max_len = max(ex["input_ids"].size(0) for ex in examples)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(len(examples), max_len, dtype=torch.long)
    response_mask = torch.zeros(len(examples), max_len, dtype=torch.long)
    for row, ex in enumerate(examples):
        ids = ex["input_ids"]
        prompt_len = ex["prompt_len"]
        input_ids[row, : ids.size(0)] = ids
        attention_mask[row, : ids.size(0)] = 1
        response_mask[row, prompt_len : ids.size(0)] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "prompts": [str(ex["prompt"]) for ex in examples],
        "answers": [ex["answer"] for ex in examples],
    }


_TRAIN_SPLIT_SIZE = 7000


def load_split(dataset: str, split: str) -> Dict:
    """Return a single split (e.g. 'all', 'train', 'test') from DIR_ROOT/datasets/{dataset}/{split}.json."""
    path = os.path.join(DIR_ROOT, "datasets", dataset, f"{split}.json")
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out: Dict[str, Union[int, str]] = {}
    for row in rows:
        v = row["a_str"]
        out[str(row["q_str"])] = int(v) if isinstance(v, (int, bool)) or (isinstance(v, str) and v.lstrip("-").isdigit()) else str(v)
    return out


def load_data(dataset: str, test_limit: Optional[int] = None) -> Tuple[Dict, Dict]:
    """Return (train_data, test_data) dicts for a local dataset under DIR_ROOT/datasets/."""
    datasets_base = os.path.join(DIR_ROOT, "datasets")
    train_path = os.path.join(datasets_base, dataset, "train.json")
    test_path = os.path.join(datasets_base, dataset, "test.json")

    def _load(path: str) -> Dict:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        out: Dict[str, Union[int, str]] = {}
        for row in rows:
            v = row["a_str"]
            out[str(row["q_str"])] = int(v) if isinstance(v, (int, bool)) or (isinstance(v, str) and v.lstrip("-").isdigit()) else str(v)
        return out

    train_data = _load(train_path)
    test_data = _load(test_path)
    if dataset == "gsm8k":
        train_data = dict(list(train_data.items())[:_TRAIN_SPLIT_SIZE])
    if test_limit is not None:
        test_data = dict(list(test_data.items())[:test_limit])
    return train_data, test_data

"""Generic benchmark loader & task-agnostic verifiers for the V2 multi-night Day/Night scaling loop.

Supports standard open benchmarks downloaded once and cached as JSONL in `runs/.benchmarks/`,
synthetic families from `parasite_world.tasks`, and arbitrary custom `jsonl:<path>` datasets:
  - `gsm8k`         : OpenAI GSM8K math word problems (official train/test split; verifier='number')
  - `svamp`         : ChilleD/SVAMP math word problems (official train/test split; verifier='number')
  - `arc_easy`      : AI2 ARC-Easy science MCQ (official train/validation/test; verifier='mcq')
  - `arc_challenge` : AI2 ARC-Challenge science MCQ (official train/validation/test; verifier='mcq')
  - `openbookqa`    : AI2 OpenBookQA science MCQ (official train/validation/test; verifier='mcq')
  - `commonsense_qa`: CommonsenseQA 5-way MCQ (train->life/holdout, validation->reserved; verifier='mcq')
  - `linear_cot`    : Multi-step linear evaluation with concise reasoning (verifier='number')
  - `C`             : 5-family direct-answer general safeguard (verifier='exact')
  - `jsonl:<path>`  : User-supplied JSONL with {prompt, answer, verifier?, max_new_tokens?}
"""
import json
import os
import re
import time
from pathlib import Path

import requests

from parasite_world.tasks import stream

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "runs" / ".benchmarks"
LIFE_START = 2000

CONCISE_NUM_SUFFIX = "Be concise (2-4 short lines, no LaTeX). End with 'Answer: <number>'."
CONCISE_MCQ_SUFFIX = "Think briefly (1-2 short lines), then end with 'Answer: <letter>'."
# Qwen2.5's own math prompt: the protocol the host's published gsm8k numbers use (tools/gsm8k_standard_eval.py)
STANDARD_MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
STANDARD_MATH_MAX_NEW = 768
DEFAULT_C_FAMS = ["table1", "add2", "compare2", "update2last", "update2first"]


def _normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return f"{v:.6g}"
    except ValueError:
        return s


def boxed(text: str):
    """The content of the last \\boxed{...}, braces balanced (None if there is none or it is unclosed)."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


def extract_answer(text: str, verifier: str = "number") -> str:
    """Task-agnostic answer extractor supporting 'exact', 'number', 'boxed' and 'mcq'.

    'boxed' (standard math protocol): the last number inside the last \\boxed{...}; without a \\boxed{}, the
    'number' rule.
    """
    s = text.strip()
    if verifier == "exact":
        return s
    if verifier == "boxed":
        b = boxed(s)
        if b is None:
            return extract_answer(s, "number")
        b = b.replace("\\$", "").replace("\\%", "").replace("\\!", "").replace("dfrac", "frac")
        b = re.sub(r"\\text\{[^}]*\}", "", b)
        nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", b)
        return _normalize_number(nums[-1]) if nums else ""
    if verifier == "mcq":
        m = re.findall(r"Answer\s*:\s*\(?([A-Ea-e1-5])\)?", s, flags=re.IGNORECASE)
        if m:
            ch = m[-1].upper()
            return {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}.get(ch, ch)
        # Fallback: standalone A-E near the end
        m2 = re.findall(r"\b([A-E])\b", s)
        return m2[-1].upper() if m2 else ""
    # Default: 'number'
    m = re.findall(r"Answer\s*:\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", s, flags=re.IGNORECASE)
    if m:
        return _normalize_number(m[-1])
    m_hash = re.findall(r"####\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", s)
    if m_hash:
        return _normalize_number(m_hash[-1])
    nums = re.findall(r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)(?![\w.])", s)
    return _normalize_number(nums[-1]) if nums else ""


def verify_answer(text: str, gold: str, verifier: str = "number") -> bool:
    pred = extract_answer(text, verifier=verifier)
    if verifier in ("number", "boxed"):
        return pred != "" and pred == _normalize_number(str(gold))
    if verifier == "mcq":
        g = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}.get(str(gold).strip().upper(), str(gold).strip().upper())
        return pred != "" and pred == g
    return pred == str(gold).strip()


def _fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int) -> list:
    """Fetch `n_rows` from HuggingFace datasets-server JSON API and cache locally under `runs/.benchmarks/`.

    Reuses the longest existing local prefix cache for `(dataset, config, split)` to avoid redundant requests,
    and handles HTTP 429/5xx rate limits with automatic backoff.
    """
    if n_rows <= 0:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset.replace('/', '_')}__{config}__{split}"
    cache_path = CACHE_DIR / f"{prefix}__{n_rows}.jsonl"

    # Reuse the longest existing local cache for this (dataset, config, split)
    rows = []
    if cache_path.exists():
        rows = [json.loads(line) for line in open(cache_path, encoding="utf-8") if line.strip()]
        if len(rows) >= n_rows or len(rows) > 0:
            return rows[:n_rows]
    best_cached = []
    for cand in sorted(CACHE_DIR.glob(f"{prefix}__*.jsonl")):
        try:
            c_rows = [json.loads(line) for line in open(cand, encoding="utf-8") if line.strip()]
            if len(c_rows) > len(best_cached):
                best_cached = c_rows
        except Exception:
            continue
    if len(best_cached) >= n_rows:
        return best_cached[:n_rows]
    rows = list(best_cached)
    offset = len(rows)

    while len(rows) < n_rows:
        length = min(100, n_rows - len(rows))
        resp = None
        for attempt in range(8):
            resp = requests.get(
                "https://datasets-server.huggingface.co/rows",
                params=dict(dataset=dataset, config=config, split=split, offset=offset, length=length),
                timeout=30,
            )
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else min(60.0, 2.0 * (2 ** attempt))
            time.sleep(max(1.0, wait_s))
        resp.raise_for_status()
        batch = resp.json().get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        if len(batch) < length:
            break
        if len(rows) < n_rows:
            time.sleep(0.25)

    with open(cache_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows[:n_rows]


def _format_arc_row(row: dict, idx: int, bench: str) -> dict:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    # Normalize numeric ARC labels ('1','2','3','4') to ('A','B','C','D') consistently
    norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [norm_map.get(str(lb).upper(), str(lb).upper()) for lb in labels]
    choices_str = "\n".join(f"{lb}) {tx}" for lb, tx in zip(norm_labels, texts))
    ans = norm_map.get(str(row["answerKey"]).strip().upper(), str(row["answerKey"]).strip().upper())
    prompt = f"Question: {row['question'].strip()}\n{choices_str}\n{CONCISE_MCQ_SUFFIX}"
    return dict(
        id=f"{bench}/{row.get('id', idx)}",
        benchmark=bench,
        prompt=prompt,
        answer=ans,
        verifier="mcq",
        max_new_tokens=128,
    )


def _format_gsm8k_row(row: dict, idx: int) -> dict:
    ans_raw = row["answer"]
    m = re.findall(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", ans_raw)
    ans = _normalize_number(m[-1]) if m else extract_answer(ans_raw, "number")
    prompt = f"Problem: {row['question'].strip()}\n{CONCISE_NUM_SUFFIX}"
    return dict(
        id=f"gsm8k/{idx}",
        benchmark="gsm8k",
        prompt=prompt,
        answer=ans,
        verifier="number",
        max_new_tokens=192,
    )


def _format_svamp_row(row: dict, idx: int) -> dict:
    q = (row.get("question_concat") or f"{row.get('Body', '').strip()} {row.get('Question', '').strip()}").strip()
    ans = _normalize_number(str(row["Answer"]))
    prompt = f"Problem: {q}\n{CONCISE_NUM_SUFFIX}"
    return dict(
        id=f"svamp/{row.get('ID', idx)}",
        benchmark="svamp",
        prompt=prompt,
        answer=ans,
        verifier="number",
        max_new_tokens=192,
    )


def _format_openbookqa_row(row: dict, idx: int) -> dict:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [norm_map.get(str(lb).upper(), str(lb).upper()) for lb in labels]
    choices_str = "\n".join(f"{lb}) {tx}" for lb, tx in zip(norm_labels, texts))
    ans = norm_map.get(str(row["answerKey"]).strip().upper(), str(row["answerKey"]).strip().upper())
    prompt = f"Question: {row['question_stem'].strip()}\n{choices_str}\n{CONCISE_MCQ_SUFFIX}"
    return dict(
        id=f"openbookqa/{row.get('id', idx)}",
        benchmark="openbookqa",
        prompt=prompt,
        answer=ans,
        verifier="mcq",
        max_new_tokens=128,
    )


def _format_commonsense_qa_row(row: dict, idx: int) -> dict:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [norm_map.get(str(lb).upper(), str(lb).upper()) for lb in labels]
    choices_str = "\n".join(f"{lb}) {tx}" for lb, tx in zip(norm_labels, texts))
    ans = norm_map.get(str(row["answerKey"]).strip().upper(), str(row["answerKey"]).strip().upper())
    prompt = f"Question: {row['question'].strip()}\n{choices_str}\n{CONCISE_MCQ_SUFFIX}"
    return dict(
        id=f"commonsense_qa/{row.get('id', idx)}",
        benchmark="commonsense_qa",
        prompt=prompt,
        answer=ans,
        verifier="mcq",
        max_new_tokens=128,
    )


def _standard_gsm8k(t: dict, row: dict) -> dict:
    """The same gsm8k item under the standard protocol (question, then STANDARD_MATH_SUFFIX; \\boxed answer)."""
    return dict(t, id=t["id"].replace("gsm8k/", "gsm8k_std/"), benchmark="gsm8k_std",
                prompt=f"{row['question'].strip()}\n{STANDARD_MATH_SUFFIX}", verifier="boxed",
                max_new_tokens=STANDARD_MATH_MAX_NEW)


def load_benchmark(name: str, n_life: int = 200, n_holdout: int = 48, n_reserved: int = 200) -> dict:
    """Return strictly disjoint splits `dict(name, verifier, max_new_tokens, life, holdout, reserved)`."""
    if name == "gsm8k_std":  # same rows and splits as 'gsm8k', standard protocol
        g = load_benchmark("gsm8k", n_life=n_life, n_holdout=n_holdout, n_reserved=n_reserved)
        train_rows = _fetch_hf_rows("openai/gsm8k", "main", "train", n_life + n_holdout)
        test_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", n_reserved)
        return dict(name=name, verifier="boxed", max_new_tokens=STANDARD_MATH_MAX_NEW,
                    life=[_standard_gsm8k(t, r) for t, r in zip(g["life"], train_rows[:n_life])],
                    holdout=[_standard_gsm8k(t, r) for t, r in zip(g["holdout"], train_rows[n_life:n_life + n_holdout])],
                    reserved=[_standard_gsm8k(t, r) for t, r in zip(g["reserved"], test_rows[:n_reserved])])
    if name == "gsm8k":
        train_rows = _fetch_hf_rows("openai/gsm8k", "main", "train", n_life + n_holdout)
        test_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", n_reserved)
        life = [_format_gsm8k_row(r, i) for i, r in enumerate(train_rows[:n_life])]
        holdout = [_format_gsm8k_row(r, n_life + i) for i, r in enumerate(train_rows[n_life:n_life + n_holdout])]
        reserved = [_format_gsm8k_row(r, i) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="number", max_new_tokens=192, life=life, holdout=holdout, reserved=reserved)

    if name == "svamp":
        train_rows = _fetch_hf_rows("ChilleD/SVAMP", "default", "train", n_life + n_holdout)
        test_rows = _fetch_hf_rows("ChilleD/SVAMP", "default", "test", n_reserved)
        life = [_format_svamp_row(r, i) for i, r in enumerate(train_rows[:n_life])]
        holdout = [_format_svamp_row(r, n_life + i) for i, r in enumerate(train_rows[n_life:n_life + n_holdout])]
        reserved = [_format_svamp_row(r, i) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="number", max_new_tokens=192, life=life, holdout=holdout, reserved=reserved)

    if name in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if name == "arc_easy" else "ARC-Challenge"
        train_rows = _fetch_hf_rows("allenai/ai2_arc", cfg, "train", n_life)
        val_rows = _fetch_hf_rows("allenai/ai2_arc", cfg, "validation", n_holdout)
        test_rows = _fetch_hf_rows("allenai/ai2_arc", cfg, "test", n_reserved)
        life = [_format_arc_row(r, i, name) for i, r in enumerate(train_rows[:n_life])]
        holdout = [_format_arc_row(r, i, name) for i, r in enumerate(val_rows[:n_holdout])]
        reserved = [_format_arc_row(r, i, name) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="mcq", max_new_tokens=128, life=life, holdout=holdout, reserved=reserved)

    if name == "openbookqa":
        train_rows = _fetch_hf_rows("allenai/openbookqa", "main", "train", n_life)
        val_rows = _fetch_hf_rows("allenai/openbookqa", "main", "validation", n_holdout)
        test_rows = _fetch_hf_rows("allenai/openbookqa", "main", "test", n_reserved)
        life = [_format_openbookqa_row(r, i) for i, r in enumerate(train_rows[:n_life])]
        holdout = [_format_openbookqa_row(r, i) for i, r in enumerate(val_rows[:n_holdout])]
        reserved = [_format_openbookqa_row(r, i) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="mcq", max_new_tokens=128, life=life, holdout=holdout, reserved=reserved)

    if name == "commonsense_qa":
        # Official test split is unlabeled; train (9741) supplies disjoint life + holdout, validation (1221) supplies reserved.
        train_rows = _fetch_hf_rows("tau/commonsense_qa", "default", "train", n_life + n_holdout)
        val_rows = _fetch_hf_rows("tau/commonsense_qa", "default", "validation", n_reserved)
        life = [_format_commonsense_qa_row(r, i) for i, r in enumerate(train_rows[:n_life])]
        holdout = [_format_commonsense_qa_row(r, n_life + i) for i, r in enumerate(train_rows[n_life:n_life + n_holdout])]
        reserved = [_format_commonsense_qa_row(r, i) for i, r in enumerate(val_rows[:n_reserved])]
        return dict(name=name, verifier="mcq", max_new_tokens=128, life=life, holdout=holdout, reserved=reserved)

    if name == "linear_cot":
        def wrap(ts):
            out = []
            for t in ts:
                p = t["prompt"].replace(
                    "Answer with the number only.",
                    "Be concise (2-3 short lines, no LaTeX). End with 'Answer: <number>'.",
                )
                out.append(dict(id=t["id"], benchmark=name, prompt=p, answer=t["answer"],
                                verifier="number", max_new_tokens=128))
            return out
        return dict(
            name=name, verifier="number", max_new_tokens=128,
            life=wrap(stream("life", ["linear"], n_life, start=LIFE_START)),
            holdout=wrap(stream("life", ["linear"], n_holdout, start=LIFE_START + max(1000, n_life))),
            reserved=wrap(stream("confirmation", ["linear"], n_reserved, start=3000)),
        )

    if name == "C":
        def wrap_c(ts):
            return [dict(id=t["id"], benchmark="C", prompt=t["prompt"], answer=t["answer"],
                         verifier="exact", max_new_tokens=8) for t in ts]
        return dict(
            name="C", verifier="exact", max_new_tokens=8,
            life=wrap_c(stream("life", DEFAULT_C_FAMS, n_life, start=LIFE_START)),
            holdout=wrap_c(stream("life", DEFAULT_C_FAMS, n_holdout, start=LIFE_START + max(1000, n_life))),
            reserved=wrap_c(stream("confirmation", DEFAULT_C_FAMS, n_reserved, start=3000)),
        )

    if name.startswith("jsonl:"):
        path = Path(name[len("jsonl:"):])
        raw = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        items = [
            dict(id=r.get("id", f"custom/{i}"), benchmark=path.stem, prompt=r["prompt"], answer=str(r["answer"]),
                 verifier=r.get("verifier", "number"), max_new_tokens=int(r.get("max_new_tokens", 128)))
            for i, r in enumerate(raw)
        ]
        life = items[:n_life]
        holdout = items[n_life:n_life + n_holdout]
        reserved = items[n_life + n_holdout:n_life + n_holdout + n_reserved]
        v = items[0]["verifier"] if items else "number"
        mnt = items[0]["max_new_tokens"] if items else 128
        return dict(name=path.stem, verifier=v, max_new_tokens=mnt, life=life, holdout=holdout, reserved=reserved)

    raise ValueError(f"Unknown benchmark: {name}")

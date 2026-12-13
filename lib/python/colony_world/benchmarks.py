"""Generic benchmark loader & task-agnostic verifiers for the V2 multi-night Day/Night scaling loop.

Supports standard open benchmarks downloaded once and cached as JSONL in `runs/.benchmarks/`,
synthetic families from `parasite_world.tasks`, and arbitrary custom `jsonl:<path>` datasets:
  - `gsm8k`         : OpenAI GSM8K math word problems (official train/test split; verifier='number')
  - `gsm8k_calc`    : GSM8K with "Show your calculations." + concise suffix (max_new_tokens=384; verifier='number')
  - `gsm8k_std`     : GSM8K under Qwen standard math protocol (\\boxed{}, max_new_tokens=768; verifier='boxed')
  - `svamp` / `svamp_calc` : ChilleD/SVAMP math word problems (official train/test split; verifier='number')
  - `asdiv` / `asdiv_calc` : EleutherAI/ASDiv independent math word problems (single-number rows; verifier='number')
  - `gsm_symbolic` / `gsm_symbolic_calc` : apple/GSM-Symbolic symbolic math perturbations (verifier='number')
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
CALC_NUM_SUFFIX = f"Show your calculations. {CONCISE_NUM_SUFFIX}"
CALC_MATH_MAX_NEW = 384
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


_NUM_PAT = r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)(?!\w|\.\d)"
_LATEX_FRAC_RE = re.compile(
    r"^\s*([+-]?)\s*\\frac\s*\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}\s*$"
)
_SLASH_FRAC_RE = re.compile(
    r"^\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*/\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$"
)


def _eval_fraction_str(expr: str):
    """Evaluate a clean LaTeX `\\frac{a}{b}` or bare `a/b` rational into a normalized number string, or None."""
    cleaned = expr.strip().replace("\\$", "").replace("\\%", "").replace("\\!", "")
    cleaned = cleaned.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    m = _LATEX_FRAC_RE.match(cleaned)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        num = float(m.group(2).replace(",", ""))
        den = float(m.group(3).replace(",", ""))
        if den != 0.0:
            return _normalize_number(str(sign * num / den))
    m2 = _SLASH_FRAC_RE.match(cleaned)
    if m2:
        num = float(m2.group(1).replace(",", ""))
        den = float(m2.group(2).replace(",", ""))
        if den != 0.0:
            return _normalize_number(str(num / den))
    return None


def _extract_number_from_tail(tail: str) -> str:
    """Extract the final number from an `Answer: <tail>` line cleanly.

    Handles trailing periods (`42.`), inline equations (`2+3=5`), LaTeX/slash fractions (`\\frac{6}{3}`, `1200/2`),
    units (`42 hours.`), and parenthetical notes (`10 (since 2+3=5)`).
    """
    t = tail.strip()
    if not t:
        return ""
    if "\\boxed{" in t:
        bv = extract_answer(t, "boxed")
        if bv:
            return bv
    # 1. Clean standalone leading number not immediately followed by an arithmetic operator (+, *, /, =, - num, x num)
    m_lead = re.match(
        r"^\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)(?!\w|\.\d|\s*[+*/×÷=]|\s*-\s*\$?\d|\s+x\s*\$?\d)",
        t,
    )
    if m_lead:
        return _normalize_number(m_lead.group(1).rstrip(","))
    # 2. Inline equation (`Answer: 2 + 3 = 5`, `Answer: x = \frac{6}{3}`): read the RHS after the last `=`
    if "=" in t:
        rhs = t.rsplit("=", 1)[1].strip()
        fv = _eval_fraction_str(rhs)
        if fv is not None:
            return fv
        rhs_nums = re.findall(_NUM_PAT, rhs)
        if rhs_nums:
            return _normalize_number(rhs_nums[-1].rstrip(","))
    # 3. Clean fraction (`Answer: \frac{6}{3}` or `Answer: 1200/2`)
    fv = _eval_fraction_str(t)
    if fv is not None:
        return fv
    m_lfrac = re.search(
        r"([+-]?)\s*\\(?:d|t)?frac\s*\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}",
        t,
    )
    if m_lfrac:
        sign = -1.0 if m_lfrac.group(1) == "-" else 1.0
        num = float(m_lfrac.group(2).replace(",", ""))
        den = float(m_lfrac.group(3).replace(",", ""))
        if den != 0.0:
            return _normalize_number(str(sign * num / den))
    # 4. Fallback: last number on the `Answer:` line (e.g. `Answer: The total is 42.`)
    nums = re.findall(_NUM_PAT, t)
    return _normalize_number(nums[-1].rstrip(",")) if nums else ""


def extract_answer(text: str, verifier: str = "number") -> str:
    """Task-agnostic answer extractor supporting 'exact', 'number', 'boxed' and 'mcq'.

    'boxed' (standard math protocol): the evaluated fraction or last number inside the last \\boxed{...};
    without a \\boxed{}, falls back to the 'number' rule.
    """
    s = text.strip()
    if verifier == "exact":
        return s
    if verifier == "boxed":
        b = boxed(s)
        if b is None:
            return extract_answer(s, "number")
        b = b.replace("\\$", "").replace("\\%", "").replace("\\!", "")
        b = b.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        b = b.replace("\\left", "").replace("\\right", "")
        b = re.sub(r"\\(?:text|mathrm)\{[^}]*\}", "", b)
        if "=" in b:
            b = b.rsplit("=", 1)[1].strip()
        fv = _eval_fraction_str(b)
        if fv is not None:
            return fv
        nums = re.findall(_NUM_PAT, b)
        return _normalize_number(nums[-1].rstrip(",")) if nums else ""
    if verifier == "mcq":
        # Check `Answer: ...` lines first, requiring a non-word boundary after the choice letter/digit
        # so `Answer: Because A` never grabs `B` from `Because`!
        m_lines = re.findall(r"Answer\s*:\s*([^\n]+)", s, flags=re.IGNORECASE)
        if m_lines:
            tail = m_lines[-1].strip()
            m_lead = re.match(r"^\(?([A-Ea-e1-5])\)?(?=\s|$|[.,:;!?)\]])", tail)
            if m_lead:
                ch = m_lead.group(1).upper()
                return {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}.get(ch, ch)
            m_paren = re.findall(r"(?<![A-Za-z0-9])\(([A-Ea-e])\)(?![A-Za-z0-9])", tail)
            if m_paren:
                return m_paren[-1].upper()
            m_line_uc = re.findall(r"\b([A-E])\b", tail)
            if m_line_uc:
                return m_line_uc[-1].upper()
        # Fallback: standalone A-E near the end
        m2 = re.findall(r"\b([A-E])\b", s)
        return m2[-1].upper() if m2 else ""
    # Default: 'number'
    m_lines = re.findall(r"Answer\s*:\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m_lines:
        val = _extract_number_from_tail(m_lines[-1])
        if val != "":
            return val
    m_hash = re.findall(r"####\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", s)
    if m_hash:
        return _normalize_number(m_hash[-1])
    nums = re.findall(_NUM_PAT, s)
    return _normalize_number(nums[-1].rstrip(",")) if nums else ""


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


def _calc_math_item(t: dict, bench_name: str) -> dict:
    """Convert a concise numeric math item to the `Show your calculations.` prompt with 384-token budget."""
    old_bench = t["benchmark"]
    p = t["prompt"]
    if p.endswith(CONCISE_NUM_SUFFIX):
        p = p[:-len(CONCISE_NUM_SUFFIX)] + CALC_NUM_SUFFIX
    return dict(
        t,
        id=t["id"].replace(f"{old_bench}/", f"{bench_name}/", 1),
        benchmark=bench_name,
        prompt=p,
        max_new_tokens=CALC_MATH_MAX_NEW,
    )


_ASDIV_NUM_RE = re.compile(r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:\([^)]*\))?\s*$")


def _format_asdiv_row(row: dict, idx: int, bench: str = "asdiv", suffix: str = CONCISE_NUM_SUFFIX,
                      max_new_tokens: int = 192):
    m = _ASDIV_NUM_RE.match(str(row.get("answer", "")))
    if not m:
        return None
    ans = _normalize_number(m.group(1))
    q = f"{row.get('body', '').strip()} {row.get('question', '').strip()}".strip()
    prompt = f"Problem: {q}\n{suffix}"
    return dict(
        id=f"{bench}/{idx}",
        benchmark=bench,
        prompt=prompt,
        answer=ans,
        verifier="number",
        max_new_tokens=max_new_tokens,
    )


def _format_gsm_symbolic_row(row: dict, idx: int, bench: str = "gsm_symbolic", suffix: str = CONCISE_NUM_SUFFIX,
                             max_new_tokens: int = 192) -> dict:
    ans_raw = row["answer"]
    m = re.findall(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", ans_raw)
    ans = _normalize_number(m[-1]) if m else extract_answer(ans_raw, "number")
    prompt = f"Problem: {row['question'].strip()}\n{suffix}"
    rid = f"{row.get('id', idx)}_{row.get('instance', 0)}"
    return dict(
        id=f"{bench}/{rid}",
        benchmark=bench,
        prompt=prompt,
        answer=ans,
        verifier="number",
        max_new_tokens=max_new_tokens,
    )


def _split_train_holdout(rows: list, n_life: int, n_holdout: int, holdout_offset: int = -1):
    """Split a single train pool into strictly disjoint `(life_rows, holdout_rows, h_start)`."""
    if holdout_offset >= 0:
        assert holdout_offset >= n_life, (
            f"holdout_offset ({holdout_offset}) overlaps life slice [0..{n_life}); "
            "set holdout_offset >= n_life to keep life and holdout strictly disjoint."
        )
        h0 = holdout_offset
    else:
        h0 = n_life
    return rows[:n_life], rows[h0:h0 + n_holdout], h0


def load_benchmark(name: str, n_life: int = 200, n_holdout: int = 48, n_reserved: int = 200,
                   holdout_offset: int = -1) -> dict:
    """Return strictly disjoint splits `dict(name, verifier, max_new_tokens, life, holdout, reserved)`.

    When `holdout_offset >= 0` on train-split benchmarks (gsm8k*, svamp*, commonsense_qa, asdiv*), places
    `holdout` at `train[holdout_offset : holdout_offset + n_holdout]` (asserting `holdout_offset >= n_life`)
    so resumed runs with growing `--resume-life-offset` can never recycle prior holdout rows into `life`.
    """
    if name == "gsm8k_std":  # same rows and splits as 'gsm8k', standard protocol
        g = load_benchmark("gsm8k", n_life=n_life, n_holdout=n_holdout, n_reserved=n_reserved,
                           holdout_offset=holdout_offset)
        need_train = max(n_life, (holdout_offset if holdout_offset >= 0 else n_life) + n_holdout)
        train_rows = _fetch_hf_rows("openai/gsm8k", "main", "train", need_train)
        life_rows, hold_rows, _ = _split_train_holdout(train_rows, n_life, n_holdout, holdout_offset)
        test_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", n_reserved)
        return dict(name=name, verifier="boxed", max_new_tokens=STANDARD_MATH_MAX_NEW,
                    life=[_standard_gsm8k(t, r) for t, r in zip(g["life"], life_rows)],
                    holdout=[_standard_gsm8k(t, r) for t, r in zip(g["holdout"], hold_rows)],
                    reserved=[_standard_gsm8k(t, r) for t, r in zip(g["reserved"], test_rows[:n_reserved])])
    if name == "gsm8k_calc":
        g = load_benchmark("gsm8k", n_life=n_life, n_holdout=n_holdout, n_reserved=n_reserved,
                           holdout_offset=holdout_offset)
        return dict(
            name=name, verifier="number", max_new_tokens=CALC_MATH_MAX_NEW,
            life=[_calc_math_item(t, name) for t in g["life"]],
            holdout=[_calc_math_item(t, name) for t in g["holdout"]],
            reserved=[_calc_math_item(t, name) for t in g["reserved"]],
        )
    if name == "gsm8k":
        need_train = max(n_life, (holdout_offset if holdout_offset >= 0 else n_life) + n_holdout)
        train_rows = _fetch_hf_rows("openai/gsm8k", "main", "train", need_train)
        test_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", n_reserved)
        life_rows, hold_rows, h0 = _split_train_holdout(train_rows, n_life, n_holdout, holdout_offset)
        life = [_format_gsm8k_row(r, i) for i, r in enumerate(life_rows)]
        holdout = [_format_gsm8k_row(r, h0 + i) for i, r in enumerate(hold_rows)]
        reserved = [_format_gsm8k_row(r, i) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="number", max_new_tokens=192, life=life, holdout=holdout, reserved=reserved)

    if name == "svamp_calc":
        g = load_benchmark("svamp", n_life=n_life, n_holdout=n_holdout, n_reserved=n_reserved,
                           holdout_offset=holdout_offset)
        return dict(
            name=name, verifier="number", max_new_tokens=CALC_MATH_MAX_NEW,
            life=[_calc_math_item(t, name) for t in g["life"]],
            holdout=[_calc_math_item(t, name) for t in g["holdout"]],
            reserved=[_calc_math_item(t, name) for t in g["reserved"]],
        )
    if name == "svamp":
        need_train = max(n_life, (holdout_offset if holdout_offset >= 0 else n_life) + n_holdout)
        train_rows = _fetch_hf_rows("ChilleD/SVAMP", "default", "train", need_train)
        test_rows = _fetch_hf_rows("ChilleD/SVAMP", "default", "test", n_reserved)
        life_rows, hold_rows, h0 = _split_train_holdout(train_rows, n_life, n_holdout, holdout_offset)
        life = [_format_svamp_row(r, i) for i, r in enumerate(life_rows)]
        holdout = [_format_svamp_row(r, h0 + i) for i, r in enumerate(hold_rows)]
        reserved = [_format_svamp_row(r, i) for i, r in enumerate(test_rows[:n_reserved])]
        return dict(name=name, verifier="number", max_new_tokens=192, life=life, holdout=holdout, reserved=reserved)

    if name in ("asdiv", "asdiv_calc"):
        is_calc = (name == "asdiv_calc")
        suffix = CALC_NUM_SUFFIX if is_calc else CONCISE_NUM_SUFFIX
        mnt = CALC_MATH_MAX_NEW if is_calc else 192
        all_rows = _fetch_hf_rows("EleutherAI/asdiv", "asdiv", "validation", 2305)
        clean = []
        for idx, r in enumerate(all_rows):
            item = _format_asdiv_row(r, idx, bench=name, suffix=suffix, max_new_tokens=mnt)
            if item is not None:
                clean.append(item)
        # Fixed reserved prefix (first 500 clean items, or n_reserved if larger) stays invariant & disjoint from life/holdout
        res_block = max(500, n_reserved)
        reserved = clean[:n_reserved]
        train_pool = clean[res_block:]
        life, holdout, _ = _split_train_holdout(train_pool, n_life, n_holdout, holdout_offset)
        return dict(name=name, verifier="number", max_new_tokens=mnt, life=life, holdout=holdout, reserved=reserved)

    if name in ("gsm_symbolic", "gsm_symbolic_calc"):
        is_calc = (name == "gsm_symbolic_calc")
        suffix = CALC_NUM_SUFFIX if is_calc else CONCISE_NUM_SUFFIX
        mnt = CALC_MATH_MAX_NEW if is_calc else 192
        all_rows = _fetch_hf_rows("apple/GSM-Symbolic", "main", "test", 5000)
        # Interleave by (instance, id) so every 100 consecutive items cover all 100 distinct templates
        ordered = sorted(all_rows, key=lambda r: (int(r.get("instance", 0)), int(r.get("id", 0))))
        items = [_format_gsm_symbolic_row(r, i, bench=name, suffix=suffix, max_new_tokens=mnt)
                 for i, r in enumerate(ordered)]
        res_block = max(500, n_reserved)
        reserved = items[:n_reserved]
        train_pool = items[res_block:]
        life, holdout, _ = _split_train_holdout(train_pool, n_life, n_holdout, holdout_offset)
        return dict(name=name, verifier="number", max_new_tokens=mnt, life=life, holdout=holdout, reserved=reserved)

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
        need_train = max(n_life, (holdout_offset if holdout_offset >= 0 else n_life) + n_holdout)
        train_rows = _fetch_hf_rows("tau/commonsense_qa", "default", "train", need_train)
        val_rows = _fetch_hf_rows("tau/commonsense_qa", "default", "validation", n_reserved)
        life_rows, hold_rows, h0 = _split_train_holdout(train_rows, n_life, n_holdout, holdout_offset)
        life = [_format_commonsense_qa_row(r, i) for i, r in enumerate(life_rows)]
        holdout = [_format_commonsense_qa_row(r, h0 + i) for i, r in enumerate(hold_rows)]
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

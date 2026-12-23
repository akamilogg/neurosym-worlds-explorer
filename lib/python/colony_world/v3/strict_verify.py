"""Strict verification and chance-adjusted Pass@K for generative dreams.

See SPEC-SUENO-GENERATIVO-CONCEPTOS.md, section 3.4. Unlike `benchmarks.verify_answer`, nothing here falls back to
"the last number in the text": an answer only counts when it is stated in the requested format and the text ended.
"""
from __future__ import annotations

import ast
import operator
import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from colony_world.benchmarks import _normalize_latex_expr, extract_answer, verify_answer

MATH_VERIFIERS = ("boxed", "math_boxed")
_BOX = "\\boxed"


def closed_boxes(text: str) -> Tuple[List[str], bool]:
    """Contents of every `\\boxed{...}` in order, and whether the last `\\boxed` is properly closed."""
    out: List[str] = []
    last_closed = False
    pos = text.find(_BOX)
    while pos >= 0:
        i = pos + len(_BOX)
        while i < len(text) and text[i] == " ":
            i += 1
        last_closed = False
        nxt = i
        if i < len(text) and text[i] == "{":
            depth = 0
            for j in range(i, len(text)):
                depth += (text[j] == "{") - (text[j] == "}")
                if depth == 0:
                    out.append(text[i + 1:j].strip())
                    last_closed = True
                    nxt = j
                    break
        pos = text.find(_BOX, nxt)
    return out, last_closed


_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_FRAC = r"\\[dt]?frac\s*\{\s*-?\d+(?:\.\d+)?\s*\}\s*\{\s*\d+(?:\.\d+)?\s*\}"
_VALUE = re.compile(r"\s*[-+]?\s*\$?\s*[-+]?\s*(?:(?:\d+\s*)?" + _FRAC + r"|\d+\s*/\s*\d+|" + _NUM + r")\s*(?:[a-zA-Z][a-zA-Z .]*)?[%$.]?\s*")


def _assignment(content: str) -> Optional[str]:
    """Right side of `name = value`; the content itself without `=`; None for anything else that has an `=`.

    The left side must be a name such as x, x_1, f(x) or a label. `65 = 9`, `2 + 7 = 9` and `x = 5 = 9` do not state one value.
    """
    if "=" not in content:
        return content
    left, _, right = content.partition("=")
    name = re.sub(r"_\s*(?:\d|\{[^{}]*\})", "", left)
    if "=" in right or not name.strip() or re.search(r"[\d+*/<>\\-]", re.sub(r"\\[a-zA-Z]+", "", name)):
        return None
    return right


def _single_number(content: str) -> bool:
    """True when a `boxed` numeric answer is exactly one value: sign, currency, number or fraction, and unit words."""
    c = content.replace("\\$", "$").replace("\\%", "%").replace("\\!", "").replace("\\,", "")
    c = _assignment(re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{[^{}]*\}", " ", c))
    return c is not None and bool(_VALUE.fullmatch(c))


def math_prediction(text: str, verifier: str, *, ended: bool) -> Optional[str]:
    """The stated answer (raw box content), or None when the text does not state one validly."""
    if not ended:
        return None
    boxes, last_closed = closed_boxes(text)
    if not boxes or not last_closed or not boxes[-1]:
        return None
    if not all(_single_number(b) if verifier == "boxed" else _assignment(b) is not None for b in boxes if b):
        return None
    vals = {extract_answer("\\boxed{" + b + "}", verifier) for b in boxes if b}
    if len(vals) != 1:
        return None  # several boxes that contradict each other
    return boxes[-1]


@lru_cache(maxsize=1_000_000)
def _match(pred: str, gold: str, verifier: str) -> bool:
    if verifier == "math_boxed" and _normalize_latex_expr(pred) == "":
        return False
    return bool(verify_answer("\\boxed{" + pred + "}", gold, verifier))


def accept(text: str, gold: str, verifier: str, *, ended: bool) -> bool:
    """Level 1, accepted answer. Multiple choice never counts in a dream."""
    if verifier in MATH_VERIFIERS:
        pred = math_prediction(text, verifier, ended=ended)
        return pred is not None and _match(pred, str(gold), verifier)
    if verifier == "python_exec":
        return bool(ended) and verify_answer(text, gold, verifier)
    return False


# ---------------------------------------------------------------- level 2: written equalities
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _safe_eval(expr: str) -> Optional[float]:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        raise ValueError
    try:
        return ev(ast.parse(expr.strip(), mode="eval"))
    except Exception:
        return None


_EXPR = r"[-+(]*\d[\d.+\-*/() ]*"
_LHS = re.compile(r"(?:^|[A-Za-z]{2,}[,:]?\s+|[:;]\s*)(" + _EXPR + r")\s*$")
_RHS = re.compile(r"^\s*(" + _EXPR + r"?)\s*(?:$|[,;:]|\.(?:\s|$)|(?<=[\d) ])[A-Za-z]{2,})")


def written_equalities(text: str) -> Tuple[int, int]:
    """(false, total) over equalities whose two sides are complete numeric expressions. Anything else is skipped."""
    s = text.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/").replace("×", "*").replace("÷", "/")
    s = re.sub(r"\\[dt]?frac\s*\{\s*([\d.,]+)\s*\}\s*\{\s*([\d.,]+)\s*\}", r"(\1/\2)", s)
    s = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right)", "", s)
    s = re.sub(r"\\text\s*\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\[,;! ]", " ", s)
    s = re.sub(r"\\?\$(?=\d)", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    bad = tot = 0
    for seg in re.split(r"\n|\$|\\\[|\\\]|\\\(|\\\)|\\\\", s):
        parts = seg.split("=")
        for a, b in zip(parts, parts[1:]):
            ma, mb = _LHS.search(a), _RHS.search(b)
            if not ma or not mb:
                continue
            lhs, rhs = _safe_eval(ma.group(1)), _safe_eval(mb.group(1))
            if lhs is None or rhs is None or not re.search(r"\d\s*\)*\s*[-+*/]", ma.group(1)):
                continue
            tot += 1
            m = re.fullmatch(r"\s*-?\d+\.(\d+)\s*", mb.group(1))
            tol = 0.51 * 10 ** -len(m.group(1)) if m else 1e-6 * max(1.0, abs(rhs))
            bad += abs(lhs - rhs) > tol
    return int(bad), tot


# ---------------------------------------------------------------- chance-adjusted Pass@K
def pass_at_k(preds: Sequence[Optional[str]], gold: str, verifier: str, ks: Sequence[int]) -> Dict[int, float]:
    first = next((i for i, p in enumerate(preds) if p is not None and _match(p, str(gold), verifier)), None)
    return {k: float(first is not None and first < k) for k in ks}


def adjusted_pass_at_k(
    preds: Sequence[Optional[str]], gold: str, other_golds: Sequence[str], verifier: str, ks: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    """Raw Pass@K, the same K attempts scored together against every other question's answer, and the difference.

    `other_golds`: answers of all other questions of the same domain and split, repeats kept, own question left out.
    """
    if not other_golds:
        raise ValueError("the chance control needs at least one other question of the domain")
    raw = pass_at_k(preds, gold, verifier, ks)
    acc = {k: 0.0 for k in ks}
    seen: Dict[str, Dict[int, float]] = {}
    for g in other_golds:
        r = seen.setdefault(str(g), {}) or pass_at_k(preds, g, verifier, ks)
        seen[str(g)] = r
        for k in ks:
            acc[k] += r[k]
    n = float(len(other_golds))
    return {k: dict(raw=raw[k], chance=acc[k] / n, adj=raw[k] - acc[k] / n) for k in ks}

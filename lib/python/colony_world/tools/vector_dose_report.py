"""Summarise vector_dose trials and export compact paired data without source texts."""
import argparse
import ast
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colony_world.tools.prompt_dose_report import read_answer

# Complementary endpoint: require a complete, explicitly marked numeric answer.
FINAL = re.compile(r"\bAnswer\s*:\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\.?\s*$", re.I)
UNITS = re.compile(FINAL.pattern.removesuffix(r"\s*\.?\s*$") +
                   r"(?:\s*%|\s+[A-Za-z]+(?:[ /'-][A-Za-z]+)*)?\s*\.?\s*$", re.I)
ARITH = re.compile(r"\d\s*(?:[+*/×÷=−-]|x)\s*[\$(-]?\d")
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
EQUATION = re.compile(rf"(?<![\w.])({NUM}(?:\s*[-+*/]\s*{NUM})+)\s*=\s*(-?{NUM})(?!\w|\.\d|,\d)")
OPS = {ast.Add: Fraction.__add__, ast.Sub: Fraction.__sub__,
       ast.Mult: Fraction.__mul__, ast.Div: Fraction.__truediv__}


def equations(text):
    """Audit explicit, unparenthesized arithmetic only. A mismatch may be rounding."""
    s = text.replace("$", "").replace("×", "*").replace("−", "-").replace("÷", "/")

    def value(node):
        if isinstance(node, ast.Constant):
            return Fraction(ast.get_source_segment(expr, node))
        return OPS[type(node.op)](value(node.left), value(node.right))

    for match in EQUATION.finditer(s):
        left, right = s[:match.start()].rstrip(), s[match.end():].lstrip()
        if (left.endswith(tuple("+-*/=^%(×÷x")) or right.startswith(tuple("+-*/=^%)×÷"))
                or re.match(r",\s*\d", right) or re.search(r"\d,\s*$", left)):
            continue
        expr, rhs = (v.replace(",", "") for v in match.groups())
        try:
            actual = value(ast.parse(expr, mode="eval").body)
        except (SyntaxError, ZeroDivisionError):
            continue
        yield match[0], abs(actual - Fraction(rhs)) > Fraction(1, 100)


def compact(data):
    m = data["meta"]
    rows = data["rows"]
    assert len(rows) == m["n"]
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    record = dict(seconds=data["seconds"], meta=m, ids=ids, tokens=[r["tokens"] for r in rows])
    for key in ("right", "eos"):
        record[key] = "".join(str(int(r[key])) for r in rows)
    if m["task"] in ("gsm8k", "linear_cot", "steps", "equations", "calc"):
        strict, units, arithmetic = [], [], []
        for r in rows:
            match = FINAL.search(r["text"])
            ok = r["eos"] and match and Decimal(match[1].replace(",", "")) == Decimal(r["gold"])
            strict.append("1" if ok else "0")
            unit = UNITS.search(r["text"])
            units.append("1" if r["eos"] and unit and Decimal(unit[1].replace(",", "")) == Decimal(r["gold"]) else "0")
            arithmetic.append("1" if ARITH.search(r["text"]) else "0")
        record.update(strict="".join(strict), units="".join(units), arithmetic="".join(arithmetic),
                      fixed="".join("1" if read_answer(r["text"], "number") == str(r["gold"]) else "0" for r in rows))
        eqs = [list(equations(r["text"])) for r in rows]
        record.update(eq=[len(e) for e in eqs], mismatch=[sum(b for _, b in e) for e in eqs],
                      bare="".join("1" if re.match(r"\s*Answer\s*:", r["text"], re.I) else "0" for r in rows))
    record["digest"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return record


def paired(a, b, field="right"):
    assert a["ids"] == b["ids"]
    d = [int(x)-int(y) for x, y in zip(a[field], b[field], strict=True)]
    up, dn = d.count(1), d.count(-1)
    n = up + dn
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(up, dn)+1)) / 2**n)
    delta = st.mean(d)*100
    half = 196 * st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0
    ci = f"[{delta-half:.2f},{delta+half:.2f}]" if half else "NA"
    return f"{delta:+.2f} {ci} +{up}/-{dn} p={p:.4g}"


def merge(a, b):
    fields = ("ids", "right", "tokens", "eos", "strict", "fixed", "units", "arithmetic", "eq", "mismatch", "bare")
    assert set(a["ids"]).isdisjoint(b["ids"])
    return {f: a[f] + b[f] for f in fields}


def deadlines(data, prefix):
    """Count complete answers by each deadline, without scoring truncated prefixes."""
    for scale in (0, 1, 2):
        trial = data.get(f"{prefix}_ev_{scale}")
        if trial is None:
            continue
        ok = [k for k, y, e in zip(trial["tokens"], trial["right"], trial["eos"], strict=True) if y == e == "1"]
        counts = {n: sum(k <= n for k in ok) for n in (48, 64, 80, 96, 112, 128, 160, 192)}
        print(prefix, scale, "completed correct by token", counts)


def retry(data, prefix):
    """Exploratory offline replay. Pay for both answers on every retry."""
    x, y = [data.get(f"{prefix}_ev_{k}") for k in (1, 2)]
    if not x or not y:
        return
    assert x["ids"] == y["ids"]
    for label, flags in [("bare", [b == "1" for b in x["bare"]]),
                         ("short", [n < 50 for n in x["tokens"]]),
                         ("under75", [n < 75 for n in x["tokens"]])]:
        r = dict(ids=x["ids"])
        for field in ("right", "strict"):
            r[field] = "".join(b if f else a for f, a, b in zip(flags, x[field], y[field], strict=True))
        cost = sum(x["tokens"]) + sum(n for n, f in zip(y["tokens"], flags) if f)
        print(prefix, label, sum(flags), "retries", r["right"].count("1"), "right",
              round(cost / len(flags), 2), "tokens", paired(r, x), "vs x1", paired(r, y), "vs x2")


def show(data):
    print("trial n right pct mean_tokens trunc strict fixed arith bare mismatches/equations | compared to ev x1")
    for key, v in sorted(data.items()):
        n = len(v["right"])
        k = v["right"].count("1")
        ref = key.rsplit("_", 2)[0] + "_ev_1"
        # Use the plan key, not the vector name (which can contain underscores).
        if "meta" in v:
            ref = key.removesuffix(f'{v["meta"]["kind"]}_{v["meta"]["scale"]:g}') + "ev_1"
        stats = ""
        if ref in data and key != ref:
            if "meta" in v:
                assert v["meta"]["questions"] == data[ref]["meta"]["questions"]
            stats = paired(v, data[ref])
        print(key, n, k, f"{100*k/n:.2f}", round(st.mean(v["tokens"]), 1), v["eos"].count("0"),
              *[v[f].count("1") if f in v else "-" for f in ("strict", "fixed", "arithmetic", "bare")],
              f'{sum(v["mismatch"])}/{sum(v["eq"])}' if "eq" in v else "-", stats)
    for prefix in ("gsm8k_0_192_192", "gsm8k_192_1127_192", "full"):
        deadlines(data, prefix)
        retry(data, prefix)
        for i, j in ((2, 1), (2, 0), (1, 0)):
            x, y = [data.get(f"{prefix}_ev_{s}") for s in (i, j)]
            if x and y:
                print(prefix, i, "-", j, "strict", paired(x, y, "strict"))
                print(prefix, i, "-", j, "fixed", paired(x, y, "fixed"))


def published():
    base = Path(__file__).resolve().parents[4] / "resultados/rescates-vs-maestro"
    hf = json.loads((base / "dosis_per_question.json").read_text())["cells"]["test_gsm8k"]
    live = json.loads((base / "dosis_vllm_per_question.json").read_text())
    for engine, part in (("fixed", hf), ("live", live)):
        for label, item in part.items():
            if engine == "fixed":
                y, lengths, stopped = item["right"], item["lens"], item["stopped"]
            else:
                y, lengths = item["right"][0], item["lens"][0]
                # All outputs shorter than 512 stopped before the limit.
                stopped = "".join(str(int(t < 512)) for t in lengths)
            assert len(y) == len(lengths) == len(stopped) == 1319
            ok = [t for r, t, s in zip(y, lengths, stopped) if r == s == "1"]
            print(engine, label, {n: sum(t <= n for t in ok) for n in (64, 96, 128, 160, 192)},
                  "original", y.count("1"))


def contrasts(data):
    """Keep the original pilot separate from subsequent paired comparisons."""
    for start, n in [(0, 192), (192, 1127)]:
        rows = {k.removeprefix(f"gsm8k_{start}_{n}_192_"): v for k, v in data.items()
                if k.startswith(f"gsm8k_{start}_{n}_192_")}
        calc = data.get(f"calc_{start}_{n}_192_ev_0")
        if calc:
            rows["calc"] = calc
        for a, b in [("fit_match_mix_1", "fit_match_A100d_1"),
                     ("calc", "ev_2"), ("calc", "fit_match_mix_1"), ("calc", "fit_match_A100d_1"),
                     ("fit_match_A100d_1", "fit_match_B100d_1"),
                     ("fit_match_A101d_1", "fit_match_B101d_1"),
                     ("fit_match_R8_1", "fit_match_A100d_1"),
                     ("fit_colony_rescue_1", "fit_colony_all_1"),
                     ("fit_own_paired_1", "fit_teacher_paired_1"),
                     ("fit_own_matched_1", "fit_teacher_matched_1")]:
            if a in rows and b in rows:
                print(n, a, "vs", b, paired(rows[a], rows[b]), "strict", paired(rows[a], rows[b], "strict"))
    full = {}
    for label, pattern in [("R8x2", "gsm8k_{}_192_ev_2"), ("A100dx3", "gsm8k_{}_192_fit_match_A100d_1"),
                           ("mix", "gsm8k_{}_192_fit_match_mix_1"), ("calc", "calc_{}_192_ev_0")]:
        a, b = [data.get(pattern.format(block)) for block in ("0_192", "192_1127")]
        if not (a and b):
            continue
        v = merge(a, b)
        finished = [t for r, s, t in zip(v["right"], v["eos"], v["tokens"], strict=True) if r == s == "1"]
        print("combined", label, v["right"].count("1"), "strict", v["strict"].count("1"), "units", v["units"].count("1"),
              "truncated", v["eos"].count("0"), "tokens", round(st.mean(v["tokens"]), 2),
              {n: sum(t <= n for t in finished) for n in (64, 96, 128, 160, 192)})
        for name, other in full.items():
            print("combined", label, "vs", name, paired(v, other))
        full[label] = v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("runs/dose-dec12"))
    parser.add_argument("--load", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.load:
        data = json.loads(args.load.read_text(encoding="utf-8"))
    else:
        data = {p.stem: compact(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(args.raw.glob("*.json"))}
    assert data, "No dose files"
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    for scale in (0, 1, 2):
        a, b = [data.get(f"gsm8k_{s}_{n}_192_ev_{scale}") for s, n in [(0, 192), (192, 1127)]]
        if a and b:
            data[f"full_ev_{scale}"] = merge(a, b)
    show(data)
    contrasts(data)
    published()


if __name__ == "__main__":
    main()

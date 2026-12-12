"""Tables of the prompt test (gsm8k_prefix_eval PROTOCOL=...) and of the dose sweep (vector_dose): how much does the
learned vector add under each prompt, and how do the answers change with its strength?

  --collect   runs/ -> DATA/prompts_per_question.json + DATA/dosis_per_question.json (project venv; no GPU)
  (default)   prints the tables from those two files (no GPU, no dependencies)

Run from the repo root: python -m colony_world.tools.prompt_dose_report [--collect] [--data DATA]
Numeric answers are read twice: "right" with the loop's verifier and "fixed" with read_answer(), because the loop's last-number
fallback misses a number that ends a sentence ("is $694."). Multiple choice has no "fixed".
"""
import argparse
import json
import re
from pathlib import Path

from colony_world.tools.gsm8k_ab_report import mcnemar

DATA = "resultados/rescates-vs-maestro"
EVAL, PROMPTS, DOSE = "runs/gsm8k_full_prefix_eval", "runs/gsm8k_prompts", "runs/vector_dose"
PASSES = ("on1", "off1")
BETA = 0.04
HOST = "runs/.models/qwen15"


def read_answer(t, ver):
    """extract_answer whose last-number fallback accepts a sentence-final period."""
    from colony_world.benchmarks import _normalize_number, boxed, extract_answer
    s = t.strip()
    if ver == "boxed" and boxed(s) is not None:
        return extract_answer(s, "boxed")
    if re.search(r"Answer\s*:\s*\$?\s*[+-]?\d", s, flags=re.I):
        return extract_answer(s, "number")
    n = re.findall(r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)(?!\w|\.\d)", s)
    return _normalize_number(n[-1].rstrip(",")) if n else ""


def bits(xs):
    return "".join("01"[bool(x)] for x in xs)


def residual_cosines(vecs):
    """Cosine between what each pair of vectors writes to the residual stream (W_down @ v): mean over layers, and of the sum."""
    import torch
    from safetensors import safe_open
    W = {}
    for f in Path(HOST).glob("*.safetensors"):
        with safe_open(f, "pt") as s:
            W.update({int(k.split(".")[2]): s.get_tensor(k).float() for k in s.keys() if k.endswith("mlp.down_proj.weight")})
    R = {k: {li: W[li][:, u.long()] @ v.float() for li, u, v in zip(c["layers"], c["union"], c["constant"]) if u is not None}
         for k, c in vecs.items()}
    cos = torch.nn.functional.cosine_similarity
    out = {}
    for a in R:
        for b in R:
            if a < b:
                cs = [float(cos(R[a][li], R[b][li], dim=0)) for li in R[a] if li in R[b]]
                out[f"{a}|{b}"] = [round(sum(cs) / len(cs), 3), round(float(cos(sum(R[a].values()), sum(R[b].values()), dim=0)), 3)]
    return out


def collect(data):
    from colony_world.benchmarks import _normalize_number
    from colony_world.tools.vector_dose import get_tasks

    def js(f):
        return json.loads(Path(f).read_text(encoding="utf-8"))
    gold = [_normalize_number(str(g)) for g in js(f"{EVAL}/prompts.json")["answers"]]
    src = {"concise": ("number", {"host": (f"{EVAL}/host.json", "R0"), "A100d": (f"{EVAL}_ab-disc-A-s100/host.json", "R1"),
                                  "A101d": (f"{EVAL}_ab-disc-A-s101/host.json", "R1")})}
    for p, ver in (("free", "number"), ("bare", "boxed"), ("std", "boxed")):
        src[p] = (ver, {"host": (f"{PROMPTS}/{p}-A100d/host.json", "R0"), "A100d": (f"{PROMPTS}/{p}-A100d/host.json", "R1")})
    src["std"][1]["A101d"] = (f"{PROMPTS}/std-A101d/host.json", "R1")
    out = {}
    for p, (ver, cfgs) in src.items():
        out[p] = {}
        for k, (f, c) in cfgs.items():
            h = js(f)
            out[p][k] = {q: dict(right=bits(h[f"{c}|{q}"]["right"]), lens=h[f"{c}|{q}"]["lens"],
                                 fixed=bits(read_answer(t, ver) == g for t, g in zip(h[f"{c}|{q}"]["texts"], gold)))
                         for q in PASSES}
    (data / "prompts_per_question.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    import torch
    vecs = {f.stem[len("vector_"):]: torch.load(f, weights_only=False) for f in sorted(Path(DOSE).glob("vector_*.pt"))}
    size = {}
    for k, v in vecs.items():
        norms = [0.0 if c is None else float(c.float().norm()) for c in v["constant"]]
        size[k] = round(100 * BETA * sum(norms) / len(norms), 3)
    dose = dict(write_pct=dict(size, random=size["A100d"]), residual_cosine=residual_cosines(vecs), cells={})  # random: A100d's norms
    for f in sorted(Path(DOSE).glob("t*_*.json")):
        split, task = f.stem.split("_", 1)
        res = js(f)
        tasks = get_tasks(task, split, 7040, res["_questions"][-1], 512)
        assert [t["prompt"][:60] for t in tasks[:3]] == res["_questions"][:3], f
        cells = dose["cells"][f.stem] = {}
        for k, c in res.items():
            if k.startswith("_"):
                continue
            cells[k] = dict(right=bits(c["right"]), right192=bits(c["right192"]), lens=c["lens"], stopped=bits(c["stopped"]),
                            loop=bits(c["loop"]), calcs=sum(c["calcs"]), calcs_ok=sum(c["calcs_ok"]))
            if tasks[0]["verifier"] in ("number", "boxed"):
                cells[k]["fixed"] = bits(read_answer(x, t["verifier"]) == _normalize_number(str(t["answer"]))
                                         for x, t in zip(c["texts"], tasks))
    (data / "dosis_per_question.json").write_text(json.dumps(dose, separators=(",", ":")), encoding="utf-8")


def flips(x, y):
    u, d = sum(a < b for a, b in zip(x, y)), sum(a > b for a, b in zip(x, y))
    return f"+{u}/-{d}, p = {mcnemar(u, d):.2g}"


def pct(b):
    return 100 * b.count("1") / len(b)


PAIRS = {"test_gsm8k": "host@0:A100d@1 host@0:A100d@3 A100d@1:A100d@3 host@0:A101d@1 host@0:A101d@3 A101d@1:A101d@3 "
                       "A101d@3:A100d@3 host@0:random@3 host@0:B101d@12 B101d@12:A101d@3 B101d@12:A100d@3",
         "train_gsm8k": "A100d@1:A100d@live A101d@1:A101d@live B101d@1:B101d@live A100d@1:A100d@3 A100d@2:A100d@3 A100d@3:A100d@4 "
                        "A100d@3:A100d@6 host@0:random@3 random@6:A100d@1 B100d@12:A100d@3 B101d@8:A101d@3 host@0:B100d@12 "
                        "host@0:B101d@12"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args()
    data = Path(a.data)
    if a.collect:
        return collect(data)
    pr = json.loads((data / "prompts_per_question.json").read_text(encoding="utf-8"))
    print("# Prompts (gsm8k test, 1319, vLLM, live colony, 2 passes; p per pass)\n\n"
          "| prompt | config | % | % loop verifier | tokens | vs host, pass 1 | pass 2 |\n|---|---|---|---|---|---|---|")
    for p, cfgs in pr.items():
        for k, c in cfgs.items():
            m = [sum(pct(c[q][x]) for q in PASSES) / 2 for x in ("fixed", "right")]
            tok = sum(sum(c[q]["lens"]) for q in PASSES) / sum(len(c[q]["lens"]) for q in PASSES)
            vs = ["" if k == "host" else flips(cfgs["host"][q]["fixed"], c[q]["fixed"]) for q in PASSES]
            print(f"| {p} | {k} | {m[0]:.2f} | {m[1]:.2f} | {tok:.0f} | {vs[0]} | {vs[1]} |")
    ds = json.loads((data / "dosis_per_question.json").read_text(encoding="utf-8"))
    print("\n# Dose (fixed vector, HF; write = dose x mean |write| in % of |h|)\n\nwrite at dose 1:", ds["write_pct"],
          "\n\nresidual-stream cosine [mean over layers, sum over layers]:", ds["residual_cosine"])
    for t, cells in ds["cells"].items():
        print(f"\n## {t} ({len(next(iter(cells.values()))['right'])} questions)\n\n| config | write % | accuracy | fixed reader | "
              "at 192 tokens | tokens | unfinished | loops | calcs/answer | % calcs right | vs host |\n" + "|---" * 11 + "|")
        for k in sorted(cells, key=lambda k: (k.split("@")[0] != "host", k.split("@")[0], float(k.split("@")[1].replace("live", "99")))):
            c, (lab, d) = cells[k], k.split("@")
            n = len(c["right"])
            w = "live" if d == "live" else "0" if lab == "host" else f"{float(d) * ds['write_pct'][lab]:.1f}"
            ok = f"{100 * c['calcs_ok'] / c['calcs']:.1f}" if c["calcs"] >= 50 else "-"
            print(f"| {k} | {w} | {pct(c['right']):.1f} | {pct(c['fixed']) if 'fixed' in c else float('nan'):.1f} | "
                  f"{pct(c['right192']):.1f} | {sum(c['lens']) / n:.0f} | {c['stopped'].count('0')} | {c['loop'].count('1')} | "
                  f"{c['calcs'] / n:.2f} | {ok} | {'' if lab == 'host' else flips(cells['host@0']['right'], c['right'])} |".replace("nan", "-"))
        for pair in PAIRS.get(t, "").split():
            x, y = pair.split(":")
            print(f"{'' if pair != PAIRS[t].split()[0] else chr(10)}- {x} -> {y}: {flips(cells[x]['right'], cells[y]['right'])}; "
                  f"fixed reader {flips(cells[x]['fixed'], cells[y]['fixed'])}")


if __name__ == "__main__":
    main()

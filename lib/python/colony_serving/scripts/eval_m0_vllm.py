"""Hito M0 on real vLLM: paired HF reference vs `vllm serve` + colony_serving plugin (SPEC-SERVING §6, Fase 2).

Three phases, run one at a time (each needs the GPU on its own):

  hf      Load the frozen host with HuggingFace, register the M0 `.colony` bundles, fit Router A/B exactly as
          `eval_m0.py`, and run 5 configurations over the reserved sets (base, shared stack, oracle, router A,
          router B). Saves per question: prompt token ids, start position, chosen route, text and verdict.
  vllm    Replay the SAME token ids and the SAME routes against a running `vllm serve` through the
          `X-Request-Id` colony protocol, all requests of a configuration in flight together (heterogeneous
          continuous batches). Named stacks are sent as inline stacks (`a+b+c`) the worker builds itself.
  report  Paired comparison: accuracy HF vs vLLM per configuration (exact McNemar), text agreement, each
          configuration vs base inside vLLM, and vanilla vLLM vs plugin-without-colony (must be identical).

Example (WSL):
  python eval_m0_vllm.py --phase hf --out RUN --host-model /mnt/e/neurosym-models/qwen15 \\
      --bundles /mnt/e/neurosym-runs/v2-m0-qwen15-eval/bundles
  # start vllm serve with VLLM_COLONY_DIR=<bundles>, --enforce-eager --generation-config vllm
  python eval_m0_vllm.py --phase vllm --out RUN --vllm-url http://127.0.0.1:8001 --tag plugin
  # optional: second server with VLLM_COLONY_ENABLED=0
  python eval_m0_vllm.py --phase vllm --out RUN --vllm-url http://127.0.0.1:8001 --tag vanilla --configs base
  python eval_m0_vllm.py --phase report --out RUN
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

BENCHES = ("linear_cot", "arc_challenge", "gsm8k", "C")
CONFIGS = ("base", "shared_stack", "oracle", "router_a", "router_b")
EXPECTED_ROUTE = {"linear_cot": "linear_cot_q15", "arc_challenge": None, "gsm8k": "gsm8k_q15", "C": None}


def _mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts b (only first right) and c (only second right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))])


# ---------------------------------------------------------------------------
# Phase hf
# ---------------------------------------------------------------------------

def phase_hf(a) -> None:
    import torch

    from colony_serving import (
        ColonyRegistry, ColonyRouter, HostEmbeddingEncoder, HostMidLayerEncoder, load_colony_manifest,
        strip_format_instructions,
    )
    from colony_serving.bundle import load_colony_tensors
    from colony_serving.vllm_plugin import ColonyHFEngine
    from colony_world.benchmarks import load_benchmark, verify_answer
    from colony_world.tools.colony_sleep import _start_of, load_full_host

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bdir = Path(a.bundles)
    t_all = time.time()

    bench_map = {
        "linear_cot": load_benchmark("linear_cot", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "arc_challenge": load_benchmark("arc_challenge", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "gsm8k": load_benchmark("gsm8k", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "C": load_benchmark("C", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved_c),
    }
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype="auto", attn_implementation="auto", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    model, tok, plain, dev = hs["model"], hs["tok"], hs["plain"], hs["dev"]
    L, H = hs["L"], hs["H"]
    d_model = int(getattr(model.config, "hidden_size", 0))
    print(f"Host: {a.host_model} ({L}L x {H}, d={d_model}, dtype={hs['dtype']})", flush=True)

    registry = ColonyRegistry(device=dev, host_L=L, host_H=H, host_d_model=d_model, max_gpu_colonies=16)
    for sub in sorted(bdir.iterdir()):
        if sub.is_dir() and (sub / "manifest.json").exists():
            registry.register(sub, warm_gpu=True)
    gsm_members = sorted(c for c in os.listdir(bdir) if c.startswith("gsm8k_r"))
    exp2_members = sorted(c for c in os.listdir(bdir) if c.startswith("exp2_r"))
    gsm_members = [c.removesuffix(".colony") for c in gsm_members]
    exp2_members = [c.removesuffix(".colony") for c in exp2_members]
    registry.register_stack("gsm8k_q15", gsm_members, domain_tags=["gsm8k"], warm_gpu=True)
    registry.register_stack("exp2_shared_q15", exp2_members, domain_tags=["shared"], warm_gpu=True)
    inline = {"gsm8k_q15": "+".join(gsm_members), "exp2_shared_q15": "+".join(exp2_members)}
    print(f"Bundles: {[c['colony_id'] for c in registry.list_colonies()]} | stacks {inline}", flush=True)

    # Routers exactly as eval_m0.py (Router A on stripped text, Router B on embedded mid-layer signatures).
    mid_layer = L // 2
    mid_enc = HostMidLayerEncoder(model, tok, target_layer=mid_layer)
    sig_gsm = mid_enc.compute_colony_signature([t["prompt"] for t in bench_map["gsm8k"]["life"][:64]])
    router_a = ColonyRouter(encoder=HostEmbeddingEncoder(model, tok), min_certainty=0.35, min_ood_sim=0.10)
    router_a.fit_domain("linear_cot_q15", [strip_format_instructions(t["prompt"]) for t in bench_map["linear_cot"]["life"]])
    router_a.fit_domain("gsm8k_q15", [strip_format_instructions(t["prompt"]) for t in bench_map["gsm8k"]["life"]])
    router_a.fit_background([strip_format_instructions(t["prompt"]) for t in
                             bench_map["C"]["life"] + bench_map["arc_challenge"]["life"]])
    router_b = ColonyRouter(encoder=mid_enc, min_certainty=0.35)
    lin_b = bdir / "linear_cot_q15.colony"
    router_b.register_bundle_signature("linear_cot_q15", load_colony_manifest(lin_b), load_colony_tensors(lin_b, device="cpu"))
    router_b.register_bundle_signature("gsm8k_q15", dict(default_f_scale=1.0, routing=dict(
        encoder="host_mid_layer", layer=mid_layer, sim_mean=float(sig_gsm["sim_mean"]),
        sim_p10=float(sig_gsm["sim_p10"]), neu_p95=float(sig_gsm["neu_p95"]), ood_floor=float(sig_gsm["ood_floor"]),
    )), {"routing_proto": sig_gsm["proto"]})

    engine = ColonyHFEngine(model, tok, registry, router_a, device=dev, attach_host_encoder=False)

    items: List[Dict[str, Any]] = []
    for bn in BENCHES:
        for qi, t in enumerate(bench_map[bn]["reserved"]):
            items.append(dict(bench=bn, qi=qi, ids=plain.encode(t["prompt"]), start=_start_of(plain, t["prompt"]),
                              mnt=int(t.get("max_new_tokens", 128)), answer=t["answer"], verifier=t["verifier"],
                              prompt=t["prompt"]))

    overrides = {
        "base": {b: None for b in BENCHES},
        "shared_stack": {b: "exp2_shared_q15" for b in BENCHES},
        "oracle": dict(EXPECTED_ROUTE),
    }
    results: Dict[str, Any] = {}
    for cfg in a.configs.split(","):
        router = {"router_a": router_a, "router_b": router_b}.get(cfg)
        engine.router = router if router is not None else router_a
        recs: List[Optional[dict]] = [None] * len(items)
        buckets: Dict[int, List[int]] = {}
        for i, it in enumerate(items):
            buckets.setdefault(it["mnt"], []).append(i)
        t0 = time.time()
        for mnt, idxs in sorted(buckets.items()):
            idxs.sort(key=lambda i: len(items[i]["ids"]))
            for j in range(0, len(idxs), a.batch_size):
                chunk = idxs[j:j + a.batch_size]
                reqs = []
                for i in chunk:
                    it = items[i]
                    r = dict(req_id=f"{cfg}-{it['bench']}-{it['qi']}", input_ids=it["ids"], start_pos=it["start"])
                    if router is None:
                        ov = overrides[cfg][it["bench"]]
                        r["colony_id"] = "none" if ov is None else ov
                        r["prompt"] = it["prompt"]
                    else:
                        r["colony_id"] = "auto"
                        r["prompt"] = strip_format_instructions(it["prompt"]) if cfg == "router_a" else it["prompt"]
                    reqs.append(r)
                for i, res in zip(chunk, engine.generate_batch(reqs, max_new_tokens=mnt, temperature=0.0)):
                    it = items[i]
                    recs[i] = dict(route=res.route.colony_id, f_scale=float(res.route.f_scale),
                                   route_ms=float(res.route.latency_ms), text=res.text,
                                   ok=bool(verify_answer(res.text, it["answer"], it["verifier"])),
                                   ntok=int(res.completion_tokens))
        dt = time.time() - t0
        results[cfg] = dict(elapsed_s=round(dt, 1), recs=recs)
        acc = {b: sum(r["ok"] for r, it in zip(recs, items) if it["bench"] == b) for b in BENCHES}
        print(f"  [HF {cfg:12s} {dt:6.1f}s] {acc}", flush=True)
        torch.cuda.empty_cache()

    for it in items:
        it.pop("prompt", None)
    json.dump(dict(host=str(a.host_model), bundles=str(bdir), inline_stacks=inline, items=items, hf=results,
                   elapsed_s=round(time.time() - t_all, 1)), open(out / "hf.json", "w", encoding="utf-8"))
    print(f"=== HF phase done -> {out / 'hf.json'} ({time.time() - t_all:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Phase vllm
# ---------------------------------------------------------------------------

def phase_vllm(a) -> None:
    from colony_serving.vllm_plugin import encode_colony_request_id
    from colony_world.benchmarks import verify_answer

    out = Path(a.out)
    hf = json.load(open(out / "hf.json", encoding="utf-8"))
    items, inline = hf["items"], hf["inline_stacks"]
    url = a.vllm_url.rstrip("/")
    for _ in range(600):
        try:
            urllib.request.urlopen(f"{url}/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
    else:
        sys.exit(f"vLLM at {url} not ready")
    model_name = json.loads(urllib.request.urlopen(f"{url}/v1/models", timeout=10).read())["data"][0]["id"]

    def call(i: int, cfg: str) -> dict:
        it = items[i]
        hr = hf["hf"][cfg]["recs"][i]
        cid = hr["route"]
        cid = inline.get(cid, cid) if cid is not None else None
        rid = encode_colony_request_id(cid, hr["f_scale"] if cid is not None else 0.0, it["start"],
                                       f"{cfg[:3]}{it['bench'][:3]}{it['qi']}")
        body = dict(model=model_name, prompt=it["ids"], max_tokens=it["mnt"], temperature=0.0, top_p=1.0, top_k=-1,
                    repetition_penalty=1.0, skip_special_tokens=True)
        req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Request-Id": rid}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        txt = d["choices"][0]["text"]
        return dict(text=txt, ok=bool(verify_answer(txt, it["answer"], it["verifier"])),
                    ntok=int(d["usage"]["completion_tokens"]), ms=(time.perf_counter() - t0) * 1000.0)

    res_path = out / f"vllm_{a.tag}.json"
    res = json.load(open(res_path, encoding="utf-8")) if res_path.exists() else {}
    for cfg in a.configs.split(","):
        if cfg not in hf["hf"]:
            print(f"skip {cfg}: not in hf.json")
            continue
        # Interleave benchmarks so every in-flight window mixes colonies and clean-host requests.
        order = sorted(range(len(items)), key=lambda i: (items[i]["qi"], items[i]["bench"]))
        if a.limit_per_bench > 0:
            order = [i for i in order if items[i]["qi"] < a.limit_per_bench]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            outs = list(ex.map(lambda i: call(i, cfg), order))
        recs: List[Optional[dict]] = [None] * len(items)
        for i, o in zip(order, outs):
            recs[i] = o
        dt = time.time() - t0
        ntok = sum(r["ntok"] for r in recs if r is not None)
        res[cfg] = dict(elapsed_s=round(dt, 1), tok_per_s=round(ntok / dt, 1), recs=recs)
        acc = {b: sum(r["ok"] for r, it in zip(recs, items) if r is not None and it["bench"] == b) for b in BENCHES}
        print(f"  [vLLM:{a.tag} {cfg:12s} {dt:6.1f}s {ntok / dt:7.1f} tok/s] {acc}", flush=True)
        json.dump(res, open(res_path, "w", encoding="utf-8"))
    print(f"=== vLLM phase done -> {res_path}", flush=True)


# ---------------------------------------------------------------------------
# Phase report
# ---------------------------------------------------------------------------

def _pair(r1: List[dict], r2: List[dict], idx: List[int]) -> Tuple[int, int, int, int, float, float]:
    a1 = sum(r1[i]["ok"] for i in idx)
    a2 = sum(r2[i]["ok"] for i in idx)
    b = sum(r1[i]["ok"] and not r2[i]["ok"] for i in idx)
    c = sum(r2[i]["ok"] and not r1[i]["ok"] for i in idx)
    same = sum(r1[i]["text"].strip() == r2[i]["text"].strip() for i in idx)
    return a1, a2, b, c, _mcnemar(b, c), 100.0 * same / max(len(idx), 1)


def phase_report(a) -> None:
    out = Path(a.out)
    hf = json.load(open(out / "hf.json", encoding="utf-8"))
    items = hf["items"]
    vl = json.load(open(out / "vllm_plugin.json", encoding="utf-8"))
    van_path = out / "vllm_vanilla.json"
    van = json.load(open(van_path, encoding="utf-8")) if van_path.exists() else None
    by_b = {b: [i for i, it in enumerate(items) if it["bench"] == b] for b in BENCHES}
    all_i = list(range(len(items)))
    lines: List[str] = []
    rep: Dict[str, Any] = {}

    def pct(k: int, n: int) -> str:
        return f"{100.0 * k / max(n, 1):.2f}"

    lines.append("## Accuracy per configuration: HF reference vs vLLM + plugin (same tokens, same routes)\n")
    lines.append("| config | engine | " + " | ".join(f"{b} (n={len(by_b[b])})" for b in BENCHES) + " | AVG | time s |")
    lines.append("|---|---|" + "---|" * (len(BENCHES) + 2))
    for cfg in CONFIGS:
        if cfg not in hf["hf"] or cfg not in vl:
            continue
        for eng, src in (("HF", hf["hf"][cfg]), ("vLLM", vl[cfg])):
            accs = [100.0 * sum(src["recs"][i]["ok"] for i in by_b[b]) / len(by_b[b]) for b in BENCHES]
            lines.append(f"| {cfg} | {eng} | " + " | ".join(f"{x:.2f}" for x in accs)
                         + f" | {sum(accs) / len(accs):.2f} | {src['elapsed_s']} |")
            rep.setdefault(cfg, {})[eng] = dict(acc=dict(zip(BENCHES, accs)), avg=sum(accs) / len(accs),
                                                 elapsed_s=src["elapsed_s"])

    lines.append("\n## HF vs vLLM, paired (McNemar exact; +only HF / -only vLLM; identical text %)\n")
    lines.append("| config | " + " | ".join(BENCHES) + " | all |")
    lines.append("|---|" + "---|" * (len(BENCHES) + 1))
    for cfg in CONFIGS:
        if cfg not in hf["hf"] or cfg not in vl:
            continue
        cells = []
        for idx in [by_b[b] for b in BENCHES] + [all_i]:
            _, _, b, c, p, same = _pair(hf["hf"][cfg]["recs"], vl[cfg]["recs"], idx)
            cells.append(f"+{b}/-{c} p={p:.2g} · {same:.0f}%")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")

    lines.append("\n## Each configuration vs base, both inside vLLM (McNemar exact; +only config / -only base)\n")
    lines.append("| config | " + " | ".join(BENCHES) + " | all |")
    lines.append("|---|" + "---|" * (len(BENCHES) + 1))
    for cfg in CONFIGS:
        if cfg == "base" or cfg not in vl or "base" not in vl:
            continue
        cells = []
        for idx in [by_b[b] for b in BENCHES] + [all_i]:
            a1, a2, b, c, p, _ = _pair(vl[cfg]["recs"], vl["base"]["recs"], idx)
            cells.append(f"{pct(a1, len(idx))} vs {pct(a2, len(idx))} (+{b}/-{c}, p={p:.2g})")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")

    lines.append("\n## Routing (decided once in the HF phase; replayed in vLLM)\n")
    for cfg in ("router_a", "router_b"):
        if cfg not in hf["hf"]:
            continue
        recs = hf["hf"][cfg]["recs"]
        hits = sum(recs[i]["route"] == EXPECTED_ROUTE[items[i]["bench"]] for i in all_i)
        conf = {b: {} for b in BENCHES}
        for i in all_i:
            k = recs[i]["route"] or "__clean_host__"
            conf[items[i]["bench"]][k] = conf[items[i]["bench"]].get(k, 0) + 1
        lat = [recs[i]["route_ms"] for i in all_i]
        lines.append(f"- **{cfg}**: route_acc {100.0 * hits / len(all_i):.1f}% · p50 {_percentile(lat, .5):.2f} ms · "
                     f"p95 {_percentile(lat, .95):.2f} ms · confusion {json.dumps(conf)}")
        rep.setdefault(cfg, {})["routing"] = dict(acc=100.0 * hits / len(all_i), confusion=conf,
                                                  p50_ms=_percentile(lat, .5), p95_ms=_percentile(lat, .95))

    if van is not None and "base" in van and "base" in vl:
        a1, a2, b, c, p, same = _pair(van["base"]["recs"], vl["base"]["recs"], all_i)
        lines.append("\n## Zero harm without a colony: vanilla vLLM vs vLLM + plugin (base config)\n")
        lines.append(f"- identical text {same:.1f}% · accuracy {pct(a1, len(all_i))} vs {pct(a2, len(all_i))} "
                     f"(+{b}/-{c}, p={p:.2g}) · throughput {van['base']['tok_per_s']} vs {vl['base']['tok_per_s']} tok/s")
        rep["vanilla_vs_plugin_base"] = dict(identical_pct=same, b=b, c=c, p=p,
                                             tok_s_vanilla=van["base"]["tok_per_s"], tok_s_plugin=vl["base"]["tok_per_s"])

    lines.append("\n## Throughput in vLLM (all requests of a configuration in flight, concurrency window)\n")
    for cfg in CONFIGS:
        if cfg in vl:
            lines.append(f"- {cfg}: {vl[cfg]['tok_per_s']} tok/s ({vl[cfg]['elapsed_s']} s)")

    md = "\n".join(lines) + "\n"
    (out / "report.md").write_text(md, encoding="utf-8")
    json.dump(rep, open(out / "report.json", "w", encoding="utf-8"), indent=2)
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="M0 router + specialist colonies: HF reference vs vLLM plugin (paired).")
    ap.add_argument("--phase", required=True, choices=("hf", "vllm", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--host-model", default="")
    ap.add_argument("--bundles", default="")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--n-life-fit", type=int, default=160)
    ap.add_argument("--n-reserved", type=int, default=150)
    ap.add_argument("--n-reserved-c", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001")
    ap.add_argument("--tag", default="plugin")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit-per-bench", type=int, default=0, help="vllm phase: only the first N questions per benchmark")
    a = ap.parse_args()
    {"hf": phase_hf, "vllm": phase_vllm, "report": phase_report}[a.phase](a)


if __name__ == "__main__":
    main()

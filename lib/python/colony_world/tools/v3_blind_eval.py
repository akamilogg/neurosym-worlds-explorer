#!/usr/bin/env python3
"""Official blind confirmation for Mode 2 `v3_ssm_graph` bundles on full 1,319 `gsm8k_std` test + 250 `C` in vLLM.

Evaluates:
  - Clean Host (`None`)
  - `v3_live` (full SSM + bi-directional Key-Query communication + `mlp.down_proj`)
  - `v3_cut_comm` (causal ablation: `comm_mode='cut'`, exact same weights!)
  - Optional `--include-no-ssm` (`use_ssm=False` causal ablation)
Reports exact `right/n`, delta pp, paired `rescued/broken`, exact two-sided McNemar `p`, mean tokens, and `C`.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.vllm_colony_engine import ColonyVLLMEngine


class _DummyHostModel:
    def to(self, *args, **kwargs):
        return self


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def make_ablation_bundle(src_dir: Path, dst_dir: Path, cid: str, **manifest_overrides) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "weights.safetensors", dst_dir / "weights.safetensors")
    with open(src_dir / "manifest.json", encoding="utf-8") as f:
        m = json.load(f)
    m["colony_id"] = cid
    m.update(manifest_overrides)
    with open(dst_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    return dst_dir


def eval_single(
    eng: ColonyVLLMEngine,
    prompts: List[Tuple[List[int], int]],
    items: List[Dict[str, Any]],
    cid: Optional[str],
    *,
    dose: float,
    max_tokens: int,
    eos_id: int,
) -> Tuple[List[bool], float, float]:
    t0 = time.time()
    fs = 0.0 if cid is None else float(dose)
    outs = eng.generate_routed(
        prompts, [(cid, fs)] * len(prompts), n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
    )
    oks, tot_tok = [], 0
    for it, row in zip(items, outs):
        seq, _, txt = row[0]
        tot_tok += len(seq)
        oks.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
    return oks, tot_tok / max(len(items), 1), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="Path to `champion_v3.colony` bundle directory")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--n-test", type=int, default=1319)
    ap.add_argument("--n-c", type=int, default=250)
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--include-no-ssm", action="store_true")
    a = ap.parse_args()

    bundle_dir = Path(a.bundle)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    eos_id = tok.eos_token_id

    b_g = load_benchmark("gsm8k_std", n_life=1, n_holdout=1, n_reserved=a.n_test)
    b_c = load_benchmark("C", n_life=1, n_holdout=1, n_reserved=a.n_c)
    g_items = b_g["reserved"]
    c_items = b_c["reserved"]
    g_prompts = encode_items(tok, g_items)
    c_prompts = encode_items(tok, c_items)
    print(f"[Blind Eval] Loaded {len(g_items)} official gsm8k_std test qs + {len(c_items)} C confirmation qs", flush=True)

    eng = ColonyVLLMEngine(
        _DummyHostModel(), torch.device("cuda"), tok, a.model, beta=0.04,
        max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
    )

    try:
        host_g_ok, host_g_tok, dt_hg = eval_single(eng, g_prompts, g_items, None, dose=0.0, max_tokens=768, eos_id=eos_id)
        host_c_ok, host_c_tok, dt_hc = eval_single(eng, c_prompts, c_items, None, dose=0.0, max_tokens=16, eos_id=eos_id)
        n_hg = sum(host_g_ok)
        print(
            f"  Clean Host   | gsm8k_std={n_hg}/{len(g_items)} ({100*n_hg/len(g_items):.2f}%, tok={host_g_tok:.1f}, {dt_hg:.1f}s) | "
            f"C={sum(host_c_ok)}/{len(c_items)} ({100*sum(host_c_ok)/len(c_items):.1f}%)",
            flush=True,
        )

        report: Dict[str, Any] = dict(
            bundle=str(bundle_dir),
            dose=float(a.dose),
            n_test=len(g_items),
            n_c=len(c_items),
            host=dict(
                gsm8k_std_right=n_hg, gsm8k_std_acc=n_hg / len(g_items), gsm8k_std_tok=host_g_tok, elapsed_s=round(dt_hg, 1),
                C_right=sum(host_c_ok), C_acc=sum(host_c_ok) / len(c_items),
            ),
            variants={},
        )

        with tempfile.TemporaryDirectory(prefix="v3_blind_") as td:
            td_p = Path(td)
            variants = [
                ("v3_live", bundle_dir),
                ("v3_cut_comm", make_ablation_bundle(bundle_dir, td_p / "cut.colony", "v3_cut_comm", comm_mode="cut")),
            ]
            if a.include_no_ssm:
                variants.append(
                    ("v3_no_ssm", make_ablation_bundle(bundle_dir, td_p / "nossm.colony", "v3_no_ssm", use_ssm=False))
                )

            for name, bdir in variants:
                eng.register_bundle(bdir, name, overwrite=True)
                vg_ok, vg_tok, dt_g = eval_single(eng, g_prompts, g_items, name, dose=a.dose, max_tokens=768, eos_id=eos_id)
                vc_ok, _, dt_c = eval_single(eng, c_prompts, c_items, name, dose=a.dose, max_tokens=16, eos_id=eos_id)
                eng.unregister_bundles([name])

                n_vg = sum(vg_ok)
                resc = sum(1 for h, v in zip(host_g_ok, vg_ok) if (not h) and v)
                brok = sum(1 for h, v in zip(host_g_ok, vg_ok) if h and (not v))
                p_val = mcnemar_exact_p(resc, brok)
                dpp = 100.0 * ((n_vg - n_hg) / len(g_items))
                print(
                    f"  {name:12s} | gsm8k_std={n_vg}/{len(g_items)} ({100*n_vg/len(g_items):.2f}%, {dpp:+.2f} pp, "
                    f"resc={resc}, brok={brok}, p={p_val:.4f}, tok={vg_tok:.1f}, {dt_g:.1f}s) | "
                    f"C={sum(vc_ok)}/{len(c_items)} ({100*sum(vc_ok)/len(c_items):.1f}%)",
                    flush=True,
                )
                report["variants"][name] = dict(
                    gsm8k_std_right=n_vg, gsm8k_std_acc=n_vg / len(g_items), delta_pp=dpp,
                    rescued=resc, broken=brok, p_mcnemar=p_val, gsm8k_std_tok=vg_tok, elapsed_s=round(dt_g, 1),
                    C_right=sum(vc_ok), C_acc=sum(vc_ok) / len(c_items),
                )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved blind report -> {out_path}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()

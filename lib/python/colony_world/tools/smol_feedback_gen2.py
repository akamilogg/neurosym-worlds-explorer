#!/usr/bin/env python3
"""Close the two-host spiral loop (`H_1 → SmolLM2-135M`, Gen 1 → Gen 2).

Given a promoted Gen-1 LoRA adapter (e.g. `uso1_active_only_a075`):
  1. Merges the PEFT LoRA adapter cleanly into `Qwen2.5-1.5B` -> `out_dir/model_h1` (BF16).
  2. Samples NEW greedy reasoning traces directly from `H_1` on a balanced, strictly
     prompt-disjoint panel of `SmolLM2`'s train / val / test / OOD-openbook prompts.
  3. Captures `H_1`'s updated L13 and L26 residual concept states (exact same `seed=413`
     normalized 128-dim projection as `conceptlm_smol.py`) at byte-aligned token boundaries
     between `Qwen` and `SmolLM2` tokenizers -> saves `data.pt` and `host_states.pt`.
  4. Adapts `SmolLM2`'s two linear projections (`tok3_maps.pt`, L14/L28 -> H_1 L13/L26) on the
     train split so `smol_dream_phase1.py --smol-dir <out_dir/smol_h1> --seed-germlines ...`
     can immediately run Gen-2 evolution pitting Gen-1 Baldwin lineages (incl. Qwen back-transplant
     + recombinations + noise) against fresh random founders on `H_1`'s new vector space!
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.conceptlm_smol import SEOS, byte_maps

SMOL_SRC_DEFAULT = "runs/spiral-graph/state_traffic_01/predictor/smol"


def merge_peft_lora_into_model(base_model_dir: str, adapter_dir: Path, out_model_dir: Path) -> Path:
    """Losslessly merge a PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`)
    into `base_model_dir` in FP32 precision and save BF16 HuggingFace weights to `out_model_dir`."""
    if (out_model_dir / "config.json").exists() and (out_model_dir / "model.safetensors").exists():
        print(f"  [Merge H1] Reusing existing merged model at {out_model_dir}", flush=True)
        return out_model_dir

    t0 = time.time()
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_r = float(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])
    scale = lora_alpha / lora_r

    print(f"=== [Merge H1] Merging {adapter_dir} (r={int(lora_r)}, alpha={lora_alpha}, scale={scale:.4f}) -> {out_model_dir} ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_model_dir, dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(base_model_dir, local_files_only=True)
    sd_lora = load_file(str(adapter_dir / "adapter_model.safetensors"))

    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd_lora.items():
        if ".lora_A." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_A.")[0] + ".weight"
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in k:
            base_k = k.replace("base_model.model.", "").split(".lora_B.")[0] + ".weight"
            pairs.setdefault(base_k, {})["B"] = v

    sd_base = model.state_dict()
    merged_count = 0
    max_delta = 0.0
    for base_k, ab in pairs.items():
        assert base_k in sd_base, f"Missing base weight {base_k}"
        W = sd_base[base_k].float()
        dW = (ab["B"].float() @ ab["A"].float()) * scale
        max_delta = max(max_delta, float(dW.abs().max().item()))
        sd_base[base_k].copy_((W + dW).to(sd_base[base_k].dtype))
        merged_count += 1

    out_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_model_dir, safe_serialization=True)
    tok.save_pretrained(out_model_dir)
    print(f"  Merged {merged_count} LoRA weight matrices (max |dW|={max_delta:.5f}) in {time.time()-t0:.1f}s", flush=True)
    del model, sd_lora
    gc.collect()
    return out_model_dir


def select_feedback_prompts(
    src_data_path: Path,
    *,
    seed: int = 103,
    n_train_gsm: int = 128,
    n_train_sci: int = 64,
    n_train_cs: int = 64,
    n_val_gsm: int = 32,
    n_val_sci: int = 16,
    n_val_cs: int = 16,
    n_test_gsm: int = 56,
    n_test_sci: int = 20,
    n_test_cs: int = 20,
    n_test_ob: int = 20,
) -> List[Dict[str, Any]]:
    """Select strictly prompt-disjoint train / val / test / OOD-openbook prompts from `data.pt`."""
    rows = torch.load(src_data_path, map_location="cpu", weights_only=False)
    rng = random.Random(seed)

    def _pick(split: str, dom: str, k: int) -> List[Dict[str, Any]]:
        seen = set()
        cand = []
        for r in rows:
            if r["split"] != split or r["domain"] != dom:
                continue
            key = tuple(r["sp"])
            if key in seen:
                continue
            seen.add(key)
            cand.append(dict(split=split, domain=dom, qp=list(r["qp"]), sp=list(r["sp"])))
        rng.shuffle(cand)
        return cand[:k]

    picked = (
        _pick("train", "gsm", n_train_gsm)
        + _pick("train", "science", n_train_sci)
        + _pick("train", "commonsense", n_train_cs)
        + _pick("val", "gsm", n_val_gsm)
        + _pick("val", "science", n_val_sci)
        + _pick("val", "commonsense", n_val_cs)
        + _pick("test", "gsm", n_test_gsm)
        + _pick("test", "science", n_test_sci)
        + _pick("test", "commonsense", n_test_cs)
        + _pick("test", "openbook", n_test_ob)
    )
    return picked


@torch.no_grad()
def sample_h1_traces_and_states(
    h1_model_dir: Path,
    smol_model_dir: Path,
    picked: Sequence[Dict[str, Any]],
    out_smol_dir: Path,
    *,
    max_new: int = 256,
    batch_size: int = 16,
) -> Tuple[List[Dict[str, Any]], List[torch.Tensor]]:
    """Sample fresh greedy traces from `H_1`, align tokens byte-by-byte with `SmolLM2`,
    and capture `H_1`'s updated L13/L26 projected ColBERT states (exact `seed=413` projection)."""
    t0 = time.time()
    qtok = AutoTokenizer.from_pretrained(h1_model_dir, local_files_only=True)
    stok = AutoTokenizer.from_pretrained(smol_model_dir, local_files_only=True)
    qeos = int(qtok.convert_tokens_to_ids("<|im_end|>"))
    tb = byte_maps()
    qb: Dict[int, bytes] = {}
    sb: Dict[int, bytes] = {}

    def qbytes(t: int) -> bytes:
        if t not in qb:
            qb[t] = tb(qtok, t)
        return qb[t]

    def sbytes(t: int) -> bytes:
        if t not in sb:
            sb[t] = tb(stok, t)
        return sb[t]

    model = AutoModelForCausalLM.from_pretrained(h1_model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1) Sample greedy traces from H_1 in length-sorted batches
    Q = len(picked)
    qa_list: List[List[int]] = [None] * Q  # type: ignore
    comp_list: List[bool] = [False] * Q
    order = sorted(range(Q), key=lambda i: len(picked[i]["qp"]))
    for s in range(0, Q, batch_size):
        b_idxs = order[s:s + batch_size]
        ps = [picked[i]["qp"] for i in b_idxs]
        L_p = max(map(len, ps))
        ids = torch.full((len(ps), L_p), qeos, dtype=torch.long, device="cuda")
        att = torch.zeros(len(ps), L_p, dtype=torch.long, device="cuda")
        for loc_i, p in enumerate(ps):
            ids[loc_i, L_p - len(p):] = torch.tensor(p, device="cuda")
            att[loc_i, L_p - len(p):] = 1
        gen_out = model.generate(
            input_ids=ids, attention_mask=att,
            max_new_tokens=max_new, do_sample=False,
            eos_token_id=qeos, pad_token_id=qeos,
        )[:, L_p:].cpu()
        for loc_i, orig_i in enumerate(b_idxs):
            row = gen_out[loc_i].tolist()
            if qeos in row:
                e_i = row.index(qeos)
                qa_list[orig_i] = row[:e_i]
                comp_list[orig_i] = True
            else:
                qa_list[orig_i] = row
                comp_list[orig_i] = False
    print(f"  [H1 Sample] Generated {Q} traces from H_1 (complete={sum(comp_list)}/{Q}) in {time.time()-t0:.1f}s", flush=True)

    # 2) Byte-align H_1 answer tokens with SmolLM2 tokens
    out_rows: List[Dict[str, Any]] = []
    skipped = 0
    for i, r in enumerate(picked):
        qa = qa_list[i]
        if len(qa) < 4:
            skipped += 1
            continue
        qends, o = [], 0
        for t in qa:
            o += len(qbytes(t))
            qends.append(o)
        full = b"".join(qbytes(t) for t in qa)
        try:
            text = full.decode("utf-8")
        except UnicodeDecodeError:
            skipped += 1
            continue
        stoks = stok.encode(text, add_special_tokens=False)
        if b"".join(sbytes(t) for t in stoks) != full:
            skipped += 1
            continue
        tends, o = [], 0
        for t in stoks:
            o += len(sbytes(t))
            tends.append(o)
        common = sorted(set(qends) & set(tends))
        if len(common) < 4:
            skipped += 1
            continue
        qi = {e: k for k, e in enumerate(qends)}
        ti = {e: k for k, e in enumerate(tends)}
        end = [SEOS] if comp_list[i] else []
        out_rows.append(dict(
            split=r["split"], domain=r["domain"],
            qp=r["qp"], qa=qa, sp=r["sp"], tok=stoks + end,
            n=len(qa), q_at=[qi[e] for e in common], tok_at=[ti[e] for e in common],
        ))
    print(f"  [H1 Align] Kept {len(out_rows)}/{Q} aligned rows (skipped={skipped})", flush=True)

    # 3) Capture H_1 L13 & L26 normalized residual states with exact seed=413 random projection
    proj = (torch.randn(1536, 128, generator=torch.Generator().manual_seed(413)) / (128.0 ** 0.5)).to("cuda")
    states: List[torch.Tensor] = []
    for s in range(0, len(out_rows), 8):
        grp = out_rows[s:s + 8]
        seqs = [r["qp"] + r["qa"] for r in grp]
        T_m = max(map(len, seqs))
        ids = torch.full((len(seqs), T_m), qeos, dtype=torch.long, device="cuda")
        att = torch.zeros(len(seqs), T_m, dtype=torch.long, device="cuda")
        for loc_i, sq in enumerate(seqs):
            ids[loc_i, :len(sq)] = torch.tensor(sq, device="cuda")
            att[loc_i, :len(sq)] = 1
        out = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True)
        # HuggingFace hidden_states[l+1] is the output after transformer block `l` (blocks 13 & 26!)
        h13 = F.normalize(out.hidden_states[14].float(), dim=-1) @ proj
        h26 = F.normalize(out.hidden_states[27].float(), dim=-1) @ proj
        for loc_i, r in enumerate(grp):
            idx = torch.tensor([len(r["qp"]) + a for a in r["q_at"]], device="cuda", dtype=torch.long)
            z = torch.stack([h13[loc_i, idx], h26[loc_i, idx]], dim=1).half().cpu()
            states.append(z)
    out_smol_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out_rows, out_smol_dir / "data.pt")
    torch.save(states, out_smol_dir / "host_states.pt")
    print(f"  [H1 Capture] Saved {len(states)} H_1 L13/L26 state tensors to {out_smol_dir} in {time.time()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_rows, states


def refit_smol_maps(
    smol_model_dir: Path,
    init_maps_path: Path,
    rows: Sequence[Dict[str, Any]],
    states: Sequence[torch.Tensor],
    out_maps_path: Path,
    *,
    epochs: int = 6,
    lr: float = 2e-3,
) -> Dict[str, float]:
    """Re-fit SmolLM2's two linear projections (`L14/L28 -> H_1 L13/L26`) on train split only."""
    t0 = time.time()
    smol = AutoModelForCausalLM.from_pretrained(smol_model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    smol.eval()
    for p in smol.parameters():
        p.requires_grad_(False)

    maps = nn.ModuleList([nn.Linear(576, 128), nn.Linear(576, 128)]).to("cuda")
    if init_maps_path.exists():
        maps.load_state_dict(torch.load(init_maps_path, map_location="cuda", weights_only=False))

    # Extract frozen SmolLM2 L14/L28 hidden features on train & val rows once (super fast!)
    tr_x0, tr_x1, tr_y0, tr_y1 = [], [], [], []
    va_x0, va_x1, va_y0, va_y1 = [], [], [], []
    with torch.no_grad():
        for i, r in enumerate(rows):
            if r["split"] not in ("train", "val"):
                continue
            seq = r["sp"] + r["tok"]
            p_len = len(r["sp"])
            ids = torch.tensor([seq], dtype=torch.long, device="cuda")
            out = smol.model(input_ids=ids, output_hidden_states=True)
            idx = torch.tensor([p_len + a for a in r["tok_at"]], device="cuda", dtype=torch.long)
            f0 = out.hidden_states[14][0, idx].float()
            f1 = out.hidden_states[28][0, idx].float()
            tgt = states[i].to("cuda", dtype=torch.float32)
            if r["split"] == "train":
                tr_x0.append(f0); tr_x1.append(f1); tr_y0.append(tgt[:, 0]); tr_y1.append(tgt[:, 1])
            else:
                va_x0.append(f0); va_x1.append(f1); va_y0.append(tgt[:, 0]); va_y1.append(tgt[:, 1])

    X0, X1 = torch.cat(tr_x0), torch.cat(tr_x1)
    Y0, Y1 = torch.cat(tr_y0), torch.cat(tr_y1)
    VX0, VX1 = torch.cat(va_x0), torch.cat(va_x1)
    VY0, VY1 = torch.cat(va_y0), torch.cat(va_y1)

    with torch.no_grad():
        val_before = 0.5 * (
            F.cosine_similarity(maps[0](VX0), VY0, dim=-1).mean().item()
            + F.cosine_similarity(maps[1](VX1), VY1, dim=-1).mean().item()
        )

    opt = torch.optim.Adam(maps.parameters(), lr=lr)
    N = X0.shape[0]
    bs = 1024
    for _ in range(epochs):
        perm = torch.randperm(N, device="cuda")
        for s in range(0, N, bs):
            j = perm[s:s + bs]
            loss = (1.0 - F.cosine_similarity(maps[0](X0[j]), Y0[j], dim=-1)).mean() + (1.0 - F.cosine_similarity(maps[1](X1[j]), Y1[j], dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        val_after = 0.5 * (
            F.cosine_similarity(maps[0](VX0), VY0, dim=-1).mean().item()
            + F.cosine_similarity(maps[1](VX1), VY1, dim=-1).mean().item()
        )
    torch.save(maps.state_dict(), out_maps_path)
    print(f"  [Refit Maps] SmolLM2 -> H_1 val cosine: {val_before:.4f} -> {val_after:.4f} ({time.time()-t0:.1f}s)", flush=True)
    del smol, maps
    gc.collect()
    torch.cuda.empty_cache()
    return dict(val_cos_before=round(val_before, 5), val_cos_after=round(val_after, 5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="runs/.models/qwen15")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--smol-src-dir", default=SMOL_SRC_DEFAULT)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=103)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    smol_src = Path(args.smol_src_dir)
    if args.adapter_dir:
        h1_model_dir = merge_peft_lora_into_model(args.base_model, Path(args.adapter_dir), out_dir / "model_h1")
    else:
        h1_model_dir = Path(args.base_model)
        print(f"  [Merge H1] No adapter provided; using base model directly: {h1_model_dir}", flush=True)
    picked = select_feedback_prompts(smol_src / "data.pt", seed=args.seed)
    smol_h1_dir = out_dir / "smol_h1"
    rows, states = sample_h1_traces_and_states(
        h1_model_dir, smol_src / "tok3_e3_model", picked, smol_h1_dir, max_new=args.max_new,
    )
    map_stats = refit_smol_maps(
        smol_src / "tok3_e3_model", smol_src / "tok3_maps.pt", rows, states, smol_h1_dir / "tok3_maps.pt",
    )
    meta = dict(
        h1_model_dir=str(h1_model_dir),
        adapter_dir=args.adapter_dir,
        smol_h1_dir=str(smol_h1_dir),
        n_rows=len(rows),
        split_counts=dict(Counter(r["split"] for r in rows)),
        domain_counts=dict(Counter(r["domain"] for r in rows)),
        map_stats=map_stats,
    )
    (out_dir / "feedback_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Closed-Loop Feedback Ready: {out_dir / 'feedback_meta.json'} ===", flush=True)


if __name__ == "__main__":
    main()

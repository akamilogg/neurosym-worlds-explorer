#!/usr/bin/env python3
"""Harvest verified on-policy rescues from a calibrated live `ProceduralColony` (`beta=0.06`,
`sensory_off=True`) on strictly training-split failing `Qwen2.5-1.5B` problems (`SCALED_TRAIN_SPECS`,
certified 0% overlap with all 3,650 blind `EVAL_SPECS` Crucible prompts).

Targets training items where base `Qwen2.5-1.5B` failed greedy (especially HARD unsolved items
missing from `e3_v2_dataset.pt`!), runs the live transplanted colony (greedy + optional low-temp
passes), strictly verifies every candidate with `verify_answers_batch`, and merges brand-new
colony rescues into an augmented dataset `e3_v2_plus_colony_dataset.pt` for Stage 3 consolidation.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _encode_chat
from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
from colony_world.v3.concept_mole import active_mole_gates
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony
from colony_world.v3.regime_host import (
    RegimeRouter,
    attach_frozen_regime_adapters,
    gate_for_regime,
    parse_regime_adapter_spec,
)


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@torch.no_grad()
def _generate_batch_colony(
    host: ColonyHost,
    tok: Any,
    prompts: Sequence[Sequence[int]],
    *,
    colony: Optional[ProceduralColony],
    max_new: int = 320,
    tau: float = 0.0,
    seed: int = 101,
    regime_k: Optional[int] = None,
    n_regimes: int = 0,
) -> Tuple[List[List[int]], List[str]]:
    eos = int(tok.convert_tokens_to_ids("<|im_end|>"))
    dev, dt = host.dev, host.dt
    L_layers = len(host.layers)
    B = len(prompts)
    L_p = max(map(len, prompts))
    g_reg = gate_for_regime(regime_k, n_regimes, dev)

    ids = torch.full((B, L_p), eos, dtype=torch.long, device=dev)
    att = torch.zeros(B, L_p + max_new, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
        att[i, L_p - len(p):] = True
    pos = (att.long().cumsum(-1) - 1).clamp_min(0)
    kv = [[torch.zeros(B, host.nk, L_p + max_new, host.hd, device=dev, dtype=dt) for _ in host.layers] for _ in range(2)]
    st: Dict[str, torch.Tensor] = {}
    tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
    mask0 = (tri[None] & att[:, None, :L_p])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)

    gen = torch.Generator(device=dev).manual_seed(int(seed)) if tau > 1e-6 else None

    def fwd_step(tok_in, p_in, a_pos, mk_in, first: bool):
        if colony is not None:
            on = torch.zeros(tok_in.shape, device=dev)
            on[:, -1] = 1
            colony.begin(*tok_in.shape, on=on, mask=att[:, a_pos:a_pos + tok_in.shape[1]], state=st, act_last=first and tok_in.shape[1] > 1)
        x = F.embedding(tok_in, host.m.model.embed_tokens.weight)
        with active_mole_gates(g_reg):
            for l in range(L_layers):
                x = host._layer(l, x, p_in, mk_in, kv, a_pos)
        return host._rms(x[:, -1], host.m.model.norm.weight) @ host.m.lm_head.weight.T

    def pick(lg):
        if tau <= 1e-6:
            return lg.argmax(-1)
        probs, ix = torch.softmax(lg.float() / tau, -1).topk(64)
        probs = probs * ((probs.cumsum(-1) - probs) < 0.95)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
        return ix.gather(1, torch.multinomial(probs, 1, generator=gen))[:, 0]

    host.colony = colony
    try:
        live = torch.arange(B, device=dev)
        x_tok = pick(fwd_step(ids, pos[:, :L_p], 0, mask0, True))
        out = torch.full((B, max_new), eos, dtype=torch.long, device=dev)
        out[:, 0] = x_tok
        for c_i in range(L_p, L_p + max_new - 1):
            step_i = c_i - L_p + 1
            if (c_i - L_p) % 16 == 0:
                keep = x_tok != eos
                r = int(keep.sum().item())
                if r == 0:
                    break
                if r < 0.8 * len(live):
                    live, x_tok, att, pos = live[keep], x_tok[keep], att[keep], pos[keep]
                    kv = [[z[keep] for z in Z] for Z in kv]
                    if st:
                        st = ProceduralColony.select(st, keep)
            y_tok = pick(fwd_step(x_tok[:, None], pos[:, c_i:c_i + 1], c_i, att[:, None, None, :c_i + 1], False))
            x_tok = torch.where(x_tok == eos, x_tok, y_tok)
            out[live, step_i] = x_tok
        out_cpu = out.cpu()
    finally:
        host.colony = None
        if colony is not None:
            colony._buf = None
            colony._cache.clear()
        del kv, st, ids, att, pos, mask0
        torch.cuda.empty_cache()

    toks_list, txt_list = [], []
    for i in range(B):
        row = out_cpu[i].tolist()
        if eos in row:
            t_i = row.index(eos)
            toks_list.append(row[:t_i + 1])
            txt_list.append(tok.decode(row[:t_i], skip_special_tokens=True))
        else:
            toks_list.append(row)
            txt_list.append(tok.decode(row, skip_special_tokens=True))
    return toks_list, txt_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colony", required=True)
    ap.add_argument("--model", default="runs/.models/qwen15")
    ap.add_argument("--dataset", default="runs/v3-e3-scaled/e3_v2_dataset.pt")
    ap.add_argument("--out-dataset", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--max-per-domain", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--passes", default="0.0,0.45")
    ap.add_argument("--regime-routing", default="", help="Optional beat0_routing.pt for frozen H_g^v2 host")
    ap.add_argument("--regime-adapters", default="", help="Comma-separated PEFT adapter dirs (e0,...,e{K-1})")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    existing_anc = {tuple(x["prompt_ids"]) for x in ds["sft_anchors"]}
    existing_dpo = {tuple(x["prompt_ids"]) for x in ds["dpo_pairs"]}

    # Collect strictly training-split (`life`) prompts NOT yet solved (neither anchor nor existing rescue!)
    candidates: List[Dict[str, Any]] = []
    for dname, n_req, _k_alt, _max_anc in SCALED_TRAIN_SPECS:
        if dname == "C":
            continue
        n_res_chk = 500
        b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=n_res_chk)
        items = b["life"][:n_req]
        if not items:
            continue
        max_tok = int(items[0]["max_new_tokens"])
        ver = str(items[0]["verifier"])
        enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
        added_d = 0
        for it, (pids, _plen) in zip(items, enc):
            key = tuple(pids)
            if key in existing_anc or key in existing_dpo:
                continue
            candidates.append(dict(
                domain=dname, prompt_ids=list(pids), answer=it["answer"],
                verifier=ver, max_new_tokens=min(args.max_new, max_tok),
            ))
            added_d += 1
            if added_d >= args.max_per_domain:
                break

    print(f"=== Live Colony Rescue Harvest | unsolved train candidates={len(candidates)} ({dict(Counter(c['domain'] for c in candidates))}) ===", flush=True)
    if not candidates:
        print("No unsolved candidates found; copying base dataset.")
        torch.save(ds, args.out_dataset)
        return

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_regimes = 0
    if args.regime_routing and args.regime_adapters:
        router = RegimeRouter.load(args.regime_routing)
        ad_list = parse_regime_adapter_spec(args.regime_adapters)
        rks = router.route_prompts(model, [c["prompt_ids"] for c in candidates], pad_id=im_end, batch_size=16)
        for c, rk in zip(candidates, rks):
            c["regime_k"] = rk
        _, n_regimes = attach_frozen_regime_adapters(model, ad_list)
        print(f"  Attached Frozen Regime-Host H_g^v2 (K={n_regimes}) for live colony harvest!", flush=True)

    host = ColonyHost(model, concept_layer=26)
    col = ProceduralColony.from_state(torch.load(args.colony, map_location="cpu", weights_only=False), device="cuda")
    col.fast = True

    # Group by `regime_k`, sort by prompt length, and chunk within safe prefill budget (<= 1536 tokens)
    def _run_pool(cands: List[Dict[str, Any]], use_col: Optional[ProceduralColony], tau: float, seed: int) -> Tuple[List[List[int]], List[bool]]:
        Q = len(cands)
        out_toks: List[List[int]] = [None] * Q  # type: ignore
        out_txts: List[str] = [""] * Q
        by_reg: Dict[Optional[int], List[int]] = {}
        for idx in range(Q):
            rk = cands[idx].get("regime_k", None) if n_regimes > 0 else None
            by_reg.setdefault(rk, []).append(idx)
        batches: List[Tuple[Optional[int], List[int]]] = []
        for rk, r_idxs in by_reg.items():
            r_idxs.sort(key=lambda i: len(cands[i]["prompt_ids"]))
            cur: List[int] = []
            for idx in r_idxs:
                pl = len(cands[idx]["prompt_ids"])
                if cur and (len(cur) >= args.batch_size or (len(cur) + 1) * pl > 1536):
                    batches.append((rk, cur)); cur = []
                cur.append(idx)
            if cur:
                batches.append((rk, cur))
        for bi, (brk, b_idxs) in enumerate(batches):
            ps = [cands[i]["prompt_ids"] for i in b_idxs]
            mn = max(cands[i]["max_new_tokens"] for i in b_idxs)
            t_b, x_b = _generate_batch_colony(host, tok, ps, colony=use_col, max_new=mn, tau=tau, seed=seed + 97 * bi, regime_k=brk, n_regimes=n_regimes)
            for loc_i, orig_i in enumerate(b_idxs):
                out_toks[orig_i] = t_b[loc_i]
                out_txts[orig_i] = x_b[loc_i]
        ok = [False] * Q
        by_v: Dict[str, List[int]] = {}
        for i, c in enumerate(cands):
            by_v.setdefault(c["verifier"], []).append(i)
        for ver, idxs in by_v.items():
            flags = verify_answers_batch([out_txts[i] for i in idxs], [cands[i]["answer"] for i in idxs], ver)
            for i, fl in zip(idxs, flags):
                ok[i] = bool(fl)
        return out_toks, ok

    # 1) Verify base Qwen greedy fails (gives authentic rejected trace!)
    base_toks, base_ok = _run_pool(candidates, None, tau=0.0, seed=args.seed)
    true_fail_idxs = [i for i, ok in enumerate(base_ok) if not ok]
    print(f"  Base Qwen2.5-1.5B greedy verified fails: {len(true_fail_idxs)}/{len(candidates)}", flush=True)

    # 2) Run live colony across requested temperature passes ONLY on verified base fails!
    taus = [float(x) for x in args.passes.split(",") if x.strip()]
    rescued_map: Dict[int, List[int]] = {}
    for pi, tau in enumerate(taus):
        rem_idxs = [i for i in true_fail_idxs if i not in rescued_map]
        if not rem_idxs:
            break
        sub_c = [candidates[i] for i in rem_idxs]
        c_toks, c_ok = _run_pool(sub_c, col, tau=tau, seed=args.seed + 1000 * (pi + 1))
        n_new = 0
        for loc_i, orig_i in enumerate(rem_idxs):
            if c_ok[loc_i]:
                rescued_map[orig_i] = c_toks[loc_i]
                n_new += 1
        print(f"  Colony pass {pi+1} (tau={tau}): +{n_new} brand-new verified rescues (total={len(rescued_map)}/{len(true_fail_idxs)})", flush=True)

    # 3) Build merged dataset preserving every existing anchor & dpo_pair + adding brand-new colony rescues
    new_pairs = []
    by_dom_new = Counter()
    for orig_i, chosen_ids in rescued_map.items():
        c = candidates[orig_i]
        rej_ids = base_toks[orig_i]
        new_pairs.append(dict(
            domain=c["domain"],
            prompt_ids=c["prompt_ids"],
            chosen_ids=chosen_ids,
            rejected_ids=rej_ids,
            lcp=_lcp(chosen_ids, rej_ids),
            source="live_sensory_colony",
        ))
        by_dom_new[c["domain"]] += 1

    merged = dict(ds)
    merged["dpo_pairs"] = list(ds["dpo_pairs"]) + new_pairs
    Path(args.out_dataset).parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.out_dataset)

    rep = dict(
        colony=args.colony,
        candidates_checked=len(candidates),
        verified_base_fails=len(true_fail_idxs),
        new_colony_rescues=len(new_pairs),
        new_rescues_by_domain=dict(by_dom_new),
        total_dpo_pairs=len(merged["dpo_pairs"]),
        total_sft_anchors=len(merged["sft_anchors"]),
        elapsed_s=round(time.time() - t0, 1),
    )
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved {args.out_dataset} (+{len(new_pairs)} colony rescues, by_dom={dict(by_dom_new)}) in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

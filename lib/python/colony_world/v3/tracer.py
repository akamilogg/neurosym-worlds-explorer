"""Surgical Day Tracer for Colony Physics v3 (Residual Stream + Multi-Scale SSM + Causal Proprioception).

Captures compact fp16 Sleep datasets from native on-policy rescues (e.g. `gsm8k_std` greedy-failed vs
`pass@16` rescued traces) + safeguard `ok` / `C` tokens:
  - `H_ssm`   : (S, L, M, d_model) fp16 RMS-normalized multi-scale causal SSM states (exact Day/Night parity!)
  - `U_prop`  : (S, 3) fp32 strictly causal host proprioception from `logits[pos - 1]`
  - `G_res`   : (S, L, d_model) fp16 exact residual margin gradients `d(margin)/d(h_l)`
  - `m0`      : (S,) fp32 host margin at each traced step
  - `h_norm`  : (S, L) fp32 raw `||h_l||` norms
  - `ok_mask` : (S,) bool (False = failing bifurcation `t*` to rescue; True = safe/ok step to preserve & stay silent)
  - `seq_ids` : (S,) long sequence IDs (chronological within each sequence for causal inter-token communication!)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .hook import causal_ssm_scan, compute_proprio_from_logits


def trace_residual_steps(
    model: Any,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    *,
    ssm_rhos: Sequence[float] = (0.0, 0.5, 0.85, 0.96),
    prefix_window: int = 1,
    ok_per_rescue: int = 2,
    fragile_per_record: int = 2,
    fragile_hi: float = 1.5,
    max_seq_len: int = 1024,
    store_device: str = "cpu",
) -> Dict[str, Any]:
    """Trace surgical divergence steps + causal prefix + fragile-safe hard negatives + confident ok steps.

    Each item in `records` is a dict:
      - `prompt_ids`: List[int] (formatted chat prompt token IDs)
      - `target_ids`: List[int] (correct completion token IDs)
      - `div_pos`: Optional[int] (first divergence token index in `target_ids` for rescues; None for safeguard items)
      - `is_safeguard`: bool (if True, sample fragile passing tokens + confident passing tokens as `ok_mask=True`!)
    """
    dev = next(model.parameters()).device
    L = len(model.model.layers)
    d_model = int(model.config.hidden_size)
    M = len(ssm_rhos)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    H_list: List[torch.Tensor] = []
    U_list: List[torch.Tensor] = []
    G_list: List[torch.Tensor] = []
    m0_list: List[float] = []
    hn_list: List[torch.Tensor] = []
    ok_list: List[bool] = []
    seq_list: List[int] = []
    meta_list: List[Dict[str, Any]] = []

    seq_counter = 0

    for rec_i, rec in enumerate(records):
        p_ids = list(rec["prompt_ids"])
        c_ids = list(rec["target_ids"])
        if not p_ids or not c_ids:
            continue
        full_ids = p_ids + c_ids
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
            c_ids = full_ids[len(p_ids):]
            if not c_ids:
                continue

        p_len = len(p_ids)
        T_gen = len(c_ids)
        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
        tgt = torch.tensor(full_ids[1:], dtype=torch.long, device=dev)

        # 1. No-grad forward to compute exact multi-scale SSM states from token 0, logits, margins & proprioception
        layer_h: List[Optional[torch.Tensor]] = [None] * L
        hooks_ng = []
        for li in range(L):
            def _make_cap(li=li):
                def _cap(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    layer_h[li] = h.detach()
                return _cap
            hooks_ng.append(model.model.layers[li].register_forward_hook(_make_cap()))

        with torch.no_grad():
            logits = model(inp).logits[0].float()  # (T_in, V)
        for hk in hooks_ng:
            hk.remove()

        gen_logits = logits[p_len - 1:]            # (T_gen, V) predicting c_ids[0..T_gen-1]
        gen_tgts = tgt[p_len - 1:]                 # (T_gen,)
        top2 = torch.topk(gen_logits, k=min(2, gen_logits.shape[-1]), dim=-1)
        tgt_logit = gen_logits[torch.arange(T_gen, device=dev), gen_tgts]
        other_max = torch.where(top2.indices[:, 0] == gen_tgts, top2.values[:, 1], top2.values[:, 0])
        margins = tgt_logit - other_max            # (T_gen,)

        # Build strictly causal proprioception for every generated step k in 0..T_gen-1
        # At k=0 (last prompt token), no previous generated token exists -> zeros.
        # At k>=1, uses logits from step k-1!
        U_gen = torch.zeros(T_gen, 3, device=dev, dtype=torch.float32)
        if T_gen > 1:
            U_gen[1:] = compute_proprio_from_logits(gen_logits[:-1], step_idx=0)
            for k in range(1, T_gen):
                U_gen[k, 2] = min(float(k) / 256.0, 2.0)

        # Decide which generation indices `k` to trace for this record
        is_safe = bool(rec.get("is_safeguard", False))
        selected_ks: List[Tuple[int, bool]] = []  # (k, is_ok_step)
        extra_ok: List[int] = []

        if is_safe:
            # Safeguard item (passing gsm8k_std OR C): prioritize FRAGILE passing forks (0.05 < m <= fragile_hi)
            # so Sleep gets direct hard-negative signal not to break razor-thin correct steps!
            frag_mask = (margins > 0.05) & (margins <= float(fragile_hi))
            frag_ks = frag_mask.nonzero().squeeze(1).tolist()
            if frag_ks and fragile_per_record > 0:
                # Sort by smallest positive margin (most fragile correct forks first!)
                frag_ks.sort(key=lambda idx_k: float(margins[idx_k].item()))
                for pk in frag_ks[:int(fragile_per_record)]:
                    selected_ks.append((int(pk), True))
            # Plus 1 confident ok token (e.g. C or normal safe step)
            ok_ks = (margins > float(fragile_hi)).nonzero().squeeze(1).tolist()
            if not ok_ks:
                ok_ks = (margins > 0.0).nonzero().squeeze(1).tolist()
            chosen_set = {k for k, _ in selected_ks}
            ok_ks = [k for k in ok_ks if k not in chosen_set]
            if ok_ks:
                selected_ks.append((int(ok_ks[len(ok_ks) // 2]), True))
        else:
            div_k = rec.get("div_pos")
            if div_k is None or div_k >= T_gen or float(margins[div_k].item()) > 0.0:
                # Fallback: pick first failing bifurcation in the trace
                neg_ks = (margins <= 0).nonzero().squeeze(1).tolist()
                if not neg_ks:
                    continue
                div_k = int(neg_ks[0])
            # Include short causal prefix window [max(0, div_k - prefix_window) .. div_k] in chronological order!
            k_start = max(0, int(div_k) - int(prefix_window))
            for kk in range(k_start, int(div_k) + 1):
                selected_ks.append((kk, float(margins[kk].item()) > 0.0))

            # Sample BOTH fragile passing tokens (0.05 < m <= fragile_hi) AND confident ok tokens (m > 2.0)
            # outside the divergence window as standalone safeguard steps!
            frag_cands = [
                int(x) for x in ((margins > 0.05) & (margins <= float(fragile_hi))).nonzero().squeeze(1).tolist()
                if x < k_start or x > int(div_k) + 2
            ]
            if frag_cands and fragile_per_record > 0:
                frag_cands.sort(key=lambda idx_k: float(margins[idx_k].item()))
                extra_ok.extend(frag_cands[:min(1, int(fragile_per_record))])
            ok_candidates = [
                int(x) for x in (margins > 2.0).nonzero().squeeze(1).tolist()
                if (x < k_start or x > int(div_k) + 2) and (x not in extra_ok)
            ]
            if ok_candidates and ok_per_rescue > 0:
                n_conf = max(1, int(ok_per_rescue) - len(extra_ok))
                stride = max(len(ok_candidates) // n_conf, 1)
                extra_ok.extend(ok_candidates[::stride][:n_conf])

        if not selected_ks:
            continue

        # Precompute multi-scale SSM tensor ONLY at the needed positions across all layers
        need_ks = [k for k, _ in selected_ks] + extra_ok
        need_pos = [p_len - 1 + k for k in need_ks]
        max_pos = max(need_pos)

        H_ssm_need = torch.empty(len(need_ks), L, M, d_model, dtype=torch.float16, device=store_device)
        hn_need = torch.empty(len(need_ks), L, dtype=torch.float32, device=store_device)
        with torch.no_grad():
            for li in range(L):
                h_l = layer_h[li][:, :max_pos + 1, :]                     # (1, max_pos+1, D)
                ssm_l, _ = causal_ssm_scan(h_l, ssm_rhos, state=None)     # (1, max_pos+1, M, D)
                pos_t = torch.tensor(need_pos, device=dev, dtype=torch.long)
                H_ssm_need[:, li] = ssm_l[0, pos_t].to(device=store_device, dtype=torch.float16)
                hn_need[:, li] = h_l[0, pos_t].float().norm(dim=-1).to(device=store_device)

        del layer_h

        # 2. Compute exact residual gradients `G_res` for each selected position via truncated causal forward+backward
        def _grad_at_k(k_idx: int) -> torch.Tensor:
            pos = p_len - 1 + k_idx
            inp_sub = inp[:, :pos + 1]
            y_good = int(gen_tgts[k_idx].item())
            y_bad = int(top2.indices[k_idx, 0].item())
            if y_bad == y_good:
                y_bad = int(top2.indices[k_idx, 1].item())

            saved_deltas: Dict[int, torch.Tensor] = {}
            hooks_g = []
            for li in range(L):
                def _make_post(li=li):
                    def _post(mod, args, out):
                        is_tup = isinstance(out, tuple)
                        h_o = out[0] if is_tup else out
                        # Leaf zero delta at layer `li`: exact gradient d(margin)/d(h_l) even when all host params are frozen!
                        delta = torch.zeros_like(h_o, requires_grad=True)
                        saved_deltas[li] = delta
                        h_mod = h_o + delta
                        return (h_mod,) + out[1:] if is_tup else h_mod
                    return _post
                hooks_g.append(model.model.layers[li].register_forward_hook(_make_post()))

            out_lg = model(inp_sub).logits[0, -1].float()
            margin_sc = out_lg[y_good] - out_lg[y_bad]
            margin_sc.backward()
            for hk in hooks_g:
                hk.remove()

            g_mat = torch.empty(L, d_model, dtype=torch.float16, device=store_device)
            for li in range(L):
                g_mat[li] = saved_deltas[li].grad[0, -1].detach().to(device=store_device, dtype=torch.float16)
            model.zero_grad(set_to_none=True)
            del saved_deltas, out_lg, margin_sc
            return g_mat

        # Record main window under one shared `seq_counter` (preserves causal inter-token field!)
        cur_seq_id = seq_counter
        seq_counter += 1
        for loc_i, (k_idx, is_ok) in enumerate(selected_ks):
            g_mat = _grad_at_k(k_idx)
            H_list.append(H_ssm_need[loc_i])
            U_list.append(U_gen[k_idx].detach().to(device=store_device, dtype=torch.float32))
            G_list.append(g_mat)
            m0_list.append(float(margins[k_idx].item()))
            hn_list.append(hn_need[loc_i])
            ok_list.append(bool(is_ok))
            seq_list.append(cur_seq_id)
            meta_list.append(dict(rec_i=rec_i, k=k_idx, is_safeguard=is_safe, is_ok=is_ok))

        # Record extra confident ok steps as independent sequences (tests silence on standalone ok steps!)
        if not is_safe and extra_ok:
            offset = len(selected_ks)
            for j_i, k_idx in enumerate(extra_ok):
                g_mat = _grad_at_k(k_idx)
                H_list.append(H_ssm_need[offset + j_i])
                U_list.append(U_gen[k_idx].detach().to(device=store_device, dtype=torch.float32))
                G_list.append(g_mat)
                m0_list.append(float(margins[k_idx].item()))
                hn_list.append(hn_need[offset + j_i])
                ok_list.append(True)
                seq_list.append(seq_counter)
                seq_counter += 1
                meta_list.append(dict(rec_i=rec_i, k=k_idx, is_safeguard=False, is_ok=True))

        torch.cuda.empty_cache()

    if not H_list:
        raise ValueError("No valid residual steps traced from the supplied records.")

    return dict(
        H_ssm=torch.stack(H_list, dim=0),                             # (S, L, M, d_model) fp16
        U_prop=torch.stack(U_list, dim=0),                            # (S, 3) fp32
        G_res=torch.stack(G_list, dim=0),                             # (S, L, d_model) fp16
        m0=torch.tensor(m0_list, dtype=torch.float32, device=store_device),
        h_norm=torch.stack(hn_list, dim=0),                           # (S, L) fp32
        ok_mask=torch.tensor(ok_list, dtype=torch.bool, device=store_device),
        seq_ids=torch.tensor(seq_list, dtype=torch.long, device=store_device),
        ssm_rhos=tuple(float(r) for r in ssm_rhos),
        meta=meta_list,
    )

"""Controlled calibration of patch granularity (`P_m in {32, 16, 8, 4, 1}` + regrouped `P_m=32`)
on `SmolLM2-135M (tok3_e3)` under Mode-B free generation.

Purpose:
  Decide & document the right spatial unit for `ProceduralColony` before running free neuron/region
  evolution:
    - Does contiguous `P_m=32` suffer from mixing vital & dispensable neurons inside MLP layers?
    - How much fidelity (`sim_self`, `cb_contrast`, `ended`, `rep4`, `gsm_strict`, OOD `openbook`)
      is recovered as `P_m` shrinks from `32 -> 16 -> 8 -> 4 -> 1` across silence doses
      `10%, 20%, 30%, 40%`?
    - How much can be recovered at `P_m=32` by (a) exact 1-time unsupervised MLP neuron regrouping
      (`down_proj` column cosine similarity) or (b) per-neuron 32-wide gating (upper-bounded by `P_m=1`)?

Strict zero-leakage protocol:
  - Neuron saliency `|u * dL/du|` is computed STRICTLY on disjoint `EVO` prompts (`192` Qs).
  - All evaluations run on unseen `HELD_TEST` (`96` Qs: 48 GSM8K, 16 Science, 16 Commonsense,
    16 OpenBookQA 100% OOD) at `max_new=320` in free Mode-B generation.
  - Fair random controls (`rand_p32` and `rand_p1`, 3 seeds each) protect `L0` so they do not
    collapse trivially on layer 0; learned selectors are NEVER given hardcoded `L0` protection.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from colony_world.v3.procedural_colony import ColonyHost
from colony_world.v3.strict_verify import accept
from colony_world.tools.smol_dream_phase1 import (
    SEOS,
    SMOL_DIR,
    _sym_colbert,
    build_panels,
    rep4_rate,
)

OUT_DEFAULT = Path("runs/smol-dream-phase1/patch_calibration")


# ---------------------------------------------------------------------------
# 1. Exact first-order Taylor neuron saliency strictly on EVO (L13/L26 cos + NLL)
# ---------------------------------------------------------------------------

def compute_evo_neuron_saliency(
    host: ColonyHost,
    maps: nn.ModuleList,
    evo_panel: Dict[str, Any],
    *,
    max_seqs: int = 96,
    batch_size: int = 4,
    t_cap: int = 256,
    map_layers: Tuple[int, int] = (13, 27),
) -> torch.Tensor:
    """Compute `(L, H)` mean first-order Taylor saliency `|u * dL/du|` at `mlp.down_proj` input on EVO."""
    dev = host.dev
    L = len(host.layers)
    H = host.m.config.intermediate_size
    sal_sum = torch.zeros(L, H, device=dev, dtype=torch.float64)
    n_used = 0
    Q = min(len(evo_panel["seqs"]), int(max_seqs))

    for s in range(0, Q, batch_size):
        e = min(Q, s + batch_size)
        seqs = [evo_panel["seqs"][i][:t_cap] for i in range(s, e)]
        plens = [min(evo_panel["plens"][i], len(sq) - 2) for i, sq in zip(range(s, e), seqs)]
        B_loc, T_loc = len(seqs), max(map(len, seqs))
        ids = torch.full((B_loc, T_loc), SEOS, dtype=torch.long, device=dev)
        on = torch.zeros(B_loc, T_loc, device=dev, dtype=torch.bool)
        for j, sq in enumerate(seqs):
            ids[j, :len(sq)] = torch.tensor(sq, device=dev)
            on[j, plens[j] - 1:len(sq)] = True

        # Attach differentiable scalar gate tensor `g_ones` of shape `(L, H)` at down_proj input
        # Since `u_mod = u * g_ones`, `dL/dg_ones = sum_{b,t} (u * dL/du)` directly — exact & tiny VRAM!
        gates = torch.ones(L, H, device=dev, dtype=torch.float32, requires_grad=True)
        hooks = []

        def _mk_hook(li: int):
            def _h(_mod, args):
                u = args[0]
                return (u * gates[li].to(u.dtype),)
            return _h

        for li in range(L):
            hooks.append(host.layers[li].mlp.down_proj.register_forward_pre_hook(_mk_hook(li)))

        try:
            x = F.embedding(ids, host.m.model.embed_tokens.weight)
            pos = torch.arange(T_loc, device=dev)[None].expand(B_loc, T_loc)
            cau = torch.tril(torch.ones(T_loc, T_loc, dtype=torch.bool, device=dev))[None, None]
            h14 = h28 = None
            for l in range(L):
                x = host._layer(l, x, pos, cau)
                if l == map_layers[0]:
                    h14 = x
                elif l == map_layers[1]:
                    h28 = x

            # Qwen state alignment loss
            c_terms = []
            for j, gi in enumerate(range(s, e)):
                p_j = plens[j]
                L_j = len(seqs[j])
                at_raw = evo_panel["tok_at"][gi]
                pts = [k for k, a in enumerate(at_raw) if (p_j + a) < L_j]
                if not pts:
                    continue
                pos_idx = torch.tensor([p_j + at_raw[k] for k in pts], device=dev, dtype=torch.long)
                tgt = evo_panel["ref_states"][gi][pts].to(dev, dtype=torch.float32)
                z0 = maps[0](h14[j, pos_idx].float())
                z1 = maps[1](h28[j, pos_idx].float())
                c_terms.append(0.5 * (F.cosine_similarity(z0, tgt[:, 0], dim=-1).mean()
                                      + F.cosine_similarity(z1, tgt[:, 1], dim=-1).mean()))
            cos_t = torch.stack(c_terms).mean() if c_terms else torch.zeros((), device=dev)

            # Answer NLL loss
            h_fin = host._rms(x, host.m.model.norm.weight)
            W_lm = host.m.lm_head.weight
            ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
            n_tok = 0
            for j in range(B_loc):
                p_j = plens[j]
                L_j = len(seqs[j])
                if L_j - p_j < 2:
                    continue
                lg = F.linear(h_fin[j, p_j - 1:L_j - 1], W_lm).float()
                ce_sum = ce_sum + F.cross_entropy(lg, ids[j, p_j:L_j], reduction="sum")
                n_tok += (L_j - p_j)
            nll_t = ce_sum / float(max(1, n_tok))

            loss = (1.0 - cos_t) + 0.50 * nll_t
            loss.backward()
            sal_sum += gates.grad.detach().abs().double() * float(B_loc)
            n_used += B_loc
        finally:
            for h in hooks:
                h.remove()
            del gates

    return (sal_sum / float(max(1, n_used))).float().cpu()


# ---------------------------------------------------------------------------
# 2. Mask builders for arbitrary `P_m`, unsupervised regrouping, and fair random controls
# ---------------------------------------------------------------------------

def build_contiguous_patch_mask(saliency: torch.Tensor, patch_size: int, off_frac: float) -> torch.Tensor:
    """Return `(L, H)` binary off-mask (`1.0 = silenced`) silencing the lowest-saliency contiguous patches."""
    L, H = saliency.shape
    assert H % patch_size == 0
    n_p = H // patch_size
    p_sal = saliency.view(L, n_p, patch_size).mean(dim=-1)  # (L, n_p)
    k_off = int(round(float(off_frac) * L * n_p))
    flat_idx = torch.argsort(p_sal.reshape(-1), stable=True)[:k_off]
    p_off = torch.zeros(L * n_p, dtype=torch.float32)
    p_off[flat_idx] = 1.0
    return p_off.view(L, n_p).repeat_interleave(patch_size, dim=-1)


def compute_unsupervised_wdown_groups(model, patch_size: int = 32) -> torch.Tensor:
    """Unsupervised 1-time exact MLP permutation per layer: group `H` neurons into `H // P_m`
    clusters of size `P_m` by cosine similarity of `mlp.down_proj.weight` columns (zero labels!).
    Returns `(L, H)` index tensor `perm` where `perm[l]` maps group slots -> original neuron ids."""
    L = len(model.model.layers)
    H = model.config.intermediate_size
    n_p = H // patch_size
    perms = torch.empty(L, H, dtype=torch.long)
    for l in range(L):
        W = model.model.layers[l].mlp.down_proj.weight.detach().float().cpu()  # (D, H)
        Wn = F.normalize(W, dim=0)  # (D, H)
        # Order neurons by top principal projection + greedy local nearest-neighbor chunking
        # Fast greedy chunking: pick next unassigned neuron, take its `patch_size - 1` nearest neighbors
        sim = Wn.T @ Wn  # (H, H)
        used = torch.zeros(H, dtype=torch.bool)
        order: List[int] = []
        for _ in range(n_p):
            rem = (~used).nonzero(as_tuple=False).flatten()
            seed_i = int(rem[0].item())
            sc = sim[seed_i].clone()
            sc[used] = -1e9
            grp = torch.topk(sc, k=patch_size, largest=True).indices
            used[grp] = True
            order.extend(grp.tolist())
        perms[l] = torch.tensor(order, dtype=torch.long)
    return perms


def build_regrouped_patch_mask(saliency: torch.Tensor, perms: torch.Tensor, patch_size: int, off_frac: float) -> torch.Tensor:
    """Silence the lowest-saliency `patch_size`-blocks in the permuted (regrouped) neuron order."""
    L, H = saliency.shape
    n_p = H // patch_size
    sal_perm = torch.gather(saliency, 1, perms)  # (L, H) in regrouped order
    p_sal = sal_perm.view(L, n_p, patch_size).mean(dim=-1)
    k_off = int(round(float(off_frac) * L * n_p))
    flat_idx = torch.argsort(p_sal.reshape(-1), stable=True)[:k_off]
    p_off_perm = torch.zeros(L * n_p, dtype=torch.float32)
    p_off_perm[flat_idx] = 1.0
    m_perm = p_off_perm.view(L, n_p).repeat_interleave(patch_size, dim=-1)  # (L, H) in perm space
    m_orig = torch.zeros(L, H, dtype=torch.float32)
    m_orig.scatter_(1, perms, m_perm)
    return m_orig


def build_random_patch_mask_no_l0(L: int, H: int, patch_size: int, off_frac: float, seed: int) -> torch.Tensor:
    """Fair random baseline: silence exact fraction `off_frac` of total patches across layers `1..L-1` (protecting L0)."""
    assert H % patch_size == 0
    n_p = H // patch_size
    k_off = min((L - 1) * n_p, int(round(float(off_frac) * L * n_p)))
    g = torch.Generator().manual_seed(int(seed))
    chosen = torch.randperm((L - 1) * n_p, generator=g)[:k_off]
    p_off = torch.zeros(L, n_p, dtype=torch.float32)
    p_off[1:].reshape(-1)[chosen] = 1.0
    return p_off.repeat_interleave(patch_size, dim=-1)


# ---------------------------------------------------------------------------
# 3. Fast single-batch Mode-B evaluation under an arbitrary `(L, H)` neuron off-mask
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_neuron_mask_mode_b(
    host: ColonyHost,
    maps: nn.ModuleList,
    panel: Dict[str, Any],
    tokenizer: Any,
    *,
    off_mask: Optional[torch.Tensor] = None,
    max_new: int = 320,
    batch_size: int = 96,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Evaluate an arbitrary `(L, H)` neuron silence mask on `panel` in Mode-B greedy free generation."""
    prompts = panel["prompts"]
    refs = panel["ref_states"]
    others = panel["other_idx"]
    golds = panel["golds"]
    domains = panel["domains"]
    Q = len(prompts)
    L_layers = len(host.layers)
    dev, dt = host.dev, host.dt

    hooks = []
    if off_mask is not None:
        keep_m = (1.0 - off_mask.to(dev, dtype=torch.float32).clamp(0.0, 1.0)).to(dt)  # (L, H)

        def _mk_h(li: int):
            km = keep_m[li]
            def _h(_mod, args):
                u = args[0]
                if u.shape[1] == 1:
                    return (u * km,)
                out = u.clone()
                out[:, -1:] = out[:, -1:] * km
                return (out,)
            return _h

        for li in range(L_layers):
            hooks.append(host.layers[li].mlp.down_proj.register_forward_pre_hook(_mk_h(li)))

    sim_self_sum = cb_sum = 0.0
    ended_sum = rep_sum = len_sum = 0.0
    gsm_ok = gsm_n = 0
    by_dom: Dict[str, Dict[str, float]] = {}

    try:
        for s in range(0, Q, batch_size):
            e = min(Q, s + batch_size)
            sub_p = prompts[s:e]
            B = len(sub_p)
            L_p = max(map(len, sub_p))
            ids = torch.full((B, L_p), SEOS, dtype=torch.long, device=dev)
            att = torch.zeros(B, L_p + max_new, dtype=torch.bool, device=dev)
            for i, p in enumerate(sub_p):
                ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
                att[i, L_p - len(p):] = True
            pos = (att.long().cumsum(-1) - 1).clamp_min(0)
            kv = [[torch.zeros(B, host.nk, L_p + max_new, host.hd, device=dev, dtype=dt) for _ in host.layers] for _ in range(2)]
            tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
            mask0 = (tri[None] & att[:, None, :L_p])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)
            proj_states = torch.zeros(B, max_new, 2, 128, device=dev, dtype=torch.float16)

            def fwd_step(tok_in, p_in, a_pos, mk_in, step_i: int, live_idx: torch.Tensor):
                x = F.embedding(tok_in, host.m.model.embed_tokens.weight)
                h_a = h_b = None
                for l in range(L_layers):
                    x = host._layer(l, x, p_in, mk_in, kv, a_pos)
                    if l == map_layers[0]:
                        h_a = x[:, -1]
                    elif l == map_layers[1]:
                        h_b = x[:, -1]
                if step_i < max_new:
                    proj_states[live_idx, step_i, 0] = maps[0](h_a.float()).to(torch.float16)
                    proj_states[live_idx, step_i, 1] = maps[1](h_b.float()).to(torch.float16)
                return host._rms(x[:, -1], host.m.model.norm.weight) @ host.m.lm_head.weight.T

            live = torch.arange(B, device=dev)
            x_tok = fwd_step(ids, pos[:, :L_p], 0, mask0, 0, live).argmax(-1)
            out = torch.full((B, max_new), SEOS, dtype=torch.long, device=dev)
            out[:, 0] = x_tok
            for c_i in range(L_p, L_p + max_new - 1):
                step_i = c_i - L_p + 1
                if (c_i - L_p) % 16 == 0:
                    keep = x_tok != SEOS
                    r = int(keep.sum().item())
                    if r == 0:
                        break
                    if r < 0.8 * len(live):
                        live, x_tok, att, pos = live[keep], x_tok[keep], att[keep], pos[keep]
                        kv = [[z[keep] for z in Z] for Z in kv]
                y_tok = fwd_step(x_tok[:, None], pos[:, c_i:c_i + 1], c_i, att[:, None, None, :c_i + 1], step_i, live).argmax(-1)
                x_tok = torch.where(x_tok == SEOS, x_tok, y_tok)
                out[live, step_i] = x_tok

            out_cpu = out.cpu()
            for loc_i in range(B):
                gi = s + loc_i
                row = out_cpu[loc_i].tolist()
                if SEOS in row:
                    t_i = row.index(SEOS) + 1
                    end_i = True
                else:
                    t_i = max_new
                    end_i = False
                toks_i = row[:t_i]
                g = proj_states[loc_i, :max(1, t_i)].float()
                g0, g1 = F.normalize(g[:, 0], dim=-1), F.normalize(g[:, 1], dim=-1)
                rs = refs[gi].to(dev, dtype=torch.float32)
                ro = refs[others[gi]].to(dev, dtype=torch.float32)
                s0 = _sym_colbert(g0, F.normalize(rs[:, 0], dim=-1))
                s1 = _sym_colbert(g1, F.normalize(rs[:, 1], dim=-1))
                c0 = s0 - _sym_colbert(g0, F.normalize(ro[:, 0], dim=-1))
                c1 = s1 - _sym_colbert(g1, F.normalize(ro[:, 1], dim=-1))
                ss, cb, r4 = 0.5 * (s0 + s1), 0.5 * (c0 + c1), rep4_rate(toks_i)

                sim_self_sum += ss; cb_sum += cb; ended_sum += float(end_i); rep_sum += r4; len_sum += t_i
                dom = domains[gi]
                ds = by_dom.setdefault(dom, dict(n=0, sim=0.0, cb=0.0, end=0.0, rep=0.0))
                ds["n"] += 1; ds["sim"] += ss; ds["cb"] += cb; ds["end"] += float(end_i); ds["rep"] += r4
                if golds[gi] is not None:
                    gsm_n += 1
                    txt = tokenizer.decode(toks_i, skip_special_tokens=True)
                    if accept(txt, str(golds[gi]), "boxed", ended=end_i):
                        gsm_ok += 1
            del proj_states
    finally:
        for h in hooks:
            h.remove()

    eff_off = float(off_mask.float().mean().item()) if off_mask is not None else 0.0
    l0_off = float(off_mask[0].float().mean().item()) if off_mask is not None else 0.0
    dom_out = {
        d: dict(
            n=int(v["n"]),
            sim_self=round(v["sim"] / max(1, v["n"]), 4),
            cb_contrast=round(v["cb"] / max(1, v["n"]), 4),
            ended=round(v["end"] / max(1, v["n"]), 4),
            rep4=round(v["rep"] / max(1, v["n"]), 4),
        )
        for d, v in by_dom.items()
    }
    return dict(
        n=Q,
        eff_off=round(eff_off, 4),
        l0_off=round(l0_off, 4),
        sim_self=round(sim_self_sum / max(1, Q), 5),
        cb_contrast=round(cb_sum / max(1, Q), 5),
        ended=round(ended_sum / max(1, Q), 4),
        rep4=round(rep_sum / max(1, Q), 4),
        mean_len=round(len_sum / max(1, Q), 1),
        gsm_ok=gsm_ok,
        gsm_n=gsm_n,
        by_domain=dom_out,
    )


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--max-evo-sal", type=int, default=96)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== SmolLM2-135M (tok3_e3) Patch-Size Calibration (P_m in {32,16,8,4,1} + regrouped 32) ===", flush=True)
    panels = build_panels(SMOL_DIR, seed=args.seed, n_evo_folds=4)
    tok = AutoTokenizer.from_pretrained(SMOL_DIR / "tok3_e3_model", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(SMOL_DIR / "tok3_e3_model", dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    maps = nn.ModuleList([nn.Linear(576, 128), nn.Linear(576, 128)]).to("cuda")
    maps.load_state_dict(torch.load(SMOL_DIR / "tok3_maps.pt", map_location="cuda", weights_only=False))
    maps.eval()
    for p in maps.parameters():
        p.requires_grad_(False)

    host = ColonyHost(model, concept_layer=28)
    L, H = model.config.num_hidden_layers, model.config.intermediate_size

    ts = time.time()
    saliency = compute_evo_neuron_saliency(host, maps, panels["evo_all"], max_seqs=args.max_evo_sal)
    torch.save(saliency, out_dir / "evo_neuron_saliency.pt")
    layer_sal = saliency.mean(dim=1)
    print(f"[Saliency] Computed on {args.max_evo_sal} EVO seqs in {time.time()-ts:.1f}s | L0={layer_sal[0]:.5f}, L11={layer_sal[11]:.5f}, L29={layer_sal[29]:.5f}, med={layer_sal.median():.5f}", flush=True)

    tg = time.time()
    perms_unsup = compute_unsupervised_wdown_groups(model, patch_size=32)
    print(f"[Regroup] Unsupervised W_down cosine grouping (P_m=32) computed in {time.time()-tg:.1f}s", flush=True)

    # Baseline 0%
    base = evaluate_neuron_mask_mode_b(host, maps, panels["test"], tok, off_mask=None, max_new=args.max_new)
    print(f"\n[0% BASE] sim={base['sim_self']:.4f} cb={base['cb_contrast']:+.4f} end={base['ended']:.2f} rep={base['rep4']:.3f} gsm={base['gsm_ok']}/{base['gsm_n']} OOD_ob_end={base['by_domain']['openbook']['ended']:.2f}", flush=True)

    results: Dict[str, Any] = dict(base=base, doses={})
    doses = (0.10, 0.20, 0.30, 0.40)

    for frac in doses:
        fkey = f"{int(round(100 * frac))}%"
        dres: Dict[str, Any] = {}
        print(f"\n--- Dose: {fkey} neurons silenced ---", flush=True)

        # Learned contiguous patch sizes: 32, 16, 8, 4, 1
        for pm in (32, 16, 8, 4, 1):
            mask = build_contiguous_patch_mask(saliency, pm, frac)
            m = evaluate_neuron_mask_mode_b(host, maps, panels["test"], tok, off_mask=mask, max_new=args.max_new)
            dres[f"learned_p{pm}"] = m
            print(
                f"  learned_p{pm:<2d}        | sim={m['sim_self']:.4f} cb={m['cb_contrast']:+.4f} end={m['ended']:.2f} "
                f"rep={m['rep4']:.3f} gsm={m['gsm_ok']}/{m['gsm_n']} L0={m['l0_off']:.2f} ob_end={m['by_domain']['openbook']['ended']:.2f}",
                flush=True,
            )

        # Learned P_m=32 after 1-time unsupervised W_down regrouping
        mask_ru = build_regrouped_patch_mask(saliency, perms_unsup, 32, frac)
        m_ru = evaluate_neuron_mask_mode_b(host, maps, panels["test"], tok, off_mask=mask_ru, max_new=args.max_new)
        dres["learned_p32_regroup_unsup"] = m_ru
        print(
            f"  p32_regroup_unsup  | sim={m_ru['sim_self']:.4f} cb={m_ru['cb_contrast']:+.4f} end={m_ru['ended']:.2f} "
            f"rep={m_ru['rep4']:.3f} gsm={m_ru['gsm_ok']}/{m_ru['gsm_n']} L0={m_ru['l0_off']:.2f} ob_end={m_ru['by_domain']['openbook']['ended']:.2f}",
            flush=True,
        )

        # Fair random controls (no L0, 3 seeds each): rand_p32 and rand_p1
        for pm in (32, 1):
            runs = []
            for rs in (701, 702, 703):
                rm = build_random_patch_mask_no_l0(L, H, pm, frac, seed=rs + int(100 * frac))
                runs.append(evaluate_neuron_mask_mode_b(host, maps, panels["test"], tok, off_mask=rm, max_new=args.max_new))
            avg = dict(
                sim_self=round(sum(x["sim_self"] for x in runs) / 3, 5),
                cb_contrast=round(sum(x["cb_contrast"] for x in runs) / 3, 5),
                ended=round(sum(x["ended"] for x in runs) / 3, 4),
                rep4=round(sum(x["rep4"] for x in runs) / 3, 4),
                gsm_ok=round(sum(x["gsm_ok"] for x in runs) / 3, 2),
                gsm_n=runs[0]["gsm_n"],
                ob_end=round(sum(x["by_domain"]["openbook"]["ended"] for x in runs) / 3, 4),
                seeds=runs,
            )
            dres[f"rand_noL0_p{pm}"] = avg
            print(
                f"  rand_noL0_p{pm:<2d} (3s) | sim={avg['sim_self']:.4f} cb={avg['cb_contrast']:+.4f} end={avg['ended']:.2f} "
                f"rep={avg['rep4']:.3f} gsm={avg['gsm_ok']:.1f}/{avg['gsm_n']} L0=0.00 ob_end={avg['ob_end']:.2f}",
                flush=True,
            )

        results["doses"][fkey] = dres

    results["total_seconds"] = round(time.time() - t0, 1)
    (out_dir / "calibration_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'calibration_results.json'} in {results['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

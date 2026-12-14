"""Versioned compact `.colony` bundle format (`manifest.json` + `weights.safetensors`).

Folds species/code/evolution buffers into a static per-agent deployable representation (~300-900 KB),
completely decoupling inference from `ColonyNet` training internals.
"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence

import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

BUNDLE_SCHEMA_VERSION = 1
ARCH_V2_SPARSE_MLP_BUS = "v2_sparse_mlp_bus"
ARCH_V2_SPARSE_VECTOR = "v2_sparse_vector"
ARCH_V3_SSM_GRAPH = "v3_ssm_graph"

SERVING_MODE_EFFICIENCY = "efficiency"
SERVING_MODE_CAPABILITY = "capability"
VALID_SERVING_MODES = (SERVING_MODE_EFFICIENCY, SERVING_MODE_CAPABILITY)


def normalize_serving_mode(mode: Optional[str]) -> Optional[str]:
    """Validate and normalize an optional serving mode ('efficiency' | 'capability')."""
    if mode is None:
        return None
    m = str(mode).strip().lower()
    if not m or m == "auto":
        return None
    if m not in VALID_SERVING_MODES:
        raise ValueError(f"Unsupported serving_mode={mode!r}; expected one of {VALID_SERVING_MODES}.")
    return m


def infer_serving_mode(manifest: Dict[str, Any]) -> str:
    """Resolve explicit `serving_mode` from manifest, or infer safely for legacy bundles."""
    explicit = manifest.get("serving_mode")
    if explicit is not None:
        norm = normalize_serving_mode(explicit)
        if norm is not None:
            return norm
    return SERVING_MODE_EFFICIENCY if manifest.get("arch") == ARCH_V2_SPARSE_VECTOR else SERVING_MODE_CAPABILITY


def strip_format_instructions(text: str) -> str:
    """Remove benchmark prompt wrappers/instructions so routing captures the TASK, never the prompt template."""
    s = re.sub(r"^\s*(Problem|Question)\s*:\s*", "", str(text), flags=re.IGNORECASE)
    s = re.sub(r"Show your calculations\.?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"Please reason step by step\b.*?$", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"Be concise\b.*?$", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"Think briefly\b.*?$", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"Answer with the number only\.?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"End with ['\"]?Answer:.*?$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n\s*[A-E]\)\s.*$", "", s, flags=re.DOTALL)
    return re.sub(r"\s+", " ", s).strip()


def _compute_host_signature(L: int, H: int, d_model: int, base_model_id: str = "") -> str:
    return f"L{L}_H{H}_D{d_model}" + (f"_{Path(base_model_id).name}" if base_model_id else "")


def export_colony_bundle(
    out_dir: Path,
    colony_id: str,
    *,
    checkpoint_path: Optional[Path] = None,
    colony=None,
    world_j: Optional[int] = None,
    mu_x: Optional[torch.Tensor] = None,
    sd_x: Optional[torch.Tensor] = None,
    pca_bases: Optional[List[Dict[str, torch.Tensor]]] = None,
    f_scale: Optional[float] = None,
    beta: float = 0.04,
    base_model_id: str = "qwen05",
    domain_tags: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    routing_signature: Optional[Dict[str, Any]] = None,
    serving_mode: str = SERVING_MODE_CAPABILITY,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Export a champion world from either a `round*_champion.pt` checkpoint or live `ColonyNet` into `.colony`.

    Strips W parallel worlds, dead slots, species tables, and non-occupied normalization entries (50x smaller!).
    """
    from colony_world.colony_net import ColonyNet

    if checkpoint_path is not None:
        ck = torch.load(checkpoint_path, map_location="cpu")
        if "colony_state" in ck:
            colony = ColonyNet.from_state_dict(ck["colony_state"], device="cpu")
            world_j = int(ck["world_j"]) if world_j is None else int(world_j)
            f_scale = float(ck.get("f_scale", 1.0)) if f_scale is None else float(f_scale)
            mu_x = ck["mu_x"] if mu_x is None else mu_x
            sd_x = ck["sd_x"] if sd_x is None else sd_x
            pca_bases = ck.get("pca_bases") if pca_bases is None else pca_bases
            if domain_tags is None and ck.get("benchmark"):
                domain_tags = [str(ck["benchmark"])]
        else:
            # Direct `colony.pt` state dict (requires mu_x/sd_x/world_j passed in)
            colony = ColonyNet.from_state_dict(ck, device="cpu")

    if colony is None or world_j is None or mu_x is None or sd_x is None:
        raise ValueError("Must supply either a `round*_champion.pt` checkpoint_path or (colony, world_j, mu_x, sd_x).")

    dev = colony.dev
    L, H, C = int(colony.L), int(colony.H), int(colony.C)
    f_sc = float(1.0 if f_scale is None else f_scale)
    mu_lh = mu_x.float().to(dev).view(L, H)
    sd_lh = sd_x.float().to(dev).view(L, H).clamp_min(1e-6)
    Kg = int(colony.Kg) if (pca_bases is not None and colony.Kg > 0) else 0
    d_model = int(pca_bases[0]["mu"].shape[0]) if (Kg > 0 and pca_bases) else 0

    s = slice(world_j * colony.N, (world_j + 1) * colony.N)
    al = colony.alive[s]
    idx = torch.arange(world_j * colony.N, (world_j + 1) * colony.N, device=dev)[al]
    n_alive = int(len(idx))
    if n_alive == 0:
        raise ValueError(f"World {world_j} has 0 living agents; cannot export empty colony.")

    nd = colony.node[idx]
    lay = nd // H
    neu = nd % H

    # Fold species map + code + static internal state ONCE at export time!
    We = colony._effective_weights(colony.spc[idx], colony.code[idx])  # (n, p_out, p_in)
    f_stat = torch.stack([
        torch.ones(n_alive, device=dev),
        colony.E[idx] / colony.cfg.threshold,
        colony.age[idx] / 50.0,
        lay.float() / float(L),
    ], dim=1)
    o_stat = torch.einsum("nop,np->no", We[:, :, :4], f_stat)
    wx = We[:, :, 4]
    wz = We[:, :, 5:5 + Kg] if Kg > 0 else None

    # Sort agents strictly by (layer, neuron) into CSR layout for cache-friendly runtime slicing
    sort_key = lay * H + neu
    order = torch.argsort(sort_key)
    lay_s = lay[order]
    neu_s = neu[order]
    o_s = o_stat[order]
    wx_s = wx[order]
    wz_s = wz[order] if wz is not None else None

    layer_ptr = torch.zeros(L + 1, dtype=torch.int32)
    counts = torch.bincount(lay_s.cpu(), minlength=L)
    layer_ptr[1:] = counts.cumsum(0).to(torch.int32)

    alpha = torch.tanh(o_s[:, 0])
    p_emit = torch.sigmoid(o_s[:, 2])
    if colony.cfg.diagnostic_split >= 0:
        alpha = torch.where(lay_s < colony.cfg.diagnostic_split, torch.zeros_like(alpha), alpha)
        p_emit = torch.where(lay_s >= colony.cfg.diagnostic_split, torch.zeros_like(p_emit), p_emit)

    mu_sparse = mu_lh[lay_s, neu_s]
    sd_sparse = sd_lh[lay_s, neu_s]
    pre_global = 1.0 / math.sqrt(max(n_alive / float(L), 1.0))

    tensors: Dict[str, torch.Tensor] = {
        "layer_ptr": layer_ptr.contiguous(),
        "neu": neu_s.to(torch.int32).cpu().contiguous(),
        "mu_x_sparse": mu_sparse.to(dtype).cpu().contiguous(),
        "sd_x_sparse": sd_sparse.to(dtype).cpu().contiguous(),
        "alpha": alpha.to(dtype).cpu().contiguous(),
        "gamma0": (o_s[:, 1] + colony.cfg.gate_bias).to(dtype).cpu().contiguous(),
        "wx_g": wx_s[:, 1].to(dtype).cpu().contiguous(),
        "p_emit": p_emit.to(dtype).cpu().contiguous(),
        "u_read": o_s[:, 4:4 + C].to(dtype).cpu().contiguous(),
        "e0": o_s[:, 4 + C:4 + 2 * C].to(dtype).cpu().contiguous(),
        "wx_e": wx_s[:, 4 + C:4 + 2 * C].to(dtype).cpu().contiguous(),
        "relay": torch.tanh(o_s[:, 4 + 2 * C:4 + 3 * C]).to(dtype).cpu().contiguous(),
    }
    if Kg > 0 and wz_s is not None and pca_bases is not None:
        tensors["wz_g"] = wz_s[:, 1].to(dtype).cpu().contiguous()
        tensors["wz_e"] = wz_s[:, 4 + C:4 + 2 * C].to(dtype).cpu().contiguous()
        tensors["pca_mu"] = torch.stack([b["mu"].float().cpu() for b in pca_bases]).to(dtype).contiguous()
        tensors["pca_B"] = torch.stack([b["B"].float().cpu() for b in pca_bases]).to(dtype).contiguous()
        tensors["pca_sd"] = torch.stack([b["sd"].float().clamp_min(1e-6).cpu() for b in pca_bases]).to(dtype).contiguous()

    routing_meta: Optional[Dict[str, Any]] = None
    if routing_signature is not None and "proto" in routing_signature:
        tensors["routing_proto"] = routing_signature["proto"].detach().float().to(dtype).cpu().contiguous()
        routing_meta = dict(
            encoder=str(routing_signature.get("encoder", "host_mid_layer")),
            layer=int(routing_signature.get("layer", L // 2)),
            sim_mean=float(routing_signature.get("sim_mean", 0.70)),
            sim_p10=float(routing_signature.get("sim_p10", 0.45)),
            neu_p95=float(routing_signature.get("neu_p95", 0.30)),
            ood_floor=float(routing_signature.get("ood_floor", 0.36)),
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_file = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_file))
    size_bytes = weights_file.stat().st_size

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "arch": ARCH_V2_SPARSE_MLP_BUS,
        "serving_mode": normalize_serving_mode(serving_mode) or SERVING_MODE_CAPABILITY,
        "colony_id": str(colony_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model_id": str(base_model_id),
        "host_signature": _compute_host_signature(L, H, d_model, base_model_id),
        "L": L,
        "H": H,
        "d_model": d_model,
        "n_alive": n_alive,
        "bus_dim": C,
        "pca_dim": Kg,
        "beta": float(beta),
        "default_f_scale": f_sc,
        "pre_global": float(pre_global),
        "layer_cap": float(colony.cfg.layer_cap),
        "n_hops": int(colony.cfg.n_hops),
        "step_decay": float(colony.cfg.step_decay),
        "top_down": bool(getattr(colony.cfg, "top_down", False)),
        "channel_mode": str(colony.cfg.channel_mode),
        "weights_dtype": str(dtype).split(".")[-1],
        "weights_bytes": int(size_bytes),
        "domain_tags": list(domain_tags or []),
        "metrics": dict(metrics or {}),
        "routing": routing_meta,
    }
    with open(out_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path


def export_vector_bundle(
    out_dir: Path,
    colony_id: str,
    *,
    union: Sequence[Optional[torch.Tensor]],
    constant: Sequence[Optional[torch.Tensor]],
    L: int,
    H: int,
    d_model: int = 0,
    beta: float = 0.04,
    f_scale: float = 1.0,
    layer_doses: Optional[Sequence[float]] = None,
    base_model_id: str = "qwen15",
    domain_tags: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    routing_signature: Optional[Dict[str, Any]] = None,
    serving_mode: str = SERVING_MODE_EFFICIENCY,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Export a sparse constant direction vector (or multi-seed vector soup) into a <40 KB `.colony` bundle.

    Stores CSR `(layer_ptr, neu, vec)` + optional per-layer `layer_doses` `(L,)` + optional embedded
    `routing_proto` for zero-friction System 1 auto-routing in vLLM (`arch = "v2_sparse_vector"`).
    """
    L_i, H_i = int(L), int(H)
    if len(union) != L_i or len(constant) != L_i:
        raise ValueError(f"Expected union/constant of length L={L_i}, got {len(union)} / {len(constant)}")

    layer_ptr = torch.zeros(L_i + 1, dtype=torch.int32)
    neu_parts: List[torch.Tensor] = []
    vec_parts: List[torch.Tensor] = []
    for li in range(L_i):
        u_l, v_l = union[li], constant[li]
        if u_l is None or v_l is None or u_l.numel() == 0:
            layer_ptr[li + 1] = layer_ptr[li]
            continue
        u_t = u_l.detach().to(torch.int64).cpu().reshape(-1)
        v_t = v_l.detach().float().cpu().reshape(-1)
        if u_t.numel() != v_t.numel():
            raise ValueError(f"Layer {li}: union ({u_t.numel()}) != constant ({v_t.numel()})")
        order = torch.argsort(u_t)
        u_s = u_t[order]
        v_s = v_t[order]
        neu_parts.append(u_s.to(torch.int32))
        vec_parts.append(v_s)
        layer_ptr[li + 1] = layer_ptr[li] + int(u_s.numel())

    n_entries = int(layer_ptr[-1].item())
    if n_entries == 0:
        raise ValueError("Cannot export empty vector bundle (0 non-empty entries across all layers).")

    tensors: Dict[str, torch.Tensor] = {
        "layer_ptr": layer_ptr.contiguous(),
        "neu": torch.cat(neu_parts).contiguous(),
        "vec": torch.cat(vec_parts).to(dtype).contiguous(),
    }
    has_ld = layer_doses is not None
    if has_ld:
        ld_t = torch.tensor([float(x) for x in layer_doses], dtype=torch.float32)
        if ld_t.numel() != L_i:
            raise ValueError(f"layer_doses length ({ld_t.numel()}) != L ({L_i})")
        tensors["layer_doses"] = ld_t.contiguous()

    routing_meta: Optional[Dict[str, Any]] = None
    if routing_signature is not None and "proto" in routing_signature:
        tensors["routing_proto"] = routing_signature["proto"].detach().float().to(dtype).cpu().contiguous()
        routing_meta = dict(
            encoder=str(routing_signature.get("encoder", "host_mid_layer")),
            layer=int(routing_signature.get("layer", L_i // 2)),
            sim_mean=float(routing_signature.get("sim_mean", 0.70)),
            sim_p10=float(routing_signature.get("sim_p10", 0.45)),
            neu_p95=float(routing_signature.get("neu_p95", 0.30)),
            ood_floor=float(routing_signature.get("ood_floor", 0.36)),
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_file = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_file))
    size_bytes = weights_file.stat().st_size

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "arch": ARCH_V2_SPARSE_VECTOR,
        "serving_mode": normalize_serving_mode(serving_mode) or SERVING_MODE_EFFICIENCY,
        "colony_id": str(colony_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model_id": str(base_model_id),
        "host_signature": _compute_host_signature(L_i, H_i, int(d_model), base_model_id),
        "L": L_i,
        "H": H_i,
        "d_model": int(d_model),
        "n_alive": n_entries,
        "bus_dim": 0,
        "pca_dim": 0,
        "beta": float(beta),
        "default_f_scale": float(f_scale),
        "has_layer_doses": bool(has_ld),
        "layer_doses": [float(x) for x in layer_doses] if has_ld else None,
        "weights_dtype": str(dtype).split(".")[-1],
        "weights_bytes": int(size_bytes),
        "domain_tags": list(domain_tags or []),
        "metrics": dict(metrics or {}),
        "routing": routing_meta,
    }
    with open(out_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path


def export_v3_bundle(
    out_dir: Path,
    colony_id: str,
    *,
    L: int,
    H: int,
    d_model: int,
    layer: torch.Tensor,
    res_patch: torch.Tensor,
    mlp_patch: torch.Tensor,
    w_ssm: torch.Tensor,
    w_sense: torch.Tensor,
    b_sense: torch.Tensor,
    w_comm: torch.Tensor,
    b_comm: torch.Tensor,
    w_act: torch.Tensor,
    b_act: torch.Tensor,
    write_dict: torch.Tensor,
    res_patch_size: int = 32,
    mlp_patch_size: int = 32,
    ssm_rhos: Sequence[float] = (0.0, 0.5, 0.85, 0.96),
    key_dim: int = 8,
    msg_dim: int = 16,
    write_rank: int = 4,
    comm_decay: float = 0.70,
    comm_mode: str = "live",
    use_ssm: bool = True,
    gate_bias: float = -1.5,
    beta: float = 0.04,
    layer_cap: float = 1.0,
    f_scale: float = 1.0,
    base_model_id: str = "qwen15",
    domain_tags: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    routing_signature: Optional[Dict[str, Any]] = None,
    serving_mode: str = SERVING_MODE_CAPABILITY,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Export a Mode 2 `v3_ssm_graph` living colony into a compact `.colony` bundle for native vLLM serving.

    Individuals read the host residual stream via a multi-scale causal SSM state bank (`on_layer_pre`)
    plus their local MLP neighborhood, communicate through a bi-directional Key-Query associative field
    (early->late intra-token AND late->early inter-token via `comm_decay`), and actuate sparsely on
    `mlp.down_proj` (`on_mlp_down_proj_pre`).
    """
    L_i, H_i, D_i = int(L), int(H), int(d_model)
    lay = layer.detach().to(torch.int64).cpu().reshape(-1)
    rpat = res_patch.detach().to(torch.int64).cpu().reshape(-1)
    mpat = mlp_patch.detach().to(torch.int64).cpu().reshape(-1)
    n_alive = int(lay.numel())
    if n_alive == 0:
        raise ValueError("Cannot export empty v3_ssm_graph bundle (0 living individuals).")

    # Sort strictly by (layer, mlp_patch, res_patch) into CSR layout per layer
    order = torch.argsort(lay * (H_i + 1) + mpat)
    lay_s = lay[order]
    rpat_s = rpat[order]
    mpat_s = mpat[order]

    layer_ptr = torch.zeros(L_i + 1, dtype=torch.int32)
    counts = torch.bincount(lay_s, minlength=L_i)
    layer_ptr[1:] = counts.cumsum(0).to(torch.int32)

    tensors: Dict[str, torch.Tensor] = {
        "layer_ptr": layer_ptr.contiguous(),
        "res_patch": rpat_s.to(torch.int32).contiguous(),
        "mlp_patch": mpat_s.to(torch.int32).contiguous(),
        "w_ssm": w_ssm.detach().cpu()[order].to(dtype).contiguous(),
        "w_sense": w_sense.detach().cpu()[order].to(dtype).contiguous(),
        "b_sense": b_sense.detach().cpu()[order].to(dtype).contiguous(),
        "w_comm": w_comm.detach().cpu()[order].to(dtype).contiguous(),
        "b_comm": b_comm.detach().cpu()[order].to(dtype).contiguous(),
        "w_act": w_act.detach().cpu()[order].to(dtype).contiguous(),
        "b_act": b_act.detach().cpu()[order].to(dtype).contiguous(),
        "write_dict": write_dict.detach().cpu()[order].to(dtype).contiguous(),
    }

    routing_meta: Optional[Dict[str, Any]] = None
    if routing_signature is not None and "proto" in routing_signature:
        tensors["routing_proto"] = routing_signature["proto"].detach().float().to(dtype).cpu().contiguous()
        routing_meta = dict(
            encoder=str(routing_signature.get("encoder", "host_mid_layer")),
            layer=int(routing_signature.get("layer", L_i // 2)),
            sim_mean=float(routing_signature.get("sim_mean", 0.70)),
            sim_p10=float(routing_signature.get("sim_p10", 0.45)),
            neu_p95=float(routing_signature.get("neu_p95", 0.30)),
            ood_floor=float(routing_signature.get("ood_floor", 0.36)),
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_file = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_file))
    size_bytes = weights_file.stat().st_size

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "arch": ARCH_V3_SSM_GRAPH,
        "serving_mode": normalize_serving_mode(serving_mode) or SERVING_MODE_CAPABILITY,
        "colony_id": str(colony_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model_id": str(base_model_id),
        "host_signature": _compute_host_signature(L_i, H_i, D_i, base_model_id),
        "L": L_i,
        "H": H_i,
        "d_model": D_i,
        "n_alive": n_alive,
        "res_patch_size": int(res_patch_size),
        "mlp_patch_size": int(mlp_patch_size),
        "ssm_rhos": [float(r) for r in ssm_rhos],
        "key_dim": int(key_dim),
        "msg_dim": int(msg_dim),
        "write_rank": int(write_rank),
        "comm_decay": float(comm_decay),
        "comm_mode": str(comm_mode),
        "use_ssm": bool(use_ssm),
        "gate_bias": float(gate_bias),
        "beta": float(beta),
        "layer_cap": float(layer_cap),
        "default_f_scale": float(f_scale),
        "top_down": bool(float(comm_decay) > 0.0),
        "weights_dtype": str(dtype).split(".")[-1],
        "weights_bytes": int(size_bytes),
        "domain_tags": list(domain_tags or []),
        "metrics": dict(metrics or {}),
        "routing": routing_meta,
    }
    with open(out_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path


def load_colony_manifest(bundle_dir: Path) -> Dict[str, Any]:
    p = Path(bundle_dir) / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing colony manifest: {p}")
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    if int(m.get("schema_version", 0)) > BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema_version={m.get('schema_version')} (max supported={BUNDLE_SCHEMA_VERSION})"
        )
    m["serving_mode"] = infer_serving_mode(m)
    return m


def load_colony_tensors(bundle_dir: Path, device="cpu") -> Dict[str, torch.Tensor]:
    p = Path(bundle_dir) / "weights.safetensors"
    if not p.exists():
        raise FileNotFoundError(f"Missing colony weights: {p}")
    return st_load_file(str(p), device=str(device))


def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="Export or inspect compact `.colony` serving bundles")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export", help="Export a `round*_champion.pt` checkpoint into a `.colony` bundle")
    pe.add_argument("checkpoint", type=Path)
    pe.add_argument("out_dir", type=Path)
    pe.add_argument("--colony-id", required=True)
    pe.add_argument("--base-model", default="qwen05")
    pe.add_argument("--beta", type=float, default=0.04)
    pe.add_argument("--f-scale", type=float, default=None)
    pe.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    pe.add_argument("--tag", action="append", default=[])

    pi = sub.add_parser("inspect", help="Inspect an existing `.colony` bundle manifest & tensor shapes")
    pi.add_argument("bundle_dir", type=Path)

    a = ap.parse_args()
    if a.cmd == "export":
        dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[a.dtype]
        out = export_colony_bundle(
            a.out_dir,
            a.colony_id,
            checkpoint_path=a.checkpoint,
            beta=a.beta,
            f_scale=a.f_scale,
            base_model_id=a.base_model,
            domain_tags=a.tag or None,
            dtype=dt,
        )
        m = load_colony_manifest(out)
        print(
            f"Exported {m['colony_id']} -> {out} | arch={m['arch']} | host={m['host_signature']} "
            f"| alive={m['n_alive']} | top_down={m['top_down']} | size={m['weights_bytes'] / 1024:.1f} KB"
        )
    elif a.cmd == "inspect":
        m = load_colony_manifest(a.bundle_dir)
        ts = load_colony_tensors(a.bundle_dir)
        print(json.dumps(m, indent=2))
        print("Tensors:", {k: (list(v.shape), str(v.dtype)) for k, v in ts.items()})


if __name__ == "__main__":
    _cli()

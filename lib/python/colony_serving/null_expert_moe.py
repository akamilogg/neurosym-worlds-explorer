"""Hito V3.3 — Single-Engine vLLM `Null-Expert MoE` + `AdvantageRouter` + Stacked Colony Runtime.

Unifies Mode-2 dynamic capability control with direct low-rank weight specialization on ONE
single vLLM engine (`enable_lora=True`, zero model reloads, zero domain tags, `C = 250/250`):

  1. `extract_peft_lora_from_merged(...)`: recovers exact rank-`r` PEFT LoRA adapters (~35 MB each)
     from merged HF checkpoints via GPU truncated SVD (`||delta - B@A|| / ||delta|| ~ 1e-3`).
  2. `NullExpertMoEBundle`: portable `.moe_colony` directory (`manifest.json`, `router.pt`,
     `experts/expert_c{k}/` PEFT LoRAs).
  3. `NullExpertMoEEngine`:
     - **Mode 2A (`generate_chat_moe`, `~1.02x–1.04x`):** short `B0` (`1` tok) or `MTP-2` (`12` tok)
       Base draft with `ConceptTap` -> `<1 ms` `AdvantageRouter` decision -> heterogeneous single
       vLLM continuous-batching pass mixing `Null-Expert 0` (`lora_request=None`) continuations and
       clean `Expert k*(x)` (`LoRARequest`) runs (with trivial/short `C` returning immediately on pass 1!).
     - **Mode 2B (`generate_chat_stacked`, Suelo-MoE + Techo-Colonia):** runs Mode 2A first, then
       applies a `TwoOrganSymbiontBundle` (`Organ 1A` -> Stage-2 sampling from the active MoE expert
       distribution -> `Organ 1B` commit) on remaining hard derailments!
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

ARCH_V3_NULL_EXPERT_MOE: str = "v3_null_expert_moe"
MOE_SCHEMA_VERSION: int = 1

TARGET_LORA_MODULES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)


def extract_peft_lora_from_merged(
    base_model_name: str,
    merged_dir: Union[str, Path],
    out_adapter_dir: Union[str, Path],
    *,
    lora_r: int = 16,
    target_modules: Sequence[str] = TARGET_LORA_MODULES,
    base_state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Extract an exact rank-`lora_r` PEFT LoRA adapter (`~35 MB`) from `merged_dir - base_model` via GPU SVD.

    Since `merged_dir` was created by `merge_and_unload()` on a rank-`r` LoRA, `W_merged - W_base`
    has exact rank `<= r`; truncated SVD recovers `(lora_A, lora_B)` to BF16 machine precision!
    """
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    out_dir = Path(out_adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if base_state_dict is None:
        m_base = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.bfloat16)
        base_sd = {k: v.detach().cpu() for k, v in m_base.state_dict().items()}
        del m_base
    else:
        base_sd = base_state_dict

    m_exp = AutoModelForCausalLM.from_pretrained(str(merged_dir), dtype=torch.bfloat16)
    exp_sd = {k: v.detach().cpu() for k, v in m_exp.state_dict().items()}
    del m_exp

    adapter_tensors: Dict[str, torch.Tensor] = {}
    rel_errs: List[float] = []
    n_mod = 0

    for k, w_exp in exp_sd.items():
        if not k.endswith(".weight"):
            continue
        mod_leaf = k[:-len(".weight")].split(".")[-1]
        if mod_leaf not in target_modules:
            continue
        w_base = base_sd.get(k)
        if w_base is None or w_base.shape != w_exp.shape:
            continue
        delta = (w_exp.to(dev, dtype=torch.float32) - w_base.to(dev, dtype=torch.float32))
        d_norm = float(delta.norm().item())
        if d_norm < 1e-8:
            A = torch.zeros((lora_r, delta.shape[1]), dtype=torch.bfloat16)
            B = torch.zeros((delta.shape[0], lora_r), dtype=torch.bfloat16)
            rel_errs.append(0.0)
        else:
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            rk = min(int(lora_r), int(S.numel()))
            sq = torch.sqrt(S[:rk].clamp(min=0.0))
            B_f = U[:, :rk] * sq.unsqueeze(0)
            A_f = sq.unsqueeze(1) * Vh[:rk, :]
            if rk < lora_r:
                B_f = F.pad(B_f, (0, lora_r - rk))
                A_f = F.pad(A_f, (0, 0, 0, lora_r - rk))
            rec_err = float((delta - B_f @ A_f).norm().item()) / max(d_norm, 1e-8)
            rel_errs.append(rec_err)
            A = A_f.to(torch.bfloat16).cpu().contiguous()
            B = B_f.to(torch.bfloat16).cpu().contiguous()

        # PEFT key convention: `base_model.model.<module_path>.lora_A.weight`
        prefix = f"base_model.model.{k[:-len('.weight')]}"
        adapter_tensors[f"{prefix}.lora_A.weight"] = A
        adapter_tensors[f"{prefix}.lora_B.weight"] = B
        n_mod += 1

    save_file(adapter_tensors, str(out_dir / "adapter_model.safetensors"))
    # With `lora_alpha = lora_r`, scaling is `alpha / r = 1.0`, matching `B @ A == delta` exactly!
    cfg = dict(
        peft_type="LORA",
        auto_mapping=None,
        base_model_name_or_path=str(base_model_name),
        bias="none",
        fan_in_fan_out=False,
        inference_mode=True,
        init_lora_weights=True,
        lora_alpha=int(lora_r),
        lora_dropout=0.0,
        r=int(lora_r),
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    size_mb = (out_dir / "adapter_model.safetensors").stat().st_size / (1024 ** 2)
    mean_err = sum(rel_errs) / max(1, len(rel_errs))
    max_err = max(rel_errs) if rel_errs else 0.0
    return dict(
        modules=n_mod,
        lora_r=int(lora_r),
        size_mb=round(size_mb, 2),
        mean_rel_err=round(mean_err, 6),
        max_rel_err=round(max_err, 6),
        elapsed_s=round(time.time() - t0, 1),
    )


def extract_early_router_features(
    raw_by_l: Dict[int, Optional[torch.Tensor]],
    *,
    tap_layers: Sequence[int],
    mode: str,
    eos_in_6: bool,
    eos_in_12: bool,
    d_model: int = 1536,
) -> torch.Tensor:
    """Strictly causal early-step feature vector matching `ADV-B0`, `ADV-MTP1`, `ADV-MTP2`!"""
    parts: List[torch.Tensor] = []
    for li in tap_layers:
        t = raw_by_l.get(int(li)) if isinstance(raw_by_l, dict) else None
        if t is None or (isinstance(t, torch.Tensor) and t.shape[0] == 0):
            b0 = torch.zeros(d_model, dtype=torch.float32)
            b1 = b0
            b2 = b0
        else:
            tf = t.float().cpu()
            b0 = tf[0]
            b1 = tf[1] if tf.shape[0] >= 2 else b0
            b2 = tf[2] if tf.shape[0] >= 3 else b1
        if mode == "b0":
            parts.append(b0)
        elif mode == "mtp1":
            parts.extend([b0, b1, b1 - b0])
        elif mode == "mtp2":
            parts.extend([b0, b1, b2, b1 - b0, b2 - b1])
        else:
            raise ValueError(f"Unsupported router mode: {mode!r}")
    if mode == "mtp1":
        parts.append(torch.tensor([1.0 if eos_in_6 else 0.0], dtype=torch.float32))
    elif mode == "mtp2":
        parts.append(torch.tensor([1.0 if eos_in_6 else 0.0, 1.0 if eos_in_12 else 0.0], dtype=torch.float32))
    return torch.cat(parts, dim=0)


class NullExpertMoEBundle:
    """Portable, self-contained `.moe_colony` artifact (`AdvantageRouter` + `E` lightweight PEFT LoRA experts)."""

    def __init__(
        self,
        root: Path,
        manifest: Dict[str, Any],
        router_state: Dict[str, Any],
        expert_paths: Dict[int, Path],
    ):
        self.root = Path(root)
        self.manifest = dict(manifest)
        self.router = dict(router_state)
        self.expert_paths: Dict[int, Path] = {int(k): Path(v) for k, v in expert_paths.items()}

    @property
    def num_experts(self) -> int:
        return int(self.manifest["num_experts"])

    @property
    def tap_layers(self) -> List[int]:
        return [int(x) for x in self.manifest["tap_layers"]]

    @property
    def cluster_layer(self) -> int:
        return int(self.manifest.get("cluster_layer", 18))

    @property
    def chunk_size(self) -> int:
        return int(self.manifest.get("chunk_size", 6))

    @property
    def router_mode(self) -> str:
        return str(self.manifest.get("router_mode", "mtp2"))

    @property
    def lora_r(self) -> int:
        return int(self.manifest.get("lora_r", 16))

    @property
    def d_model(self) -> int:
        return int(self.manifest.get("d_model", 1536))

    @property
    def use_per_cluster_tau(self) -> bool:
        return bool(self.manifest.get("use_per_cluster_tau", True))

    @property
    def draft_tokens(self) -> int:
        m = self.router_mode
        if m == "b0":
            return 1
        if m == "mtp1":
            return self.chunk_size
        if m == "mtp2":
            return 2 * self.chunk_size
        return 1

    def route_batch(
        self,
        concepts_list: Sequence[Any],
        draft_lens: Sequence[int],
        draft_hits_eos: Sequence[bool],
        *,
        use_per_cluster_tau: Optional[bool] = None,
    ) -> Tuple[List[int], List[bool], torch.Tensor]:
        """Score `(k_star, route_to_expert_bool, adv_scores)` in `< 1 ms` with ZERO domain tags!

        Supports BOTH:
          - `router_type == "concept_mole_mlp"` (End-to-End Concept-Gated Null-Expert MoLE — 0 K-Means, 0 tau_k!)
          - `router_type == "ridge_v1"` (legacy V3.3 AdvantageRouter + centroids)
        """
        Q = len(concepts_list)
        if Q == 0:
            return [], [], torch.zeros(0, dtype=torch.float32)

        feats: List[torch.Tensor] = []
        for i in range(Q):
            rc = concepts_list[i] if isinstance(concepts_list[i], dict) else {}
            hit = bool(draft_hits_eos[i])
            dl = int(draft_lens[i])
            feats.append(extract_early_router_features(
                rc,
                tap_layers=self.tap_layers,
                mode=self.router_mode,
                eos_in_6=(hit and dl <= 6),
                eos_in_12=(hit and dl <= 12),
                d_model=self.d_model,
            ))
        X = torch.stack(feats, dim=0).float()

        if self.router.get("router_type") == "concept_mole_mlp":
            from colony_world.v3.concept_mole import ConceptGatedRouter

            mlp = getattr(self, "_cached_mole_router", None)
            if mlp is None:
                mlp = ConceptGatedRouter.from_export_state(self.router)
                self._cached_mole_router = mlp
            tau_null = float(self.router.get("tau_null", 0.50))
            t_eval = float(self.router.get("eval_temperature", 1.0))
            with torch.no_grad():
                _, probs = mlp(X, temperature=t_eval)
            p_null = probs[:, 0]
            p_exp = probs[:, 1:]
            k_star = p_exp.argmax(dim=-1).tolist()
            # Route strictly when total active expert mass `1 - p_null` beats Null-Expert (`p_null < tau_null`).
            # Note: do NOT require `argmax(probs) > 0`, because `1 - p_null = sum_{k=1}^E g_k` can exceed 0.50
            # even when mass is shared across 2 experts (`p_null=0.35, g_1=0.33, g_2=0.32`).
            trig = [bool(p_null[i].item() < tau_null) for i in range(Q)]
            scores = (1.0 - p_null).contiguous()
            return k_star, trig, scores

        centroids = self.router["centroids"].float()
        mu = self.router["mu"].float()
        sd = self.router["sd"].float()
        w = self.router["w"].float()
        b = float(self.router["b"])
        tau_glob = float(self.router["tau_glob"])
        tau_by_k = {int(k): float(v) for k, v in self.router["tau_by_k"].items()}
        use_perk = self.use_per_cluster_tau if use_per_cluster_tau is None else bool(use_per_cluster_tau)
        cl_l = self.cluster_layer

        k_star = []
        for i in range(Q):
            rc = concepts_list[i] if isinstance(concepts_list[i], dict) else {}
            t_cl = rc.get(cl_l)
            if t_cl is not None and isinstance(t_cl, torch.Tensor) and t_cl.shape[0] > 0:
                h0 = F.normalize(t_cl[0].float().cpu(), dim=-1)
                k_star.append(int((h0 @ centroids.T).argmax().item()))
            else:
                k_star.append(0)

        Xn = ((X - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)
        scores = Xn @ w + b
        trig = []
        for i in range(Q):
            tau = tau_by_k.get(k_star[i], tau_glob) if use_perk else tau_glob
            trig.append(bool(scores[i].item() > tau))
        return k_star, trig, scores

    @classmethod
    def export(
        cls,
        out_dir: Union[str, Path],
        *,
        bundle_id: str,
        base_model: str,
        centroids: Optional[torch.Tensor] = None,
        router_dict: Dict[str, Any],
        expert_adapter_dirs: Dict[int, Union[str, Path]],
        tap_layers: Sequence[int] = (14, 18, 22),
        cluster_layer: int = 18,
        chunk_size: int = 6,
        router_mode: str = "mtp2",
        use_per_cluster_tau: bool = True,
        lora_r: int = 16,
        d_model: int = 1536,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        exp_root = root / "experts"
        exp_root.mkdir(parents=True, exist_ok=True)

        exp_entries: List[Dict[str, Any]] = []
        for k in sorted(expert_adapter_dirs.keys()):
            src = Path(expert_adapter_dirs[k])
            dst = exp_root / f"expert_c{int(k)}"
            if dst.resolve() != src.resolve():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            exp_entries.append({"cluster_id": int(k), "rel_path": f"experts/expert_c{int(k)}"})

        if router_dict.get("router_type") == "concept_mole_mlp":
            router_payload = dict(router_dict)
        else:
            assert centroids is not None, "centroids required for legacy ridge_v1 router!"
            router_payload = dict(
                router_type="ridge_v1",
                centroids=centroids.detach().cpu().float(),
                mu=router_dict["mu"].detach().cpu().float(),
                sd=router_dict["sd"].detach().cpu().float(),
                w=router_dict["w"].detach().cpu().float(),
                b=float(router_dict["b"]),
                tau_glob=float(router_dict["tau_glob"]),
                tau_by_k={int(k): float(v) for k, v in router_dict["tau_by_k"].items()},
            )
        torch.save(router_payload, root / "router.pt")

        manifest = dict(
            schema_version=MOE_SCHEMA_VERSION,
            arch=ARCH_V3_NULL_EXPERT_MOE,
            bundle_id=str(bundle_id),
            base_model=str(base_model),
            num_experts=len(exp_entries),
            tap_layers=[int(x) for x in tap_layers],
            cluster_layer=int(cluster_layer),
            chunk_size=int(chunk_size),
            router_mode=str(router_mode),
            use_per_cluster_tau=bool(use_per_cluster_tau),
            lora_r=int(lora_r),
            d_model=int(d_model),
            experts=exp_entries,
            metrics=metrics or {},
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return root

    @classmethod
    def load(cls, bundle_dir: Union[str, Path]) -> "NullExpertMoEBundle":
        root = Path(bundle_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("arch") != ARCH_V3_NULL_EXPERT_MOE:
            raise ValueError(f"Expected arch={ARCH_V3_NULL_EXPERT_MOE!r}, got {manifest.get('arch')!r}")
        router_state = torch.load(root / "router.pt", map_location="cpu", weights_only=False)
        exp_paths = {int(e["cluster_id"]): root / e["rel_path"] for e in manifest["experts"]}
        return cls(root, manifest, router_state, exp_paths)


class NullExpertMoEEngine:
    """Single-engine vLLM executor for Mode 2A (`Null-Expert MoE`, `~1.04x`) and Mode 2B (Stacked MoE + Colony)!"""

    def __init__(
        self,
        vllm_engine: Any,
        moe_bundle: NullExpertMoEBundle,
        *,
        colony_bundle: Optional[Any] = None,
        device: str = "cuda",
    ):
        self.eng = vllm_engine
        self.moe = moe_bundle
        self.colony = colony_bundle
        self.device = str(device)
        self._lora_reqs: Dict[int, Any] = {}
        self._prepared = False

    def _get_lora_request(self, cluster_id: int) -> Any:
        ci = int(cluster_id)
        if ci not in self._lora_reqs:
            from vllm.lora.request import LoRARequest
            self._lora_reqs[ci] = LoRARequest(f"moe_c{ci}", ci + 1, str(self.moe.expert_paths[ci]))
        return self._lora_reqs[ci]

    def _active_tap_layers(self) -> List[int]:
        layers = set(self.moe.tap_layers)
        if self.colony is not None:
            layers.update(int(x) for x in self.colony.tap_layers)
        return sorted(layers)

    def prepare(self) -> None:
        if self._prepared:
            return
        self.eng.acquire()
        self.eng.enable_concept_tap(
            self._active_tap_layers(),
            chunk_size=self.moe.chunk_size,
            capture_prompt_end=True,
        )
        self._prepared = True

    def _encode_text_prompt(self, text: str, max_prompt_len: int = 1350) -> Tuple[List[int], int]:
        tok = self.eng.tok
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(chat, add_special_tokens=False)
        else:
            ids = tok.encode(text, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        return (list(ids), max(0, len(ids) - 1))

    def generate_chat_moe(
        self,
        prompts_text: Sequence[str],
        *,
        max_tokens: Union[int, Sequence[int]] = 640,
        eos_id: Optional[int] = None,
        use_per_cluster_tau: Optional[bool] = None,
        return_stage1_telemetry: bool = False,
    ) -> Tuple[List[Tuple[List[int], bool, str]], Dict[str, Any]]:
        """Mode 2A: Single-engine Null-Expert MoE (`~1.02x–1.04x`, 0 model reloads, 0 domain tags!)."""
        self.prepare()
        Q = len(prompts_text)
        if Q == 0:
            return [], dict(Q=0, routed=0, early_finished=0, tok_draft=0, tok_final=0)

        mts = [int(x) for x in max_tokens] if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * Q
        enc = [self._encode_text_prompt(p, max_prompt_len=self.eng.max_model_len - mt - 32) for p, mt in zip(prompts_text, mts)]
        draft_k = self.moe.draft_tokens
        draft_mts = [min(mt, draft_k) for mt in mts]

        # Pass 1: Short Base draft (`1` tok for B0, `12` tok for MTP-2) with ConceptTap on Base (`lora_request=None`)
        t0 = time.time()
        if return_stage1_telemetry:
            d_outs, d_concepts, d_proprio = self.eng.generate_routed(
                enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=draft_mts, eos_id=eos_id,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
        else:
            d_outs, d_concepts = self.eng.generate_routed(
                enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=draft_mts, eos_id=eos_id,
                return_concepts=True,
            )
            d_proprio = None
        dt_draft = time.time() - t0

        draft_ids = [list(d_outs[i][0][0]) for i in range(Q)]
        draft_hits = [bool(d_outs[i][0][1]) for i in range(Q)]
        draft_lens = [len(x) for x in draft_ids]

        # <1 ms AdvantageRouter decision (Null-Expert 0 vs Expert k*)
        k_star, routed, adv_scores = self.moe.route_batch(
            d_concepts, draft_lens, draft_hits, use_per_cluster_tau=use_per_cluster_tau,
        )

        # Build ONE single heterogeneous continuous-batching pass mixing:
        #   - Bucket 1 (Null-Expert 0, not finished): continue from `prompt + draft_ids` with `lora_request=None`
        #   - Bucket 2 (Routed to Expert k*): run cleanly from `prompt` (token 0!) with `LoRARequest(moe_c{k})`
        # Bucket 0 (Null-Expert 0 & already hit EOS, e.g. all C=250/250!) finishes immediately with ZERO 2nd pass!
        final_outs: List[Optional[Tuple[List[int], bool, str]]] = [None] * Q
        final_concepts: List[Any] = [None] * Q
        final_proprio: List[Any] = [None] * Q
        active_loras: List[Optional[Any]] = [None] * Q

        b_idxs: List[int] = []
        b_prompts: List[Tuple[List[int], int]] = []
        b_mts: List[int] = []
        b_lrs: List[Optional[Any]] = []
        b_is_cont: List[bool] = []
        early_finished = 0

        for i in range(Q):
            if (not routed[i]) and (draft_hits[i] or draft_lens[i] >= mts[i]):
                final_outs[i] = d_outs[i][0]
                final_concepts[i] = d_concepts[i]
                if d_proprio is not None:
                    final_proprio[i] = d_proprio[i][0]
                early_finished += 1
            elif not routed[i]:
                # Null-Expert 0 continuation from clean draft prefix
                cont_ids = enc[i][0] + draft_ids[i]
                b_idxs.append(i)
                b_prompts.append((cont_ids, len(cont_ids) - 1))
                b_mts.append(max(1, mts[i] - draft_lens[i]))
                b_lrs.append(None)
                b_is_cont.append(True)
            else:
                # Routed to Expert k*(i) cleanly from token 0!
                lr = self._get_lora_request(k_star[i])
                active_loras[i] = lr
                b_idxs.append(i)
                b_prompts.append(enc[i])
                b_mts.append(mts[i])
                b_lrs.append(lr)
                b_is_cont.append(False)

        t1 = time.time()
        tok_pass2 = 0
        if b_idxs:
            if return_stage1_telemetry:
                o2, c2, p2 = self.eng.generate_routed(
                    b_prompts, [(None, 0.0)] * len(b_idxs), n=1, temperature=0.0,
                    max_tokens=b_mts, eos_id=eos_id, lora_requests=b_lrs,
                    return_concepts=True, return_proprio=True, logprobs_k=5,
                )
            else:
                o2 = self.eng.generate_routed(
                    b_prompts, [(None, 0.0)] * len(b_idxs), n=1, temperature=0.0,
                    max_tokens=b_mts, eos_id=eos_id, lora_requests=b_lrs,
                )
                c2, p2 = None, None

            for j, qi in enumerate(b_idxs):
                c_ids, c_hit, c_txt = o2[j][0]
                tok_pass2 += len(c_ids)
                if b_is_cont[j]:
                    full_ids = draft_ids[qi] + list(c_ids)
                    full_txt = self.eng.tok.decode(full_ids, skip_special_tokens=True)
                    final_outs[qi] = (full_ids, bool(c_hit), full_txt)
                    if return_stage1_telemetry:
                        # Stitch draft concepts (Beat 0..2) + continuation gen beats (skip cont's redundant Beat 0)
                        merged_c: Dict[int, Optional[torch.Tensor]] = {}
                        dc = d_concepts[qi] if isinstance(d_concepts[qi], dict) else {}
                        cc = c2[j] if (c2 is not None and isinstance(c2[j], dict)) else {}
                        for li in self._active_tap_layers():
                            ta = dc.get(li)
                            tb = cc.get(li)
                            if ta is not None and tb is not None and tb.shape[0] > 1:
                                merged_c[li] = torch.cat([ta, tb[1:]], dim=0)
                            elif ta is not None:
                                merged_c[li] = ta
                            else:
                                merged_c[li] = tb
                        final_concepts[qi] = merged_c
                        pa = d_proprio[qi][0] if (d_proprio is not None) else torch.zeros(0, 3, dtype=torch.float16)
                        pb = p2[j][0] if (p2 is not None) else torch.zeros(0, 3, dtype=torch.float16)
                        final_proprio[qi] = torch.cat([pa, pb], dim=0) if (pa.numel() > 0 and pb.numel() > 0) else (pa if pa.numel() > 0 else pb)
                else:
                    final_outs[qi] = (list(c_ids), bool(c_hit), c_txt)
                    if return_stage1_telemetry:
                        final_concepts[qi] = c2[j]
                        final_proprio[qi] = p2[j][0]
        dt_pass2 = time.time() - t1

        tel = dict(
            Q=Q,
            routed=sum(routed),
            early_finished=early_finished,
            k_star=k_star,
            routed_mask=routed,
            adv_scores=adv_scores.tolist(),
            tok_draft=sum(draft_lens),
            tok_pass2=tok_pass2,
            dt_draft_s=round(dt_draft, 2),
            dt_pass2_s=round(dt_pass2, 2),
        )
        if return_stage1_telemetry:
            tel["_stage1_concepts"] = final_concepts
            tel["_stage1_proprio"] = final_proprio
            tel["_active_loras"] = active_loras
            tel["_encoded"] = enc
            tel["_mts"] = mts
        return [o for o in final_outs if o is not None], tel

    def generate_chat_stacked(
        self,
        prompts_text: Sequence[str],
        *,
        max_tokens: Union[int, Sequence[int]] = 640,
        eos_id: Optional[int] = None,
        seed: int = 42,
        use_per_cluster_tau: Optional[bool] = None,
        sample_from_active_expert: bool = True,
    ) -> Tuple[List[Tuple[List[int], bool, str]], Dict[str, Any]]:
        """Mode 2B: Suelo-MoE (`1.04x`) + Techo-Colonia (`Organ 1A -> Stage-2 -> Organ 1B`) on ONE vLLM engine!"""
        from colony_serving.two_organ import DEFAULT_DELIB_SUFFIX, TwoOrganAdaptiveEngine

        if self.colony is None:
            raise RuntimeError("`colony_bundle` is required for Mode 2B (`generate_chat_stacked`)!")

        t0 = time.time()
        moe_outs, tel = self.generate_chat_moe(
            prompts_text, max_tokens=max_tokens, eos_id=eos_id,
            use_per_cluster_tau=use_per_cluster_tau, return_stage1_telemetry=True,
        )
        Q = len(prompts_text)
        if Q == 0:
            return [], tel

        critic = self.colony.critic
        comp = critic.compressor
        retina = critic.get_retina()
        c_tap = self.colony.tap_layers
        stage1_concepts = tel.pop("_stage1_concepts")
        stage1_proprio = tel.pop("_stage1_proprio")
        active_loras = tel.pop("_active_loras")
        enc = tel.pop("_encoded")
        mts = tel.pop("_mts")

        # Organ 1A inspects the MoE-upgraded Stage-1 trajectories!
        comp_0 = []
        xs_l, xg_l = [], []
        for i in range(Q):
            cd = TwoOrganAdaptiveEngine._compress_raw_dict(stage1_concepts[i], c_tap, comp)
            comp_0.append(cd)
            xsi, xgi = retina.extract_single(stage1_proprio[i], cd, max_tokens=mts[i])
            xs_l.append(xsi)
            xg_l.append(xgi)
        risk_1a, trig_1a = critic.score_trigger(
            torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0),
            use_birth_seed=self.colony.use_birth_seed, device=self.device,
        )
        flagged = [i for i in range(Q) if bool(trig_1a[i].item())]

        final_outs = list(moe_outs)
        overrides = 0
        delib_cnt = 0
        t_s2 = time.time()

        if flagged:
            k_alt = int(self.colony.k_alt)
            temp = float(self.colony.temp)
            delib_short = int(self.colony.delib_short_max_tokens)
            delib_max = int(self.colony.delib_max_tokens)
            delib_suf = str(self.colony.delib_suffix or DEFAULT_DELIB_SUFFIX)

            exp_prompts, exp_mts, exp_lrs = [], [], []
            for qi in flagged:
                is_short = (delib_short > 0) and (len(moe_outs[qi][0]) <= delib_short)
                if is_short:
                    delib_cnt += 1
                    p_use = self._encode_text_prompt(
                        f"{prompts_text[qi].rstrip()}\n{delib_suf}",
                        max_prompt_len=self.eng.max_model_len - max(mts[qi], delib_max) - 32,
                    )
                    mt_use = max(mts[qi], delib_max)
                else:
                    p_use = enc[qi]
                    mt_use = mts[qi]
                lr_use = active_loras[qi] if sample_from_active_expert else None
                for _ in range(k_alt):
                    exp_prompts.append(p_use)
                    exp_mts.append(mt_use)
                    exp_lrs.append(lr_use)

            s2_outs, s2_concepts, s2_proprio = self.eng.generate_routed(
                exp_prompts, [(None, 0.0)] * len(exp_prompts), n=1,
                temperature=temp, top_p=0.95, max_tokens=exp_mts,
                seed=seed, eos_id=eos_id, lora_requests=exp_lrs,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )

            # Organ 1B scores Stage-1 MoE draft + K_alt candidates in one batched call and picks winner!
            xsc_l, xgc_l = [], []
            cands_per_f: List[List[Tuple[List[int], bool, str]]] = []
            for fj, qi in enumerate(flagged):
                cands_out = [moe_outs[qi]]
                cands_pr = [stage1_proprio[qi]]
                cands_comp_by_l: Dict[int, List[Any]] = {int(li): [comp_0[qi].get(int(li))] for li in critic.layers}
                for m in range(k_alt):
                    idx = fj * k_alt + m
                    cands_out.append(s2_outs[idx][0])
                    cands_pr.append(s2_proprio[idx][0])
                    cd_m = TwoOrganAdaptiveEngine._compress_raw_dict(s2_concepts[idx], c_tap, comp)
                    for li in critic.layers:
                        cands_comp_by_l[int(li)].append(cd_m.get(int(li)))
                xs_b, xg_b = retina.extract_commit(cands_pr, cands_comp_by_l, max_tokens=mts[qi])
                xsc_l.append(xs_b)
                xgc_l.append(xg_b)
                cands_per_f.append(cands_out)
            _, chosen = critic.select_candidate(
                torch.stack(xsc_l, dim=0),
                torch.stack(xgc_l, dim=0),
                use_birth_seed=self.colony.use_birth_seed,
                device=self.device,
            )
            for fj, qi in enumerate(flagged):
                best_m = int(chosen[fj].item())
                if best_m > 0:
                    final_outs[qi] = cands_per_f[fj][best_m]
                    overrides += 1

        tel.update(
            colony_flagged=len(flagged),
            colony_delib=delib_cnt,
            colony_overrides=overrides,
            dt_stage2_s=round(time.time() - t_s2, 2),
            dt_total_s=round(time.time() - t0, 2),
        )
        return final_outs, tel

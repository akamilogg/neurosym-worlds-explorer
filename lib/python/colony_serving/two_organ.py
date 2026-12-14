"""Production Mode 2 (`capability`) Adaptive Two-Organ Symbiont Runtime (`colony_serving`).

Coexists cleanly with locked-in Mode 1 (`efficiency`, `v2_sparse_vector`) without altering any Mode 1 code path.
A `TwoOrganSymbiontBundle` packages:
  - `manifest.json` (`arch="v3_two_organ_symbiont"`, `serving_mode="capability"`, tap layers, `k_alt`, `temp`)
  - `critic_organ.pt` (`LivingCriticColony`: Organ 1A ACC Trigger + Organ 1B Basal Ganglia Commit Gate)
  - Optional `organ2_colonies/<cid>.colony` (living `v3_ssm_graph` `mlp.down_proj` specialists routed ONLY in Stage 2!)

`TwoOrganAdaptiveEngine.generate_adaptive(...)` runs the true biological two-stage closed loop on `ColonyVLLMEngine`:
  1. Stage 1 (Ballistic System 1, 1.0x): fast greedy pass with free top-5 logprobs + multi-layer `ConceptTap`.
  2. Organ 1A (ACC Trigger Gate): scores every draft trajectory; stays 100% silent on confident prompts & OOD `C`.
  3. Stage 2 (Neuromodulatory Pulse, ONLY on flagged prompts): heterogeneous vLLM batch running Organ 2 living
     `v3_ssm_graph` colonies (and/or stochastic host pulses) with free dual-layer `ConceptTap`.
  4. Organ 1B (Basal Ganglia Commit Gate): selects the highest-coherence trajectory via purely internal neural
     telemetry (`Proprio + Dual-Layer SSM/Dream + Dual-Layer Latent ColBERT Cluster Consensus`, zero regexes!).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .bundle import BUNDLE_SCHEMA_VERSION, SERVING_MODE_CAPABILITY

ARCH_V3_TWO_ORGAN_SYMBIONT = "v3_two_organ_symbiont"


class TwoOrganSymbiontBundle:
    """Versioned Mode 2 (`capability`) bundle uniting Organ 1 (Living Critic) + optional Organ 2 (`mlp.down_proj`)."""

    def __init__(
        self,
        bundle_dir: Path,
        manifest: Dict[str, Any],
        critic: Any,
        organ2_paths: List[Tuple[str, Path]],
    ):
        self.bundle_dir = Path(bundle_dir)
        self.manifest = dict(manifest)
        self.critic = critic
        self.organ2_paths = list(organ2_paths)

    @property
    def serving_mode(self) -> str:
        return str(self.manifest.get("serving_mode", SERVING_MODE_CAPABILITY))

    @property
    def tap_layers(self) -> List[int]:
        return [int(x) for x in self.manifest.get("tap_layers", [20, 26])]

    @property
    def chunk_size(self) -> int:
        return int(self.manifest.get("chunk_size", 12))

    @property
    def k_alt(self) -> int:
        return int(self.manifest.get("k_alt", 7))

    @property
    def temp(self) -> float:
        return float(self.manifest.get("temp", 0.75))

    @property
    def organ2_dose(self) -> float:
        return float(self.manifest.get("organ2_dose", 1.0))

    @classmethod
    def export(
        cls,
        out_dir: Path | str,
        symbiont_id: str,
        critic: Any,
        *,
        L: int,
        H: int,
        d_model: int,
        tap_layers: Sequence[int],
        chunk_size: int = 12,
        k_alt: int = 7,
        temp: float = 0.75,
        organ2_bundles: Optional[Sequence[Tuple[str, Path | str]]] = None,
        organ2_dose: float = 1.0,
        organ2_pulses: int = 0,
        domain_tags: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        critic_path = root / "critic_organ.pt"
        critic.save(critic_path, metrics=metrics)

        o2_meta: List[Dict[str, str]] = []
        o2_root = root / "organ2_colonies"
        if organ2_bundles:
            o2_root.mkdir(parents=True, exist_ok=True)
            for cid, src in organ2_bundles:
                src_p = Path(src)
                dst_p = o2_root / f"{cid}.colony"
                if dst_p.exists():
                    shutil.rmtree(dst_p)
                shutil.copytree(src_p, dst_p)
                o2_meta.append({"colony_id": str(cid), "rel_path": f"organ2_colonies/{cid}.colony"})

        manifest = dict(
            schema_version=BUNDLE_SCHEMA_VERSION,
            colony_id=str(symbiont_id),
            arch=ARCH_V3_TWO_ORGAN_SYMBIONT,
            serving_mode=SERVING_MODE_CAPABILITY,
            L=int(L),
            H=int(H),
            d_model=int(d_model),
            tap_layers=[int(x) for x in tap_layers],
            chunk_size=int(chunk_size),
            k_alt=int(k_alt),
            temp=float(temp),
            organ2_dose=float(organ2_dose),
            organ2_pulses=int(organ2_pulses),
            organ2_colonies=o2_meta,
            domain_tags=list(domain_tags or ["gsm8k_std"]),
            metrics=metrics or {},
        )
        with open(root / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return root

    @classmethod
    def load(cls, bundle_dir: Path | str) -> "TwoOrganSymbiontBundle":
        from colony_world.v3.critic_organ import LivingCriticColony

        root = Path(bundle_dir)
        with open(root / "manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("arch") != ARCH_V3_TWO_ORGAN_SYMBIONT:
            raise ValueError(f"Expected arch={ARCH_V3_TWO_ORGAN_SYMBIONT!r}, got {manifest.get('arch')!r}")
        critic = LivingCriticColony.load(root / "critic_organ.pt")
        o2_paths = [(str(e["colony_id"]), root / e["rel_path"]) for e in manifest.get("organ2_colonies", [])]
        return cls(root, manifest, critic, o2_paths)


class TwoOrganAdaptiveEngine:
    """Executes a `TwoOrganSymbiontBundle` live on top of a `ColonyVLLMEngine` (Mode 2: capability)."""

    def __init__(self, vllm_engine: Any, bundle: TwoOrganSymbiontBundle):
        self.eng = vllm_engine
        self.bundle = bundle
        self._registered_o2: List[str] = []

    def prepare(self) -> None:
        self.eng.acquire()
        layers = self.bundle.tap_layers
        tap_arg = layers if len(layers) > 1 else layers[0]
        self.eng.enable_concept_tap(tap_arg, chunk_size=self.bundle.chunk_size)
        for cid, path in self.bundle.organ2_paths:
            reg_cid = f"o2_{cid}"
            self.eng.register_bundle(path, colony_id=reg_cid, overwrite=True)
            if reg_cid not in self._registered_o2:
                self._registered_o2.append(reg_cid)

    @staticmethod
    def _split_concepts(raw_c: Any, tap_layers: List[int]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if raw_c is None:
            return None, None
        if isinstance(raw_c, dict):
            c_late = raw_c.get(tap_layers[-1])
            c_mid = raw_c.get(tap_layers[0]) if len(tap_layers) >= 2 else None
            return c_late, c_mid
        return raw_c, None

    def generate_adaptive(
        self,
        prompts: List[Tuple[List[int], int]],
        *,
        max_tokens: int = 768,
        eos_id: Optional[int] = None,
        seed: int = 42,
        tau_override: Optional[float] = None,
        use_organ2: bool = True,
    ) -> Tuple[List[Tuple[List[int], bool, str]], Dict[str, Any]]:
        """Run two-stage adaptive generation: fast 1.0x ballistic pass -> Organ 1A trigger -> Organ 2 + Organ 1B."""
        from colony_world.v3.critic_organ import (
            DIM_COMMIT,
            DIM_SINGLE,
            extract_cross_candidate_features,
            extract_single_features,
        )

        self.prepare()
        Q = len(prompts)
        if Q == 0:
            return [], dict(Q=0, flagged=0, overrides=0, compute_mult=1.0)

        critic = self.bundle.critic
        manifold = critic.manifold
        tap_layers = self.bundle.tap_layers

        # Stage 1: Ballistic System-1 greedy pass (1.0x)
        g_outs, g_concepts, g_proprio = self.eng.generate_routed(
            prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
        c_late_0: List[Optional[torch.Tensor]] = []
        c_mid_0: List[Optional[torch.Tensor]] = []
        for i in range(Q):
            cl, cm = self._split_concepts(g_concepts[i], tap_layers)
            c_late_0.append(cl)
            c_mid_0.append(cm)
            X_s[i] = extract_single_features(g_proprio[i][0], cl, manifold, concepts_mid=cm, max_tokens=max_tokens)

        risk, trig = critic.score_trigger(X_s)
        if tau_override is not None:
            trig = risk > float(tau_override)
        flagged = trig.nonzero(as_tuple=False).flatten().tolist()

        final_outs = [g_outs[i][0] for i in range(Q)]
        k_alt = self.bundle.k_alt
        n_overrides = 0

        if flagged and k_alt > 0:
            n_o2 = min(k_alt, int(self.bundle.manifest.get("organ2_pulses", 0))) if (use_organ2 and self._registered_o2) else 0
            s2_p, s2_r, s2_m = [], [], []
            for qi in flagged:
                for k in range(k_alt):
                    s2_p.append(prompts[qi])
                    if k < n_o2:
                        cid_k = self._registered_o2[k % len(self._registered_o2)]
                        s2_r.append((cid_k, self.bundle.organ2_dose))
                    else:
                        s2_r.append((None, 0.0))
                    s2_m.append((qi, k))
            s2_outs, s2_concepts, s2_proprio = self.eng.generate_routed(
                s2_p, s2_r, n=1, temperature=self.bundle.temp, top_p=0.95, max_tokens=max_tokens,
                seed=seed, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            alts: Dict[int, List[Tuple[Tuple[List[int], bool, str], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]] = {
                qi: [] for qi in flagged
            }
            for (qi, _), row, rc, pr in zip(s2_m, s2_outs, s2_concepts, s2_proprio):
                cl, cm = self._split_concepts(rc, tap_layers)
                alts[qi].append((row[0], cl, cm, pr[0]))

            M = 1 + k_alt
            X_cm = torch.zeros(len(flagged), M, DIM_COMMIT, dtype=torch.float32)
            for fi, qi in enumerate(flagged):
                cl_list = [c_late_0[qi]] + [x[1] for x in alts[qi]]
                cm_list = [c_mid_0[qi]] + [x[2] for x in alts[qi]]
                sf_list = [X_s[qi]] + [
                    extract_single_features(x[3], x[1], manifold, concepts_mid=x[2], max_tokens=max_tokens)
                    for x in alts[qi]
                ]
                sf_m = torch.stack(sf_list, dim=0)
                xc_m = extract_cross_candidate_features(sf_m, cl_list, concepts_mid_list=cm_list)
                X_cm[fi] = torch.cat([sf_m, xc_m], dim=-1)

            _, chosen = critic.select_candidate(X_cm)
            for fi, qi in enumerate(flagged):
                ch_m = int(chosen[fi].item())
                if ch_m > 0:
                    n_overrides += 1
                    final_outs[qi] = alts[qi][ch_m - 1][0]

        telemetry = dict(
            Q=Q,
            flagged=len(flagged),
            flagged_rate=len(flagged) / Q,
            overrides=n_overrides,
            compute_mult=1.0 + (len(flagged) / Q) * k_alt,
            risk=risk,
            triggered=trig,
        )
        return final_outs, telemetry

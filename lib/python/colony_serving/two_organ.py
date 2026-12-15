"""Production Mode 2 (`capability`) Adaptive Two-Organ Symbiont Runtime (`colony_serving`).

Coexists cleanly with locked-in Mode 1 (`efficiency`, `v2_sparse_vector`) without altering any Mode 1 code path.
A `TwoOrganSymbiontBundle` packages:
  - `manifest.json` (`arch="v3_two_organ_symbiont"`, `serving_mode="capability"`, pruned `tap_layers`, `chunk_size`,
    `capture_prompt_end`, `use_birth_seed`, `delib_short_max_tokens`, `delib_max_tokens`, `k_alt`, `temp`)
  - `critic_organ.pt` supporting BOTH:
      * `SeedCodeSymbiontColony` (`arch="v3_seed_code_epigenetic_colony"`, procedural `G(species, c)` mobile colony
        with `pruned3` active host layers, Beat-0 perception, and consolidated `code_birth` epigenetic seed!), AND
      * `LivingCriticColony` (`arch="v3_living_critic_organ"`, legacy dual-layer critic, 100% backward-compatible).
  - Optional `organ2_colonies/<cid>.colony` (living `v3_ssm_graph` `mlp.down_proj` specialists routed ONLY in Stage 2!)

`TwoOrganAdaptiveEngine.generate_adaptive(...)` / `generate_chat_adaptive(...)` runs the full closed loop on vLLM:
  1. Stage 1 (Ballistic System 1, 1.0x): fast greedy pass with free top-5 logprobs + GPU Triton `ConceptTap`
     hooking ONLY the auto-pruned active layers (`capture_prompt_end=True` for Beat-0!).
  2. Organ 1A (Mobile ACC Trigger Gate): scores every draft trajectory; stays 100% silent on confident drafts & OOD `C`.
  3. Stage 2 (Adaptive System 2, ONLY on flagged prompts — ONE heterogeneous vLLM batch!):
     - Flagged multi-step drafts (`T_gen > delib_short_max_tokens`): standard stochastic/Organ-2 exploration (`K_alt`).
     - Flagged short reflex drafts (`T_gen <= delib_short_max_tokens`, e.g. `<= 24` tokens, ZERO domain tags!):
       automatically triggers **System-2 Deliberative Reflection** (`delib_suffix`, `delib_max_tokens=192`)!
  4. Organ 1B (Mobile Set-Level Commit Gate): selects the highest-coherence trajectory via purely internal neural
     telemetry (`Proprio + Multi-Layer Dream/SSM + Per-Layer ColBERT + Set-Level Lateral Inhibition`, zero regexes!).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .bundle import BUNDLE_SCHEMA_VERSION, SERVING_MODE_CAPABILITY

ARCH_V3_TWO_ORGAN_SYMBIONT = "v3_two_organ_symbiont"
DEFAULT_DELIB_SUFFIX = (
    "\n\nWait — pause and carefully reason through each detail step by step (2-4 sentences) "
    "before committing to your final answer in the exact format requested above."
)


class TwoOrganSymbiontBundle:
    """Versioned Mode 2 (`capability`) bundle uniting Organ 1 (Epigenetic Mobile or Living Critic) + optional Organ 2."""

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
    def is_seed_code(self) -> bool:
        from colony_world.v3.seed_code_colony import SeedCodeSymbiontColony
        return isinstance(self.critic, SeedCodeSymbiontColony)

    @property
    def tap_layers(self) -> List[int]:
        return [int(x) for x in self.manifest.get("tap_layers", [20, 26])]

    @property
    def chunk_size(self) -> int:
        return int(self.manifest.get("chunk_size", 12))

    @property
    def capture_prompt_end(self) -> bool:
        return bool(self.manifest.get("capture_prompt_end", False))

    @property
    def use_birth_seed(self) -> bool:
        return bool(self.manifest.get("use_birth_seed", False))

    @property
    def delib_short_max_tokens(self) -> int:
        return int(self.manifest.get("delib_short_max_tokens", 0))

    @property
    def delib_max_tokens(self) -> int:
        return int(self.manifest.get("delib_max_tokens", 192))

    @property
    def delib_suffix(self) -> str:
        return str(self.manifest.get("delib_suffix", DEFAULT_DELIB_SUFFIX))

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
        tap_layers: Optional[Sequence[int]] = None,
        chunk_size: int = 12,
        capture_prompt_end: Optional[bool] = None,
        use_birth_seed: Optional[bool] = None,
        delib_short_max_tokens: Optional[int] = None,
        delib_max_tokens: int = 192,
        delib_suffix: Optional[str] = None,
        k_alt: int = 7,
        temp: float = 0.75,
        compressor: Optional[Dict[int, Dict[str, Any]]] = None,
        manifold: Optional[Dict[int, Dict[str, Any]]] = None,
        retina: Optional[Any] = None,
        organ2_bundles: Optional[Sequence[Tuple[str, Path | str]]] = None,
        organ2_dose: float = 1.0,
        organ2_pulses: int = 0,
        domain_tags: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        from colony_world.v3.seed_code_colony import ARCH_V3_SEED_CODE_COLONY, SeedCodeSymbiontColony

        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        critic_path = root / "critic_organ.pt"
        is_sc = isinstance(critic, SeedCodeSymbiontColony)

        if is_sc:
            critic.save(critic_path, compressor=compressor, manifold=manifold, retina=retina, metrics=metrics)
            resolved_tap = list(critic.active_layers()) if tap_layers is None else [int(x) for x in tap_layers]
            cap_end = True if capture_prompt_end is None else bool(capture_prompt_end)
            birth_sd = (critic.cfg.inheritance == "epigenetic_0.5") if use_birth_seed is None else bool(use_birth_seed)
            delib_short = 24 if delib_short_max_tokens is None else int(delib_short_max_tokens)
            critic_arch = ARCH_V3_SEED_CODE_COLONY
            ret_eff = retina if retina is not None else critic.retina
            extra_meta = dict(
                inheritance=str(critic.cfg.inheritance),
                code_params_per_organ=int(critic.trigger_net.total_individual_code_params),
                trigger_active_layers=critic.trigger_active_layers(),
                commit_active_layers=critic.commit_active_layers(),
                retina_type=str(getattr(ret_eff, "retina_type", "pca_manifold_v1")),
                d_slot=int(critic.d_slot),
            )
        else:
            critic.save(critic_path, metrics=metrics)
            if tap_layers is None:
                raise ValueError("tap_layers is required when exporting LivingCriticColony")
            resolved_tap = [int(x) for x in tap_layers]
            cap_end = False if capture_prompt_end is None else bool(capture_prompt_end)
            birth_sd = False if use_birth_seed is None else bool(use_birth_seed)
            delib_short = 0 if delib_short_max_tokens is None else int(delib_short_max_tokens)
            critic_arch = "v3_living_critic_organ"
            extra_meta = {}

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
            critic_arch=critic_arch,
            serving_mode=SERVING_MODE_CAPABILITY,
            L=int(L),
            H=int(H),
            d_model=int(d_model),
            tap_layers=resolved_tap,
            chunk_size=int(chunk_size),
            capture_prompt_end=bool(cap_end),
            use_birth_seed=bool(birth_sd),
            delib_short_max_tokens=int(delib_short),
            delib_max_tokens=int(delib_max_tokens),
            delib_suffix=str(DEFAULT_DELIB_SUFFIX if delib_suffix is None else delib_suffix),
            k_alt=int(k_alt),
            temp=float(temp),
            organ2_dose=float(organ2_dose),
            organ2_pulses=int(organ2_pulses),
            organ2_colonies=o2_meta,
            domain_tags=list(domain_tags or ["multi_domain"]),
            metrics=metrics or {},
            **extra_meta,
        )
        with open(root / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return root

    @classmethod
    def load(cls, bundle_dir: Path | str) -> "TwoOrganSymbiontBundle":
        from colony_world.v3.critic_organ import LivingCriticColony
        from colony_world.v3.seed_code_colony import ARCH_V3_SEED_CODE_COLONY, SeedCodeSymbiontColony

        root = Path(bundle_dir)
        with open(root / "manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("arch") != ARCH_V3_TWO_ORGAN_SYMBIONT:
            raise ValueError(f"Expected arch={ARCH_V3_TWO_ORGAN_SYMBIONT!r}, got {manifest.get('arch')!r}")

        critic_path = root / "critic_organ.pt"
        ck_head = torch.load(critic_path, map_location="cpu", weights_only=False)
        if ck_head.get("arch") == ARCH_V3_SEED_CODE_COLONY or manifest.get("critic_arch") == ARCH_V3_SEED_CODE_COLONY:
            critic: Any = SeedCodeSymbiontColony.load(critic_path)
        else:
            critic = LivingCriticColony.load(critic_path)

        o2_paths = [(str(e["colony_id"]), root / e["rel_path"]) for e in manifest.get("organ2_colonies", [])]
        return cls(root, manifest, critic, o2_paths)


class TwoOrganAdaptiveEngine:
    """Executes a `TwoOrganSymbiontBundle` live on top of a `ColonyVLLMEngine` (Mode 2: capability).

    Supports BOTH:
      - Epigenetic Mobile Seed-Code Colonies (`G(s, c)` + `pruned3` active host layers + Beat-0 + reflex deliberation)
      - Legacy Dual-Layer LivingCriticColony bundles (100% backward-compatible).
    """

    def __init__(self, vllm_engine: Any, bundle: TwoOrganSymbiontBundle, *, device: str = "cuda"):
        self.eng = vllm_engine
        self.bundle = bundle
        self.device = str(device)
        self._registered_o2: List[str] = []

    def prepare(self) -> None:
        self.eng.acquire()
        layers = self.bundle.tap_layers
        tap_arg = layers if len(layers) > 1 else layers[0]
        try:
            self.eng.enable_concept_tap(
                tap_arg,
                chunk_size=self.bundle.chunk_size,
                capture_prompt_end=self.bundle.capture_prompt_end,
            )
        except TypeError:
            # Backward compatibility with custom mocks implementing 2-arg enable_concept_tap(layers, chunk_size)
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

    @staticmethod
    def _compress_raw_dict(
        raw_c: Any,
        active_layers: Sequence[int],
        compressor: Dict[int, Dict[str, Any]],
    ) -> Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        from colony_world.v3.mobile_colony import compress_concept_seq

        out: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {}
        if raw_c is None:
            return {int(li): None for li in active_layers}
        if isinstance(raw_c, dict):
            for li in active_layers:
                ili = int(li)
                if ili in compressor:
                    out[ili] = compress_concept_seq(raw_c.get(ili), compressor[ili])
                else:
                    out[ili] = None
        else:
            li0 = int(active_layers[0])
            out[li0] = compress_concept_seq(raw_c, compressor[li0]) if li0 in compressor else None
        return out

    def _encode_text_prompt(self, text: str) -> Tuple[List[int], int]:
        tok = self.eng.tok
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(chat, add_special_tokens=False)
        else:
            ids = tok.encode(text, add_special_tokens=False)
        return (list(ids), max(0, len(ids) - 1))

    def _encode_messages(self, messages: List[Dict[str, str]]) -> Tuple[List[int], int]:
        tok = self.eng.tok
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            chat = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(chat, add_special_tokens=False)
        else:
            joined = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
            ids = tok.encode(joined, add_special_tokens=False)
        return (list(ids), max(0, len(ids) - 1))

    def generate_chat_adaptive(
        self,
        items: Sequence[Union[str, List[Dict[str, str]]]],
        *,
        max_tokens: Union[int, Sequence[int]] = 768,
        eos_id: Optional[int] = None,
        seed: int = 42,
        tau_override: Optional[float] = None,
        use_organ2: bool = True,
        use_deliberation: bool = True,
    ) -> Tuple[List[Tuple[List[int], bool, str]], Dict[str, Any]]:
        """High-level entry point accepting raw prompt strings or OpenAI chat `messages` lists (supports deliberation!)."""
        prompts: List[Tuple[List[int], int]] = []
        delib_sources: List[Union[str, List[Dict[str, str]]]] = []
        for it in items:
            if isinstance(it, str):
                prompts.append(self._encode_text_prompt(it))
                delib_sources.append(it)
            else:
                prompts.append(self._encode_messages(list(it)))
                delib_sources.append([dict(m) for m in it])
        return self.generate_adaptive(
            prompts,
            prompt_sources=delib_sources,
            max_tokens=max_tokens,
            eos_id=eos_id,
            seed=seed,
            tau_override=tau_override,
            use_organ2=use_organ2,
            use_deliberation=use_deliberation,
        )

    def _make_delib_prompt(self, src: Union[str, List[Dict[str, str]]]) -> Tuple[List[int], int]:
        suf = self.bundle.delib_suffix
        if isinstance(src, str):
            return self._encode_text_prompt(src + suf)
        msgs = [dict(m) for m in src]
        for j in range(len(msgs) - 1, -1, -1):
            if msgs[j].get("role") == "user":
                msgs[j]["content"] = str(msgs[j].get("content", "")) + suf
                return self._encode_messages(msgs)
        msgs.append({"role": "user", "content": suf.strip()})
        return self._encode_messages(msgs)

    def generate_adaptive(
        self,
        prompts: List[Tuple[List[int], int]],
        *,
        prompt_sources: Optional[Sequence[Union[str, List[Dict[str, str]]]]] = None,
        max_tokens: Union[int, Sequence[int]] = 768,
        eos_id: Optional[int] = None,
        seed: int = 42,
        tau_override: Optional[float] = None,
        use_organ2: bool = True,
        use_deliberation: bool = True,
    ) -> Tuple[List[Tuple[List[int], bool, str]], Dict[str, Any]]:
        """Run two-stage adaptive generation: fast 1.0x System-1 pass -> Organ 1A trigger -> System-2 + Organ 1B.

        Supports BOTH `SeedCodeSymbiontColony` (`G(s, c)` + `pruned3` + automatic reflex deliberation) AND
        legacy `LivingCriticColony` bundles transparently!
        """
        self.prepare()
        Q = len(prompts)
        if Q == 0:
            return [], dict(Q=0, flagged=0, deliberative_triggered=0, overrides=0, compute_mult=1.0)

        mts = [int(x) for x in max_tokens] if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * Q
        assert len(mts) == Q, (len(mts), Q)

        critic = self.bundle.critic
        tap_layers = self.bundle.tap_layers
        is_sc = self.bundle.is_seed_code

        # Stage 1: Ballistic System-1 greedy pass (1.0x)
        g_outs, g_concepts, g_proprio = self.eng.generate_routed(
            prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mts, eos_id=eos_id,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )

        if is_sc:
            comp = critic.compressor
            if comp is None:
                raise RuntimeError("SeedCodeSymbiontColony bundle requires embedded `compressor`!")
            retina = critic.get_retina()
            comp_0: List[Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]] = []
            xs_l, xg_l = [], []
            for i in range(Q):
                cd = self._compress_raw_dict(g_concepts[i], tap_layers, comp)
                comp_0.append(cd)
                xsi, xgi = retina.extract_single(g_proprio[i][0], cd, max_tokens=mts[i])
                xs_l.append(xsi)
                xg_l.append(xgi)
            Xs_1a = torch.stack(xs_l, dim=0)
            Xg_1a = torch.stack(xg_l, dim=0)
            risk, trig = critic.score_trigger(
                Xs_1a, Xg_1a, use_birth_seed=self.bundle.use_birth_seed, device=self.device
            )
        else:
            from colony_world.v3.critic_organ import (
                DIM_COMMIT,
                DIM_SINGLE,
                extract_cross_candidate_features,
                extract_single_features,
            )
            manifold = critic.manifold
            X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
            c_late_0: List[Optional[torch.Tensor]] = []
            c_mid_0: List[Optional[torch.Tensor]] = []
            for i in range(Q):
                cl, cm = self._split_concepts(g_concepts[i], tap_layers)
                c_late_0.append(cl)
                c_mid_0.append(cm)
                X_s[i] = extract_single_features(g_proprio[i][0], cl, manifold, concepts_mid=cm, max_tokens=mts[i])
            risk, trig = critic.score_trigger(X_s)

        if tau_override is not None:
            trig = risk > float(tau_override)
        flagged = trig.nonzero(as_tuple=False).flatten().tolist()

        final_outs = [g_outs[i][0] for i in range(Q)]
        per_prompt_mode = ["system1_pass"] * Q
        k_alt = self.bundle.k_alt
        n_overrides = 0
        n_delib = 0
        s1_toks = sum(len(g_outs[i][0][0]) for i in range(Q))
        s2_toks = 0

        if flagged and k_alt > 0:
            n_o2 = min(k_alt, int(self.bundle.manifest.get("organ2_pulses", 0))) if (use_organ2 and self._registered_o2) else 0
            delib_thresh = int(self.bundle.delib_short_max_tokens) if use_deliberation else 0
            delib_mt = int(self.bundle.delib_max_tokens)

            s2_p, s2_r, s2_m, s2_mts = [], [], [], []
            flagged_mt_eff: Dict[int, int] = {}
            for qi in flagged:
                n_gen0 = len(g_outs[qi][0][0])
                is_delib = (delib_thresh > 0 and n_gen0 <= delib_thresh and prompt_sources is not None)
                if is_delib:
                    p_s2 = self._make_delib_prompt(prompt_sources[qi])
                    mt_eff = max(mts[qi], delib_mt)
                    per_prompt_mode[qi] = "system2_delib"
                    n_delib += 1
                else:
                    p_s2 = prompts[qi]
                    mt_eff = mts[qi]
                    per_prompt_mode[qi] = "system2_cot"
                flagged_mt_eff[qi] = mt_eff
                for k in range(k_alt):
                    s2_p.append(p_s2)
                    s2_mts.append(mt_eff)
                    if k < n_o2:
                        cid_k = self._registered_o2[k % len(self._registered_o2)]
                        s2_r.append((cid_k, self.bundle.organ2_dose))
                    else:
                        s2_r.append((None, 0.0))
                    s2_m.append((qi, k))

            s2_outs, s2_concepts, s2_proprio = self.eng.generate_routed(
                s2_p, s2_r, n=1, temperature=self.bundle.temp, top_p=0.95, max_tokens=s2_mts,
                seed=seed, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            s2_toks = sum(len(row[0][0]) for row in s2_outs)

            if is_sc:
                alts_sc: Dict[int, List[Tuple[Tuple[List[int], bool, str], Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]], torch.Tensor]]] = {
                    qi: [] for qi in flagged
                }
                for (qi, _), row, rc, pr in zip(s2_m, s2_outs, s2_concepts, s2_proprio):
                    alts_sc[qi].append((row[0], self._compress_raw_dict(rc, tap_layers, comp), pr[0]))

                xsc_l, xgc_l = [], []
                for qi in flagged:
                    prs = [g_proprio[qi][0]] + [x[2] for x in alts_sc[qi]]
                    clist = {
                        int(li): [comp_0[qi].get(int(li))] + [x[1].get(int(li)) for x in alts_sc[qi]]
                        for li in critic.layers
                    }
                    xsci, xgci = retina.extract_commit(prs, clist, max_tokens=flagged_mt_eff[qi])
                    xsc_l.append(xsci)
                    xgc_l.append(xgci)
                Xsc_1b = torch.stack(xsc_l, dim=0)
                Xgc_1b = torch.stack(xgc_l, dim=0)
                _, chosen = critic.select_candidate(
                    Xsc_1b, Xgc_1b, use_birth_seed=self.bundle.use_birth_seed, device=self.device
                )
                for fi, qi in enumerate(flagged):
                    ch_m = int(chosen[fi].item())
                    if ch_m > 0:
                        n_overrides += 1
                        final_outs[qi] = alts_sc[qi][ch_m - 1][0]
            else:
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
                        extract_single_features(x[3], x[1], manifold, concepts_mid=x[2], max_tokens=flagged_mt_eff[qi])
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
            deliberative_triggered=n_delib,
            overrides=n_overrides,
            active_tap_layers=list(tap_layers),
            retina_type=str(getattr(critic.get_retina(), "retina_type", "legacy")) if is_sc else "legacy",
            compute_mult=1.0 + (s2_toks / max(s1_toks, 1)),
            prompt_compute_mult=1.0 + (len(flagged) / Q) * k_alt,
            per_prompt_mode=per_prompt_mode,
            risk=risk,
            triggered=trig,
        )
        return final_outs, telemetry

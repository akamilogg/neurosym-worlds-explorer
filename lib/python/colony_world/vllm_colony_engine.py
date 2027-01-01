"""vLLM generation for the Day/Night loop WITH the colony stack (colony_serving plugin), sharing an 8 GB GPU with HF.

The loop keeps HF for what needs it (exact margins with the top-down recurrence, Trace gradients, Sleep) and sends
free generation here (Day greedy / samples / teacher projections, Consolidate and Judge evaluations):

- The engine runs vLLM's EngineCore in a child process (vLLM V1 default). In WSL, an in-process engine never returns
  its GPU memory, so `release()` shuts the child down (~1.3 s, all memory back) and `acquire()` starts it again
  (~10 s); while it runs, the HF host is parked on CPU (~1.5 s).
- Stacks are the training stacks: each member is exported to a `.colony` bundle (as FusedStackHook does) and
  registered in the worker with the loop's budget (`stack_budget`, `stack_cap_max`) through `collective_rpc`.
  Requests carry the route (stack, f_scale=1, start) in the request id; the plugin applies it per token.
- Parity: same prompt token ids and `start` as HF, greedy = temperature 0, samples use the host's
  generation_config `top_k` (HF `generate` inherits it), stop on `<|im_end|>`, text decoded with the HF tokenizer.
  vLLM == HF stack effect: slope 1.000 / corr 0.9999 (fp32), see SPEC-SERVING-COLONIAS-VLLM.md.
"""
import gc
import hashlib
import os
import tempfile
import time
import weakref
from pathlib import Path

import torch


def _rpc_register(worker, bundles, stacks, overwrite=False):
    """Runs inside the vLLM worker: register bundles and named stacks in the plugin's registry."""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    if reg is None:
        raise RuntimeError("colony_serving registry not initialised in the vLLM worker")
    for cid, path in bundles:
        if overwrite or not reg.has(cid):
            reg.register(Path(path), colony_id=cid)
    for sid, members, budget, cap in stacks:
        reg.register_stack(sid, [tuple(m) for m in members], stack_budget=budget, stack_cap_max=cap)
    return len(reg.list_colonies())


def _rpc_unregister(worker, cids):
    """Runs inside the vLLM worker: hot-unload obsolete colony bundles (e.g. between RL generations)."""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    if reg is None:
        return 0
    removed = 0
    for cid in cids:
        if reg.unregister(cid):
            removed += 1
    return removed


def _rpc_procedural_stats(worker, cids, reset=False):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    if reg is None:
        return {}
    out = {}
    for cid in cids:
        if reg.has(cid):
            op = reg.get_op(cid)
            if hasattr(op, "get_stats"):
                out[cid] = op.get_stats()
                if reset and hasattr(op, "reset_stats"):
                    op.reset_stats()
    return out


def _rpc_set_concept_tap(worker, layer_idx, chunk_size=12, capture_prompt_end=False, capture_prefill_chunks=False, compressor=None):
    """Enable (`int` or `list[int]`) or disable (`None`) read-only concept chunk capture (optional GPU PCA)."""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, ConceptTap
    if layer_idx is None:
        if GLOBAL_VLLM_BRIDGE.concept_tap is not None:
            GLOBAL_VLLM_BRIDGE.concept_tap.clear()
        GLOBAL_VLLM_BRIDGE.concept_tap = None
        return False
    GLOBAL_VLLM_BRIDGE.concept_tap = ConceptTap(
        layer_idx, chunk_size=int(chunk_size),
        capture_prompt_end=bool(capture_prompt_end),
        capture_prefill_chunks=bool(capture_prefill_chunks),
        compressor=compressor,
    )
    return True


def _extract_proprio_fast(lps, raw_tids) -> torch.Tensor:
    """Vectorized extraction of `(n_steps, 3)` FP16 `[entropy_t, gap_t, surprisal_t]` from vLLM top-k logprobs."""
    n_steps = min(len(lps), len(raw_tids))
    if n_steps <= 0:
        return torch.zeros(1, 3, dtype=torch.float16)

    max_k = 0
    for ti in range(n_steps):
        d_lp = lps[ti]
        if d_lp and len(d_lp) > max_k:
            max_k = len(d_lp)
    if max_k <= 0:
        return torch.zeros(n_steps, 3, dtype=torch.float16)

    lp_mat = torch.full((n_steps, max_k), float("-inf"), dtype=torch.float32)
    chosen_lp = torch.full((n_steps,), float("nan"), dtype=torch.float32)
    valid_row = torch.zeros(n_steps, dtype=torch.bool)

    for ti in range(n_steps):
        d_lp = lps[ti]
        if not d_lp:
            continue
        valid_row[ti] = True
        j = 0
        for v in d_lp.values():
            lp_mat[ti, j] = float(v.logprob)
            j += 1
        c_obj = d_lp.get(raw_tids[ti])
        if c_obj is not None:
            chosen_lp[ti] = float(c_obj.logprob)

    if not bool(valid_row.any().item()):
        return torch.zeros(n_steps, 3, dtype=torch.float16)

    # Top-2 per row for exact l1, l2, gap
    if max_k >= 2:
        top2 = torch.topk(lp_mat, k=2, dim=1).values
        l1 = top2[:, 0]
        l2 = top2[:, 1]
        l2 = torch.where(torch.isfinite(l2), l2, l1 - 10.0)
    else:
        l1 = lp_mat[:, 0]
        l2 = l1 - 10.0

    gap = (l1 - l2).clamp_min(0.0)
    c_eff = torch.where(torch.isfinite(chosen_lp), chosen_lp, l1)
    surp = (-c_eff).clamp_min(0.0)

    # Vectorized truncated-top-k + tail entropy (exact match to Python loop!)
    fin_m = torch.isfinite(lp_mat)
    safe_lp = torch.where(fin_m, lp_mat.clamp_max(0.0), torch.zeros_like(lp_mat))
    ps = torch.where(fin_m, torch.exp(safe_lp), torch.zeros_like(lp_mat))
    s_p = ps.sum(dim=1)
    p_pos = ps > 1e-12
    safe_p = torch.where(p_pos, ps, torch.ones_like(ps))
    ent = -torch.where(p_pos, ps * torch.log(safe_p), torch.zeros_like(ps)).sum(dim=1)
    p_tail = (1.0 - s_p).clamp_min(0.0)
    has_tail = p_tail > 1e-9
    safe_tail = torch.where(has_tail, p_tail, torch.ones_like(p_tail))
    ent = ent - torch.where(has_tail, p_tail * torch.log(safe_tail), torch.zeros_like(p_tail))

    out = torch.stack([ent, gap, surp], dim=1)
    out = torch.where(valid_row.unsqueeze(1), out, torch.zeros_like(out))
    return out.to(torch.float16)


def _rpc_pop_concepts(worker, rids):
    """Pop captured FP16 concept chunks (or GPU-compressed `(Z, norms)` packed as bytes) from vLLM worker."""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    tap = GLOBAL_VLLM_BRIDGE.concept_tap
    if tap is None:
        return {}
    out = tap.pop(rids)
    if getattr(tap, "_has_comp", False) and out:
        import io
        buf = io.BytesIO()
        torch.save(out, buf)
        return buf.getvalue()
    return out


def _rpc_set_concept_steerer(worker, payloads_bytes, layer_idx, chunk_size: int = 6, beta: float = 0.06):
    import io
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, ConceptBlockSteerer
    if payloads_bytes is None or layer_idx is None:
        if GLOBAL_VLLM_BRIDGE.concept_steerer is not None:
            GLOBAL_VLLM_BRIDGE.concept_steerer.clear()
        GLOBAL_VLLM_BRIDGE.concept_steerer = None
        return False
    payloads = torch.load(io.BytesIO(bytes(payloads_bytes)), map_location="cpu", weights_only=False)
    GLOBAL_VLLM_BRIDGE.concept_steerer = ConceptBlockSteerer(
        payloads, int(layer_idx), chunk_size=int(chunk_size), beta=float(beta),
    )
    return True


def _rpc_set_mamba_tap(worker, layer_indices, chunk_size: int = 6):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, MambaStateTap
    if layer_indices is None:
        if GLOBAL_VLLM_BRIDGE.mamba_tap is not None:
            GLOBAL_VLLM_BRIDGE.mamba_tap.clear()
        GLOBAL_VLLM_BRIDGE.mamba_tap = None
        return False
    GLOBAL_VLLM_BRIDGE.mamba_tap = MambaStateTap(layer_indices, chunk_size=int(chunk_size))
    return True


def _rpc_pop_mamba_taps(worker, rids):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    tap = GLOBAL_VLLM_BRIDGE.mamba_tap
    if tap is None:
        return {}
    out = tap.pop(rids)
    if out:
        import io
        buf = io.BytesIO()
        torch.save(out, buf)
        return buf.getvalue()
    return out


def _rpc_set_moe_tap(worker, layer_indices, chunk_size: int = 6, top_k: int = 6):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, MoERouterTap
    if layer_indices is None:
        if GLOBAL_VLLM_BRIDGE.moe_tap is not None:
            GLOBAL_VLLM_BRIDGE.moe_tap.clear()
        GLOBAL_VLLM_BRIDGE.moe_tap = None
        return False
    GLOBAL_VLLM_BRIDGE.moe_tap = MoERouterTap(layer_indices, chunk_size=int(chunk_size), top_k=int(top_k))
    return True


def _rpc_pop_moe_taps(worker, rids):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    tap = GLOBAL_VLLM_BRIDGE.moe_tap
    if tap is None:
        return {}
    out = tap.pop(rids)
    if out:
        import io
        buf = io.BytesIO()
        torch.save(out, buf)
        return buf.getvalue()
    return out


class ColonyVLLMEngine:
    def __init__(self, model, dev, tok, model_path, beta, stack_budget="shared", stack_cap_max=2.5, log=None,
                 max_model_len=2048, max_num_seqs=64, top_k=None, enable_prefix_caching=None,
                 enable_lora: bool = False, max_loras: int = 4, max_lora_rank: int = 16,
                 quantization: str = None, trust_remote_code: bool = False, enforce_eager: bool = True,
                 gpu_mem_headroom_gb: float = 0.35, extra_vllm_kwargs=None):
        self.model, self.dev, self.tok = model, dev, tok
        self.model_path = str(model_path)
        self.beta, self.budget, self.cap = float(beta), str(stack_budget), float(stack_cap_max)
        self.log = log or (lambda m: None)
        self.max_model_len, self.max_num_seqs = int(max_model_len), int(max_num_seqs)
        self.enable_prefix_caching = enable_prefix_caching  # None = vLLM default
        self.enable_lora = bool(enable_lora)
        self.max_loras = int(max_loras)
        self.max_lora_rank = int(max_lora_rank)
        self.quantization = quantization
        self.trust_remote_code = bool(trust_remote_code)
        self.enforce_eager = bool(enforce_eager)
        self.gpu_mem_headroom_gb = float(gpu_mem_headroom_gb)
        self.extra_vllm_kwargs = dict(extra_vllm_kwargs or {})
        self.last_ordered_rids = []
        gc_cfg = getattr(model, "generation_config", None)
        self.top_k = int(top_k if top_k is not None else (getattr(gc_cfg, "top_k", None) or -1))
        self.llm = None
        self._tmp = tempfile.TemporaryDirectory(prefix="vllm_colonies_")
        self._bundles = {}       # member key -> (cid, path, weakref(colony))
        self._registered = set()  # cids / sids registered in the CURRENT engine
        self._n = 0
        self.stats = dict(starts=0, start_s=0.0, stops=0, stop_s=0.0, gen_s=0.0, tokens=0)

    # ---------------- lifecycle ----------------
    def acquire(self):
        if self.llm is not None:
            return self
        t0 = time.time()
        self.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # collective_rpc of our own registration function
        os.environ.setdefault("VLLM_COLONY_MAX_GPU", "512")
        os.environ.pop("VLLM_COLONY_DIR", None)
        prev_alloc = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        free, total = torch.cuda.mem_get_info()
        util = max(0.3, min(0.9, (free - self.gpu_mem_headroom_gb * 2**30) / total))
        try:
            from vllm import LLM
            extra = {} if self.enable_prefix_caching is None else dict(enable_prefix_caching=bool(self.enable_prefix_caching))
            if self.enable_lora:
                extra.update(enable_lora=True, max_loras=self.max_loras, max_lora_rank=self.max_lora_rank)
            if self.quantization:
                extra["quantization"] = str(self.quantization)
                if str(self.quantization) == "bitsandbytes":
                    extra["load_format"] = "bitsandbytes"
            if self.trust_remote_code:
                extra["trust_remote_code"] = True
            if self.extra_vllm_kwargs:
                extra.update(self.extra_vllm_kwargs)
            self.llm = LLM(model=self.model_path, dtype="bfloat16", enforce_eager=self.enforce_eager, generation_config="vllm",
                           max_model_len=self.max_model_len, max_num_seqs=self.max_num_seqs,
                           gpu_memory_utilization=util, seed=0, **extra)
        except Exception:
            self.model.to(self.dev)
            raise
        finally:
            if prev_alloc is not None:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = prev_alloc
        self._registered = set()
        dt = time.time() - t0
        self.stats["starts"] += 1
        self.stats["start_s"] += dt
        self.log(f"    [vLLM] engine up in {dt:.1f}s (gpu_util={util:.2f}, HF host parked on CPU)")
        return self

    def release(self):
        if self.llm is None:
            return
        t0 = time.time()
        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception as e:
            self.log(f"    [vLLM] engine_core.shutdown failed: {e}")
        self.llm = None
        gc.collect()
        torch.cuda.empty_cache()
        self.model.to(self.dev)
        self.stats["stops"] += 1
        self.stats["stop_s"] += time.time() - t0

    def close(self):
        self.release()
        self._tmp.cleanup()

    # ---------------- stacks ----------------
    def _member_cid(self, m):
        from colony_serving import export_colony_bundle
        key = (id(m["colony"]), int(m["world_j"]), float(m["f_scale"]), id(m["mu_x"]), id(m["sd_x"]))
        hit = self._bundles.get(key)
        if hit is not None and hit[2]() is m["colony"]:
            return hit[0], hit[1]
        self._n += 1
        cid = f"m{self._n}"
        path = export_colony_bundle(
            Path(self._tmp.name) / f"{cid}.colony", cid, colony=m["colony"], world_j=int(m["world_j"]),
            mu_x=m["mu_x"], sd_x=m["sd_x"], pca_bases=m.get("pca_bases"), f_scale=float(m["f_scale"]),
            beta=self.beta, dtype=torch.float32,
        )
        self._bundles[key] = (cid, str(path), weakref.ref(m["colony"]))
        return cid, str(path)

    def stack_id(self, members):
        """Register `members` (training stack dicts) in the running worker; None = clean host."""
        if not members:
            return None
        self.acquire()
        cps = [self._member_cid(m) for m in members]
        mem = [(cid, float(m["f_scale"])) for (cid, _), m in zip(cps, members)]
        sid = "s" + hashlib.sha1(repr((mem, self.budget, self.cap)).encode()).hexdigest()[:12]
        if sid not in self._registered:
            new_b = [(cid, p) for cid, p in cps if cid not in self._registered]
            self.llm.collective_rpc(_rpc_register, args=(new_b, [(sid, mem, self.budget, self.cap)]))
            self._registered.update(cid for cid, _ in new_b)
            self._registered.add(sid)
        return sid

    def register_bundle(self, bundle_path, colony_id=None, overwrite=False):
        """Register (or hot-swap) a `.colony` bundle directory (`v2_sparse_vector`, `v3_ssm_graph`, `v3_procedural_colony`, etc.) in vLLM."""
        from colony_serving.bundle import load_colony_manifest
        bpath = Path(bundle_path)
        cid = str(colony_id or load_colony_manifest(bpath)["colony_id"])
        self.acquire()
        if overwrite or cid not in self._registered:
            self.llm.collective_rpc(_rpc_register, args=([(cid, str(bpath))], [], bool(overwrite)))
            self._registered.add(cid)
        return cid

    def register_procedural(
        self,
        checkpoint_or_colony,
        colony_id: str,
        *,
        entropy_thresh: float = 0.0,
        latent_loops: int = 1,
        top_down_decay: float = 0.50,
        beta: float = None,
        overwrite: bool = True,
    ) -> str:
        """Export a `ProceduralColony` (.pt path or live object) and hot-register it inside the vLLM worker."""
        from colony_serving.procedural_op import export_procedural_bundle
        bdir = Path(self._tmp.name) / f"proc_{colony_id}.colony"
        if isinstance(checkpoint_or_colony, (str, Path)):
            export_procedural_bundle(
                bdir, colony_id, checkpoint_path=Path(checkpoint_or_colony),
                entropy_thresh=entropy_thresh, latent_loops=latent_loops,
                top_down_decay=top_down_decay, beta=beta,
            )
        else:
            export_procedural_bundle(
                bdir, colony_id, colony=checkpoint_or_colony,
                entropy_thresh=entropy_thresh, latent_loops=latent_loops,
                top_down_decay=top_down_decay, beta=beta,
            )
        return self.register_bundle(bdir, colony_id=colony_id, overwrite=overwrite)

    def unregister_bundles(self, colony_ids):
        """Hot-unload obsolete colony bundles from the resident vLLM worker."""
        if self.llm is None or not colony_ids:
            return 0
        cids = [str(c) for c in colony_ids]
        n = self.llm.collective_rpc(_rpc_unregister, args=(cids,))
        for c in cids:
            self._registered.discard(c)
        return n

    def get_procedural_stats(self, colony_ids, *, reset: bool = False) -> dict:
        """Fetch gated-execution telemetry (`fire_rate`, `mean_loops`, `flip_rate`, `H_before/after`) from vLLM."""
        if self.llm is None or not colony_ids:
            return {}
        res = self.llm.collective_rpc(_rpc_procedural_stats, args=([str(c) for c in colony_ids], bool(reset)))
        return res[0] if isinstance(res, list) and res else (res or {})

    def enable_concept_tap(self, layer_idx, chunk_size: int = 12, capture_prompt_end: bool = False, capture_prefill_chunks: bool = False, compressor=None):
        """Enable zero-extra-pass chunked residual capture at `layer_idx` (`int` or `list[int]`) in vLLM worker."""
        self.acquire()
        arg = [int(x) for x in layer_idx] if isinstance(layer_idx, (list, tuple, set)) else int(layer_idx)
        comp_rpc = None
        if compressor is not None:
            import io
            cleaned = {
                int(li): dict(
                    mu=e["mu"].detach().to(dtype=torch.float32, device="cpu").contiguous(),
                    U=e["U"].detach().to(dtype=torch.float32, device="cpu").contiguous(),
                )
                for li, e in compressor.items()
                if isinstance(e, dict) and "mu" in e and "U" in e
            }
            buf = io.BytesIO()
            torch.save(cleaned, buf)
            comp_rpc = buf.getvalue()
        return self.llm.collective_rpc(
            _rpc_set_concept_tap,
            args=(arg, int(chunk_size), bool(capture_prompt_end), bool(capture_prefill_chunks), comp_rpc),
        )

    def disable_concept_tap(self):
        """Disable concept tap and release any buffered concept tensors."""
        if self.llm is None:
            return False
        return self.llm.collective_rpc(_rpc_set_concept_tap, args=(None, 12, False))

    def enable_mamba_tap(self, layer_indices, chunk_size: int = 6):
        """Enable opt-in live Mamba-2 SSM state summary capture in the vLLM worker."""
        self.acquire()
        arg = [int(x) for x in layer_indices] if isinstance(layer_indices, (list, tuple, set)) else int(layer_indices)
        return self.llm.collective_rpc(_rpc_set_mamba_tap, args=(arg, int(chunk_size)))

    def disable_mamba_tap(self):
        if self.llm is None:
            return False
        return self.llm.collective_rpc(_rpc_set_mamba_tap, args=(None, 6))

    def enable_moe_tap(self, layer_indices, chunk_size: int = 6, top_k: int = 6):
        """Enable opt-in MoE router gate telemetry capture in the vLLM worker."""
        self.acquire()
        arg = [int(x) for x in layer_indices] if isinstance(layer_indices, (list, tuple, set)) else int(layer_indices)
        return self.llm.collective_rpc(_rpc_set_moe_tap, args=(arg, int(chunk_size), int(top_k)))

    def enable_concept_steerer(self, colony_payloads: dict, layer_idx: int, chunk_size: int = 6, beta: float = 0.06):
        """Enable opt-in live ES concept-block steering inside the vLLM worker."""
        import io
        self.acquire()
        buf = io.BytesIO()
        torch.save(colony_payloads, buf)
        return self.llm.collective_rpc(
            _rpc_set_concept_steerer, args=(buf.getvalue(), int(layer_idx), int(chunk_size), float(beta)),
        )

    def disable_concept_steerer(self):
        if self.llm is None:
            return False
        return self.llm.collective_rpc(_rpc_set_concept_steerer, args=(None, None, 6, 0.0))

    def disable_moe_tap(self):
        if self.llm is None:
            return False
        return self.llm.collective_rpc(_rpc_set_moe_tap, args=(None, 6, 6))

    def pop_mamba_and_moe_taps(self, rids=None):
        """Pop buffered `(mamba_list, moe_list)` aligned to `rids` (defaults to `self.last_ordered_rids`)."""
        import io
        target_rids = list(self.last_ordered_rids if rids is None else rids)
        if not target_rids or self.llm is None:
            return [], []
        m_raw = self.llm.collective_rpc(_rpc_pop_mamba_taps, args=(target_rids,))
        m_map = m_raw[0] if isinstance(m_raw, list) and m_raw else (m_raw or {})
        if isinstance(m_map, (bytes, bytearray)):
            m_map = torch.load(io.BytesIO(bytes(m_map)), map_location="cpu", weights_only=False)
        r_raw = self.llm.collective_rpc(_rpc_pop_moe_taps, args=(target_rids,))
        r_map = r_raw[0] if isinstance(r_raw, list) and r_raw else (r_raw or {})
        if isinstance(r_map, (bytes, bytearray)):
            r_map = torch.load(io.BytesIO(bytes(r_map)), map_location="cpu", weights_only=False)
        return [m_map.get(rid, None) for rid in target_rids], [r_map.get(rid, None) for rid in target_rids]

    def generate_routed(
        self, prompts, routes, n=1, temperature=0.0, top_p=1.0, max_tokens=128, seed=0, eos_id=None,
        return_concepts: bool = False,
        return_proprio: bool = False,
        logprobs_k: int = 5,
        lora_requests=None,
    ):
        """Heterogeneous batched generation where each prompt carries its own `(colony_id_or_None, dose)` route!

        Allows mixing routed math prompts (`('math_soup', 2.0)`) and clean-host non-math prompts (`(None, 0.0)`)
        in the exact same vLLM continuous-batching pass!
        - When `return_concepts=True` (requires `enable_concept_tap` and `n == 1`), also returns `concepts_list`
          where `concepts_list[i]` is `(K_chunks, D)` FP16 or None.
        - When `return_proprio=True`, also returns `proprio_list` where `proprio_list[i]` is a list (len `n`)
          of `(T_gen, 3)` FP16 tensors `[entropy_t, gap_t, surprisal_t]` from top-`logprobs_k` host logits.
        """
        import math as _math
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from colony_serving.vllm_plugin import encode_colony_request_id
        if not prompts:
            if return_concepts and return_proprio:
                return [], [], []
            if return_concepts or return_proprio:
                return [], []
            return []
        assert len(prompts) == len(routes), (len(prompts), len(routes))
        self.acquire()
        n_p = len(prompts)
        temps = [float(x) for x in temperature] if isinstance(temperature, (list, tuple)) else [float(temperature)] * n_p
        top_ps = [float(x) for x in top_p] if isinstance(top_p, (list, tuple)) else [float(top_p)] * n_p
        seeds = [int(x) if x is not None else 0 for x in seed] if isinstance(seed, (list, tuple)) else [int(seed)] * n_p
        mts = [int(x) for x in max_tokens] if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * n_p
        assert len(temps) == n_p and len(top_ps) == n_p and len(seeds) == n_p and len(mts) == n_p
        lp_arg = int(logprobs_k) if return_proprio else None
        eng = self.llm.llm_engine
        rid2i = {}
        ordered_rids = []
        self._n += 1
        tag = f"rt{self._n}"
        lrs = lora_requests if lora_requests is not None else [None] * n_p
        assert len(lrs) == n_p, (len(lrs), n_p)
        for i, ((ids, st), (cid, dose), mt, lr, t_i, tp_i, sd_i) in enumerate(zip(prompts, routes, mts, lrs, temps, top_ps, seeds)):
            greedy_i = t_i == 0.0
            sp = SamplingParams(
                n=int(n), temperature=t_i, top_p=1.0 if greedy_i else tp_i,
                top_k=-1 if greedy_i else self.top_k, repetition_penalty=1.0, max_tokens=mt,
                stop_token_ids=[int(eos_id)] if eos_id is not None else None,
                logprobs=lp_arg,
                seed=None if greedy_i else sd_i * 1000003 + i, output_kind=RequestOutputKind.FINAL_ONLY,
            )
            rid = encode_colony_request_id(cid, float(dose), int(st), f"{tag}_{i}")
            rid2i[rid] = i
            ordered_rids.append(rid)
            if lr is not None:
                eng.add_request(rid, {"prompt_token_ids": list(ids)}, sp, lora_request=lr)
            else:
                eng.add_request(rid, {"prompt_token_ids": list(ids)}, sp)
        outs = [None] * len(prompts)
        t0 = time.time()
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    outs[rid2i[o.request_id]] = o.outputs
        self.stats["gen_s"] += time.time() - t0
        self.last_ordered_rids = list(ordered_rids)
        res = []
        proprio_all = [] if return_proprio else None
        for comp_list in outs:
            row = []
            prow = [] if return_proprio else None
            for c in comp_list:
                raw_tids = list(c.token_ids)
                tids = list(raw_tids)
                hit = c.finish_reason == "stop"
                if eos_id is not None:
                    if eos_id in tids:
                        tids = tids[:tids.index(eos_id) + 1]
                    elif hit:
                        tids = tids + [int(eos_id)]
                self.stats["tokens"] += len(tids)
                row.append((tids, bool(hit), self.tok.decode(tids, skip_special_tokens=True)))
                if return_proprio:
                    lps = getattr(c, "logprobs", None) or []
                    prow.append(_extract_proprio_fast(lps, raw_tids))
            res.append(row)
            if return_proprio:
                proprio_all.append(prow)
        if return_concepts:
            raw_rpc = self.llm.collective_rpc(_rpc_pop_concepts, args=(ordered_rids,))
            cmap = raw_rpc[0] if isinstance(raw_rpc, list) and raw_rpc else (raw_rpc or {})
            if isinstance(cmap, (bytes, bytearray)):
                import io
                cmap = torch.load(io.BytesIO(bytes(cmap)), map_location="cpu", weights_only=True)
            concepts = [cmap.get(rid, None) for rid in ordered_rids]
            if return_proprio:
                return res, concepts, proprio_all
            return res, concepts
        if return_proprio:
            return res, proprio_all
        return res

    def greedy_bench_bundle(self, tasks, plain, colony_id, im_end, dose=1.0):
        """Evaluate `tasks` through a registered `.colony` bundle (or `colony_id=None` for clean host)."""
        from colony_world.benchmarks import verify_answer
        from colony_world.tools.colony_sleep import _start_of
        prompts = [(plain.encode(t["prompt"]), _start_of(plain, t["prompt"])) for t in tasks]
        routes = [(colony_id, float(dose))] * len(tasks)
        outs = self.generate_routed(
            prompts, routes, n=1, temperature=0.0,
            max_tokens=[int(t.get("max_new_tokens", 128)) for t in tasks], eos_id=im_end,
        )
        right = torch.zeros(len(tasks), dtype=torch.bool)
        texts, lens, seqs = [], [], []
        for i, (t, row) in enumerate(zip(tasks, outs)):
            seq, hit, txt = row[0]
            right[i] = verify_answer(txt, t["answer"], t["verifier"])
            texts.append(txt)
            lens.append(len(seq))
            seqs.append((seq, hit))
        return right, texts, lens, seqs

    # ---------------- generation ----------------
    def generate(self, prompts, members=None, n=1, temperature=0.0, top_p=1.0, max_tokens=128, seed=0,
                 eos_id=None, dose=1.0):
        """prompts: [(token_ids, start_rel)]. Returns per prompt a list of n `(seq, hit_eos, text)`, where `seq`
        ends with `eos_id` when the generation stopped (same convention as the HF paths).
        `dose` multiplies the stack's write after its cap (1 = as trained)."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from colony_serving.vllm_plugin import encode_colony_request_id
        if not prompts:
            return []
        self.acquire()
        sid = self.stack_id(members)
        greedy = float(temperature) == 0.0
        mts = max_tokens if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * len(prompts)
        eng = self.llm.llm_engine
        rid2i = {}
        self._n += 1
        tag = f"g{self._n}"
        for i, ((ids, st), mt) in enumerate(zip(prompts, mts)):
            sp = SamplingParams(
                n=int(n), temperature=float(temperature), top_p=1.0 if greedy else float(top_p),
                top_k=-1 if greedy else self.top_k, repetition_penalty=1.0, max_tokens=int(mt),
                stop_token_ids=[int(eos_id)] if eos_id is not None else None,
                seed=None if greedy else int(seed) * 1000003 + i, output_kind=RequestOutputKind.FINAL_ONLY,
            )
            rid = encode_colony_request_id(sid, float(dose), int(st), f"{tag}_{i}")
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(ids)}, sp)
        outs = [None] * len(prompts)
        t0 = time.time()
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    outs[rid2i[o.request_id]] = o.outputs
        self.stats["gen_s"] += time.time() - t0
        res = []
        for comp_list in outs:
            row = []
            for c in comp_list:
                tids = list(c.token_ids)
                hit = c.finish_reason == "stop"
                if eos_id is not None:
                    if eos_id in tids:
                        tids = tids[:tids.index(eos_id) + 1]
                    elif hit:
                        tids = tids + [int(eos_id)]
                self.stats["tokens"] += len(tids)
                row.append((tids, bool(hit), self.tok.decode(tids, skip_special_tokens=True)))
            res.append(row)
        return res

    def greedy_bench(self, tasks, plain, members, im_end, dose=1.0):
        """Drop-in for `batched_greedy_bench(..., return_seqs=True)`: (right, texts, lens, seqs)."""
        from colony_world.benchmarks import verify_answer
        from colony_world.tools.colony_sleep import _start_of
        prompts = [(plain.encode(t["prompt"]), _start_of(plain, t["prompt"])) for t in tasks]
        outs = self.generate(prompts, members, n=1, temperature=0.0,
                             max_tokens=max(int(t.get("max_new_tokens", 128)) for t in tasks), eos_id=im_end,
                             dose=dose)
        right = torch.zeros(len(tasks), dtype=torch.bool)
        texts, lens, seqs = [], [], []
        for i, (t, row) in enumerate(zip(tasks, outs)):
            seq, hit, txt = row[0]
            right[i] = verify_answer(txt, t["answer"], t["verifier"])
            texts.append(txt)
            lens.append(len(seq))
            seqs.append((seq, hit))
        return right, texts, lens, seqs

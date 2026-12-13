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


def _rpc_register(worker, bundles, stacks):
    """Runs inside the vLLM worker: register bundles and named stacks in the plugin's registry."""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    if reg is None:
        raise RuntimeError("colony_serving registry not initialised in the vLLM worker")
    for cid, path in bundles:
        if not reg.has(cid):
            reg.register(Path(path), colony_id=cid)
    for sid, members, budget, cap in stacks:
        reg.register_stack(sid, [tuple(m) for m in members], stack_budget=budget, stack_cap_max=cap)
    return len(reg.list_colonies())


class ColonyVLLMEngine:
    def __init__(self, model, dev, tok, model_path, beta, stack_budget="shared", stack_cap_max=2.5, log=None,
                 max_model_len=2048, max_num_seqs=64, top_k=None, enable_prefix_caching=None):
        self.model, self.dev, self.tok = model, dev, tok
        self.model_path = str(model_path)
        self.beta, self.budget, self.cap = float(beta), str(stack_budget), float(stack_cap_max)
        self.log = log or (lambda m: None)
        self.max_model_len, self.max_num_seqs = int(max_model_len), int(max_num_seqs)
        self.enable_prefix_caching = enable_prefix_caching  # None = vLLM default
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
        util = max(0.3, min(0.9, (free - 0.35 * 2**30) / total))
        try:
            from vllm import LLM
            extra = {} if self.enable_prefix_caching is None else dict(enable_prefix_caching=bool(self.enable_prefix_caching))
            self.llm = LLM(model=self.model_path, dtype="bfloat16", enforce_eager=True, generation_config="vllm",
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

    def register_bundle(self, bundle_path, colony_id=None):
        """Register an existing `.colony` bundle directory (e.g. a `v2_sparse_vector` soup) in the vLLM worker."""
        from colony_serving.bundle import load_colony_manifest
        bpath = Path(bundle_path)
        cid = str(colony_id or load_colony_manifest(bpath)["colony_id"])
        self.acquire()
        if cid not in self._registered:
            self.llm.collective_rpc(_rpc_register, args=([(cid, str(bpath))], []))
            self._registered.add(cid)
        return cid

    def generate_routed(self, prompts, routes, n=1, temperature=0.0, top_p=1.0, max_tokens=128, seed=0, eos_id=None):
        """Heterogeneous batched generation where each prompt carries its own `(colony_id_or_None, dose)` route!

        Allows mixing routed math prompts (`('math_soup', 2.0)`) and clean-host non-math prompts (`(None, 0.0)`)
        in the exact same vLLM continuous-batching pass!
        """
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from colony_serving.vllm_plugin import encode_colony_request_id
        if not prompts:
            return []
        assert len(prompts) == len(routes), (len(prompts), len(routes))
        self.acquire()
        greedy = float(temperature) == 0.0
        mts = max_tokens if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * len(prompts)
        eng = self.llm.llm_engine
        rid2i = {}
        self._n += 1
        tag = f"rt{self._n}"
        for i, ((ids, st), (cid, dose), mt) in enumerate(zip(prompts, routes, mts)):
            sp = SamplingParams(
                n=int(n), temperature=float(temperature), top_p=1.0 if greedy else float(top_p),
                top_k=-1 if greedy else self.top_k, repetition_penalty=1.0, max_tokens=int(mt),
                stop_token_ids=[int(eos_id)] if eos_id is not None else None,
                seed=None if greedy else int(seed) * 1000003 + i, output_kind=RequestOutputKind.FINAL_ONLY,
            )
            rid = encode_colony_request_id(cid, float(dose), int(st), f"{tag}_{i}")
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

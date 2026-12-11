"""Accelerated Day-phase generation backends: in-process vLLM, remote/WSL2 vLLM HTTP, torch.compile, and fast HF.

Designed for seamless portability across:
  - Linux / WSL2 with RTX 3090 (24 GB) or RTX 3080 Ti (12 GB): native in-process `vllm.LLM`
    (Continuous Batching + PagedAttention + CUDA Graphs) or `torch.compile` (Inductor + Triton).
  - Windows with RTX 4060 (8 GB) or multi-machine setups: optional `--vllm-url` pointing to a vLLM
    OpenAI-compatible server on WSL2/LAN (e.g. RTX 3090), or graceful fallback to fast `bf16` HF.

Every backend returns exact `(token_ids, hit_eos, text)` triples compatible with `benchmark_loop.py`
and preserves zero-BPE-drift token IDs whenever the engine exposes them directly (in-process vLLM & HF).
"""
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import torch


def has_vllm() -> bool:
    return importlib.util.find_spec("vllm") is not None


def has_triton() -> bool:
    return importlib.util.find_spec("triton") is not None


def detect_day_backend(requested: str = "auto", vllm_url: str = "", dev=None) -> str:
    """Resolve the best available Day generation backend cleanly without crashing on Windows/CPU."""
    req = (requested or "auto").strip().lower()
    is_cuda = (dev is not None and dev.type == "cuda") or (dev is None and torch.cuda.is_available())
    if vllm_url and req in ("auto", "vllm_http", "vllm"):
        return "vllm_http"
    if req == "vllm":
        if not is_cuda or not has_vllm():
            raise RuntimeError(
                "Requested --day-backend vllm, but `vllm` + CUDA is not available in this Python environment. "
                "Install vllm on Linux/WSL2 (RTX 3090/3080Ti), pass --vllm-url http://<host>:8000/v1, or use --day-backend auto."
            )
        return "vllm"
    if req == "compile":
        return "compile"
    if req == "hf":
        return "hf"
    # auto: prefer in-process vLLM on Linux+CUDA when installed, otherwise fast bf16 HF
    if is_cuda and has_vllm():
        return "vllm"
    return "hf"


def maybe_compile_host(model, mode: str = "default", log=None):
    """Apply `torch.compile` to `model.model` when supported (Linux + Triton on RTX 3090/3080Ti/4060).

    Uses `dynamic=True` to avoid repeated recompilations across variable prompt/generation lengths.
    Falls back gracefully on Windows or environments without Triton/Inductor.
    """
    _log = log or (lambda m: None)
    if not hasattr(torch, "compile"):
        _log("  [torch.compile] skipped (PyTorch < 2.0)")
        return model, False
    is_cuda = next(model.parameters()).device.type == "cuda"
    if is_cuda and not has_triton():
        _log("  [torch.compile] skipped (Triton not installed in this environment; works on Linux/WSL2 RTX 3090/3080Ti)")
        return model, False
    if sys.platform == "win32" and is_cuda:
        _log("  [torch.compile] skipped on native Windows CUDA (Inductor/Triton requires Linux/WSL2)")
        return model, False
    try:
        model.model = torch.compile(model.model, mode=mode, dynamic=True)
        _log(f"  [torch.compile] compiled model.model (mode={mode}, dynamic=True)")
        return model, True
    except Exception as e:
        _log(f"  [torch.compile] fallback to eager ({type(e).__name__}: {e})")
        return model, False


def _vllm_gpu_mem_util(dev=None) -> float:
    if not torch.cuda.is_available():
        return 0.80
    vram_gb = torch.cuda.get_device_properties(0 if dev is None else dev).total_memory / 1e9
    if vram_gb >= 20.0:  # RTX 3090 / 4090 (24 GB)
        return 0.85
    if vram_gb >= 11.0:  # RTX 3080 Ti (12 GB)
        return 0.80
    return 0.75          # 8 GB class


def _shutdown_vllm(llm):
    """Release 100% of vLLM GPU memory cleanly before resuming PyTorch Trace/Sleep."""
    try:
        # V1 multiprocess engine: shutting the EngineCore child down returns ALL of its GPU memory (in WSL an
        # in-process engine never does).
        core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "model_executor"):
            ex = llm.llm_engine.model_executor
            if hasattr(ex, "shutdown"):
                ex.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class VLLMResidentSession:
    """Keeps one in-process `vllm.LLM` engine resident across greedy + sampling + projection calls,
    then releases 100% of VRAM on `.close()` / context exit.

    Supports both vLLM v0.4–v0.5 (`prompt_token_ids=`) and v0.6–v0.8+ (`TokensPrompt`).
    """

    def __init__(self, model_path: str, dtype: str = "bfloat16", max_model_len: int = 2048,
                 gpu_memory_utilization: float = None, enforce_eager: bool = False, log=None,
                 max_num_batched_tokens: int = None, max_num_seqs: int = None):
        import os
        if sys.platform != "win32":
            # Prevent Windows repo-local `runs/.triton` or `CC=...tcc.exe` from leaking into spawned vLLM workers
            sys.path[:] = [p for p in sys.path if not p.replace("\\", "/").endswith("/runs/.triton")]
            if os.environ.get("CC", "").lower().endswith(".exe"):
                os.environ.pop("CC", None)
        from vllm import LLM
        self.model_path = str(model_path)
        self.log = log or (lambda m: None)
        util = _vllm_gpu_mem_util() if gpu_memory_utilization is None else float(gpu_memory_utilization)
        # WSL2 CUDA Graph capture inside vLLM EngineCore fails with `expandable_segments:True` (cuMemMap).
        # Temporarily clear it while spawning vLLM, then restore for the parent PyTorch Sleep allocator!
        prev_alloc_conf = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        try:
            self.llm = LLM(
                model=self.model_path,
                dtype=dtype,
                max_model_len=max_model_len,
                max_num_batched_tokens=(int(max_num_batched_tokens) if max_num_batched_tokens
                                        else max(int(max_model_len), 2048)),
                **({"max_num_seqs": int(max_num_seqs)} if max_num_seqs else {}),
                gpu_memory_utilization=util,
                enforce_eager=enforce_eager,
                trust_remote_code=False,
            )
        finally:
            if prev_alloc_conf is not None:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = prev_alloc_conf
        self.log(f"  [vLLM loaded] {Path(self.model_path).name} (dtype={dtype}, gpu_util={util:.2f})")

    def generate_from_token_ids(self, prompt_token_ids: list, max_new_tokens: int,
                                eos_token_id: int, n: int = 1, temperature: float = 0.0,
                                top_p: float = 0.95, seed: int = 0):
        """Generate `n` completions per prompt with Continuous Batching, returning exact token IDs.

        Returns list of length `len(prompt_token_ids)`, each entry a list of `n` tuples:
            `(seq_with_eos_if_stopped, hit_eos, text)`
        """
        from vllm import SamplingParams
        if not prompt_token_ids:
            return []
        sp = SamplingParams(
            n=int(n),
            temperature=float(temperature),
            top_p=1.0 if temperature == 0.0 else float(top_p),
            repetition_penalty=1.0,
            max_tokens=int(max_new_tokens),
            stop_token_ids=[int(eos_token_id)],
            include_stop_str_in_output=False,
            seed=int(seed),
        )
        try:
            from vllm.inputs import TokensPrompt
            inputs = [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_token_ids]
            outputs = self.llm.generate(inputs, sp, use_tqdm=False)
        except (ImportError, TypeError):
            outputs = self.llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=sp, use_tqdm=False)

        results = []
        for req_out in outputs:
            row = []
            for comp in req_out.outputs:
                tids = list(comp.token_ids)
                hit_eos = (comp.finish_reason == "stop") or (eos_token_id in tids)
                if eos_token_id in tids:
                    tids = tids[:tids.index(eos_token_id) + 1]
                elif hit_eos:
                    tids = tids + [int(eos_token_id)]
                row.append((tids, bool(hit_eos), comp.text.strip()))
            results.append(row)
        return results

    def close(self):
        if getattr(self, "llm", None) is not None:
            _shutdown_vllm(self.llm)
            self.llm = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def vllm_http_generate(vllm_url: str, model_name: str, raw_prompts: list, tok, eos_token_id: int,
                       max_new_tokens: int, n: int = 1, temperature: float = 0.0, top_p: float = 0.95,
                       seed: int = 0, api_key: str = "", max_workers: int = 16, timeout: float = 120.0):
    """Concurrent OpenAI-compatible `/completions` client for a vLLM server (WSL2 / LAN RTX 3090 / 3080 Ti).

    Uses pure Python stdlib (`urllib.request` + `ThreadPoolExecutor`) so Windows hosts can offload Day
    and Teacher generation to a Linux/WSL2 vLLM server with zero local VRAM consumption.
    Returns `list[list[(seq_ids, hit_eos, text)]]` matching `VLLMResidentSession.generate_from_token_ids`.
    """
    if not raw_prompts:
        return []
    base = vllm_url.rstrip("/")
    endpoint = base if base.endswith("/completions") else f"{base}/completions"
    stop_str = tok.decode([eos_token_id], skip_special_tokens=False)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _call_one(idx_prompt):
        idx, p_txt = idx_prompt
        payload = {
            "model": model_name,
            "prompt": p_txt,
            "max_tokens": int(max_new_tokens),
            "n": int(n),
            "temperature": float(temperature),
            "top_p": 1.0 if temperature == 0.0 else float(top_p),
            "seed": int(seed + idx),
            "stop": [stop_str] if stop_str else None,
        }
        if payload["stop"] is None:
            payload.pop("stop")
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = sorted(data.get("choices", []), key=lambda c: c.get("index", 0))
        row = []
        for ch in choices:
            txt = (ch.get("text") or "").strip()
            hit_eos = (ch.get("finish_reason") == "stop")
            tids = tok.encode(txt, add_special_tokens=False)
            if hit_eos:
                tids = tids + [int(eos_token_id)]
            row.append((tids, bool(hit_eos), txt))
        return idx, row

    out = [None] * len(raw_prompts)
    workers = max(1, min(int(max_workers), len(raw_prompts)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, row in ex.map(_call_one, enumerate(raw_prompts)):
            out[idx] = row
    return out

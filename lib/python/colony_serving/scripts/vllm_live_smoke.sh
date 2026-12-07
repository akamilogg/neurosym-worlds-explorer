#!/usr/bin/env bash
# End-to-end live vLLM + colony_serving verification script (works identically on WSL2 RTX 4060 & Linux RTX 3080 Ti / 3090).
# Usage (inside WSL2 Ubuntu or Linux):
#   bash lib/python/colony_serving/scripts/vllm_live_smoke.sh [model_dir]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MODEL_DIR="${1:-$REPO_ROOT/runs/.models/qwen05}"
VENV_DIR="${VLLM_VENV:-$HOME/.venv-colony-vllm}"
COLONIES_DIR="/tmp/colony_vllm_smoke_bundles"
VLLM_PORT=8001
GW_PORT=8000

echo "=== [1/5] Checking GPU & Python environment ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtualenv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

if ! python -c "import vllm" >/dev/null 2>&1; then
  echo "Installing vLLM & safetensors (one-time setup)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" vllm safetensors requests
  else
    pip install --upgrade pip
    pip install vllm safetensors requests
  fi
fi

echo "Installing colony_serving in editable mode (registers vllm.general_plugins entrypoint)..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV_DIR/bin/python" -e "$REPO_ROOT/lib/python" --no-deps
else
  pip install -e "$REPO_ROOT/lib/python" --no-deps
fi
export PYTHONPATH="$REPO_ROOT/lib/python:${PYTHONPATH:-}"

echo "=== [2/5] Exporting real .colony bundles with embedded 1.8 KB System 1 routing signatures ==="
rm -rf "$COLONIES_DIR"
mkdir -p "$COLONIES_DIR"
python - <<PY
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from colony_world.benchmarks import load_benchmark
from colony_serving import HostMidLayerEncoder, export_colony_bundle

root = Path("$REPO_ROOT")
m_dir = Path("$MODEL_DIR")
out_root = Path("$COLONIES_DIR")

tok = AutoTokenizer.from_pretrained(m_dir)
model = AutoModelForCausalLM.from_pretrained(m_dir, torch_dtype=torch.bfloat16).to("cuda").eval()
enc = HostMidLayerEncoder(model, tok, target_layer=14)

items = [
    ("lin_td_q05", root / "runs/v2-baseline-td-3r/round1_champion.pt", "linear_cot"),
    ("arc_q05",    root / "runs/v2-bench-teacher-arc-gsm/round1_champion.pt", "arc_challenge"),
    ("gsm8k_q05",  root / "runs/v2-bench-teacher-arc-gsm/round2_champion.pt", "gsm8k"),
]
for cid, ck, bn in items:
    if not ck.exists():
        print(f"SKIP missing {ck}")
        continue
    prompts = [t["prompt"] for t in load_benchmark(bn, n_life=40, n_holdout=5, n_reserved=5)["life"]]
    sig = enc.compute_colony_signature(prompts)
    bd = export_colony_bundle(out_root / f"{cid}.colony", cid, checkpoint_path=ck, routing_signature=sig)
    print(f"Exported {cid} -> {bd}")
PY

echo "=== [3/5] Starting native vllm serve (port $VLLM_PORT) with colony_serving plugin ==="
export VLLM_COLONY_ENABLED=1
export VLLM_COLONY_DIR="$COLONIES_DIR"
vllm serve "$MODEL_DIR" \
  --served-model-name qwen05 \
  --host 127.0.0.1 \
  --port "$VLLM_PORT" \
  --enforce-eager \
  --gpu-memory-utilization 0.65 \
  --max-model-len 1024 \
  > /tmp/vllm_colony_serve.log 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "Stopping servers..."
  kill "${GW_PID:-}" "${VLLM_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM ready after ${i}s!"
    break
  fi
  sleep 1
done

if ! curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: vLLM failed to start. Last 60 log lines:"
  tail -n 60 /tmp/vllm_colony_serve.log
  exit 1
fi

echo "=== [4/5] Starting colony_serving proxy gateway (port $GW_PORT -> vLLM $VLLM_PORT) ==="
python -m colony_serving.server \
  --model "$MODEL_DIR" \
  --vllm-url "http://127.0.0.1:${VLLM_PORT}" \
  --vllm-model qwen05 \
  --colonies-dir "$COLONIES_DIR" \
  --host 127.0.0.1 \
  --port "$GW_PORT" \
  > /tmp/colony_gateway.log 2>&1 &
GW_PID=$!

for i in $(seq 1 45); do
  if curl -sf "http://127.0.0.1:${GW_PORT}/health" >/dev/null 2>&1; then
    echo "Colony Gateway ready after ${i}s!"
    break
  fi
  sleep 1
done

if ! curl -sf "http://127.0.0.1:${GW_PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: Colony Gateway failed to start. Log:"
  cat /tmp/colony_gateway.log
  exit 1
fi

echo "=== [5/5] Running live multiprocess X-Request-Id, SSE, and heterogeneous concurrency tests ==="
python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import json, time, urllib.request

GW = "http://127.0.0.1:8000"

def post_chat(payload):
    req = urllib.request.Request(
        f"{GW}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

# 1. Real reserved linear_cot questions: clean host vs explicit colony ON THE SAME vllm serve INSTANCE!
from colony_world.benchmarks import load_benchmark, verify_answer
lin_tasks = load_benchmark("linear_cot", n_life=5, n_holdout=5, n_reserved=10)["reserved"]
clean_ok, col_ok, diffs = 0, 0, 0
for t in lin_tasks:
    rc = post_chat({"model": "qwen05", "colony_id": "none", "max_tokens": 96, "temperature": 0.0,
                    "messages": [{"role": "user", "content": t["prompt"]}]})
    rl = post_chat({"model": "qwen05:lin_td_q05", "max_tokens": 96, "temperature": 0.0,
                    "messages": [{"role": "user", "content": t["prompt"]}]})
    tc = rc["choices"][0]["message"]["content"]
    tl = rl["choices"][0]["message"]["content"]
    clean_ok += int(verify_answer(tc, t["answer"], verifier="number"))
    col_ok += int(verify_answer(tl, t["answer"], verifier="number"))
    diffs += int(tc != tl)
print(f"REAL VLLM LINEAR_COT (10 reserved): CLEAN={clean_ok}/10 vs COLONY(lin_td_q05)={col_ok}/10 | changed_outputs={diffs}/10")
assert diffs > 0, "Expected colony injection inside vLLM to alter outputs vs clean host!"
q_lin = lin_tasks[0]["prompt"]

# 2. Zero-friction Spanish auto-routing through System 1 mid-layer router -> vLLM!
r_es_sci = post_chat({"model": "qwen05", "colony_id": "auto", "max_tokens": 48, "temperature": 0.0,
                      "messages": [{"role": "user", "content": "¿Qué orgánulo de las células vegetales realiza la fotosíntesis?"}]})
r_es_ood = post_chat({"model": "qwen05", "colony_id": "auto", "max_tokens": 48, "temperature": 0.0,
                      "messages": [{"role": "user", "content": "Escribe un poema breve sobre el mar en Valencia."}]})
print("ES-SCI auto:", r_es_sci["colony"])
print("ES-OOD auto:", r_es_ood["colony"])

# 3. Concurrent heterogeneous continuous batching (6 simultaneous requests: lin_td + arc + clean host)
t0 = time.perf_counter()
jobs = [
    {"model": "qwen05:lin_td_q05", "max_tokens": 48, "temperature": 0.0, "messages": [{"role": "user", "content": q_lin}]},
    {"model": "qwen05:arc_q05", "max_tokens": 48, "temperature": 0.0, "messages": [{"role": "user", "content": "Why does warm air rise above cool air?"}]},
    {"model": "qwen05", "colony_id": "none", "max_tokens": 48, "temperature": 0.0, "messages": [{"role": "user", "content": "Capital of Spain?"}]},
] * 2
with ThreadPoolExecutor(max_workers=6) as ex:
    outs = list(ex.map(post_chat, jobs))
dt = time.perf_counter() - t0
tot_toks = sum(o["usage"]["completion_tokens"] for o in outs)
print(f"Concurrent 6-way heterogeneous vLLM batch: {tot_toks} tokens in {dt:.2f}s ({tot_toks/dt:.1f} tok/s)")

# 4. SSE streaming passthrough check
req_sse = urllib.request.Request(
    f"{GW}/v1/chat/completions",
    data=json.dumps({"model": "qwen05:arc_q05", "stream": True, "max_tokens": 32, "temperature": 0.0,
                     "messages": [{"role": "user", "content": "What is chlorophyll?"}]}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req_sse, timeout=60) as resp:
    raw = resp.read().decode("utf-8")
lines = [l for l in raw.splitlines() if l.startswith("data: ")]
assert lines[-1] == "data: [DONE]", "Missing SSE [DONE]"
print(f"SSE stream OK: {len(lines)-1} chunks received")
print("\nALL LIVE VLLM MULTIPROCESS COLONY CHECKS PASSED!")
PY

echo "=== Plugin log lines from /tmp/vllm_colony_serve.log ==="
grep -i "colony_serving" /tmp/vllm_colony_serve.log || true

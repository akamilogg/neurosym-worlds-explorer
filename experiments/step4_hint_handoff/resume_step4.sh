#!/usr/bin/env bash
# Reproducible resume script for Step 4 (Hint-Guided Self-Play + partial_mode="tanh_fail").
# Automatically skips any seed that already has `<OUT_DIR>/<arm>/s<seed>/done.json`.
#
# Usage (Linux / WSL2):
#   OUT_DIR=/path/to/step4_out HOST_MODEL=/path/to/Qwen2.5-1.5B-Instruct PY=python3 \
#     bash experiments/step4_hint_handoff/resume_step4.sh
#
# Optional: set RUN_EVAL=1 to also run full blind evaluation (1,319 gsm8k_calc + blind benchmarks)
# right after training finishes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/lib/python${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-/root/.venv-colony-vllm/bin/python}"
OUT_DIR="${OUT_DIR:-/mnt/e/neurosym-runs/v2-calc-5seed-hint}"
HOST_MODEL="${HOST_MODEL:-/root/.models/qwen15}"
SEEDS="${SEEDS:-200 201 202 203 204}"
RUN_EVAL="${RUN_EVAL:-0}"

mkdir -p "$OUT_DIR"

# Seed OUT_DIR with the tracked 560 KB harvest.pt + base_hold.json if not already present
# (avoids re-downloading or re-running Qwen2.5-7B-AWQ; trace_pool_b15.pt regenerates in ~35s).
for fname in harvest.pt harvest_stats.json base_hold.json; do
  if [ ! -f "$OUT_DIR/$fname" ] && [ -f "$SCRIPT_DIR/$fname" ]; then
    cp "$SCRIPT_DIR/$fname" "$OUT_DIR/$fname"
    echo "[Init] Copied $fname -> $OUT_DIR/$fname"
  fi
done

run_one() {
  local mode="$1"
  local sub="$2"
  local seed="$3"
  if [ -f "$OUT_DIR/$sub/s$seed/done.json" ]; then
    echo "[Skip] $sub/s$seed already has done.json"
    return 0
  fi
  echo "============================================================"
  echo "[LAUNCH] mode=$mode subdir=$sub seed=$seed ($(date '+%H:%M:%S'))"
  echo "============================================================"
  "$PY" -m colony_world.tools.hint_distill_experiment "$OUT_DIR" \
    --phase train \
    --host-model "$HOST_MODEL" \
    --hint-max-bifs 15 --hint-min-margin -10.0 \
    --pool-mode "$mode" \
    --partial-mode tanh_fail --margin-tau 0.35 --ticks 3000 \
    --subdir "$sub" \
    --seeds "$seed"
}

for S in $SEEDS; do
  run_one both     armB_tanh  "$S"
  run_one own_only armA1_tanh "$S"
done

echo "=== STEP 4 TRAINING COMPLETE ($(date '+%H:%M:%S')) ==="

if [ "$RUN_EVAL" = "1" ]; then
  echo "=== RUNNING FULL BLIND EVAL (armA1_tanh & armB_tanh) ==="
  RUNS_A1=""
  RUNS_B=""
  for S in $SEEDS; do
    RUNS_A1="${RUNS_A1:+$RUNS_A1,}s${S}=$OUT_DIR/armA1_tanh/s${S}"
    RUNS_B="${RUNS_B:+$RUNS_B,}s${S}=$OUT_DIR/armB_tanh/s${S}"
  done

  "$PY" -m colony_world.tools.eval_5seed_calc \
    "$OUT_DIR/eval_armA1_tanh" \
    --runs "$RUNS_A1" \
    --host-model "$HOST_MODEL"

  "$PY" -m colony_world.tools.eval_5seed_calc \
    "$OUT_DIR/eval_armB_tanh" \
    --runs "$RUNS_B" \
    --host-model "$HOST_MODEL"
fi

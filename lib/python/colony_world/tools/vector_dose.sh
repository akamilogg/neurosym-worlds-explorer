#!/usr/bin/env bash
# Run from the repository root under Linux / WSL with the local HF Qwen2.5-1.5B-Instruct.
set -euo pipefail
export PYTHONPATH=lib/python TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
P=${PY:-python}
MODEL=${MODEL:-runs/.models/qwen15}
OUT=${OUT:-runs/dose-dec12-replay}
if [[ -e "$OUT" ]]; then
    echo "Choose a new OUT directory for an independent run." >&2
    exit 1
fi
mkdir -p "$OUT"
run_trial() {
    "$P" -u -m colony_world.tools.vector_scale_trials --model "$MODEL" --out "$OUT/raw" --fit "$OUT/fit" "$@"
}
run_trial gsm8k:0:192:192:ev:0,1,1.5,2,3,0.5,-1,1.25,1.75,2.5 \
    gsm8k:0:192:192:random:1,2 \
    gsm8k:0:192:192:sft:1 \
    gsm8k:0:192:192:ev_sftnorm:1 \
    gsm8k:0:192:192:sft_evnorm:1
run_trial gsm8k:192:1127:192:ev:1,2,0 \
    C:0:500:0:ev:0,1,2,3 \
    arc_challenge:0:150:0:ev:0,1,2,3 \
    linear_cot:0:192:0:ev:0,1,2,3
run_trial equations:0:192:192:ev:0,1,2 \
    gsm8k:0:96:192:ev:0,1,2 \
    steps:0:96:192:ev:0,1,2 \
    gsm8k:0:96:768:ev:0,1,2 \
    steps:0:96:768:ev:0,1,2
"$P" -u -m colony_world.tools.vector_refit --model "$MODEL" --out "$OUT/fit"
run_trial gsm8k:0:192:192:ev_cap2:1 \
    gsm8k:0:192:192:sft:2 \
    gsm8k:0:192:192:fit_adam_all:1 \
    gsm8k:0:192:192:fit_es_all:1 \
    gsm8k:0:192:192:fit_random_all:1 \
    gsm8k:0:192:192:fit_colony_all:1 \
    gsm8k:0:192:192:fit_adam_rescue:1 \
    gsm8k:0:192:192:fit_es_rescue:1 \
    gsm8k:0:192:192:fit_random_rescue:1 \
    gsm8k:0:192:192:fit_colony_rescue:1 \
    equations:0:96:192:ev:0,1,2 equations:0:96:768:ev:0,1,2
"$P" -u -m colony_world.tools.vector_match --model "$MODEL" --out "$OUT/fit"
run_trial gsm8k:0:192:192:fit_match_A100d:1 gsm8k:0:192:192:fit_match_A101d:1 gsm8k:0:192:192:fit_match_B100d:1 gsm8k:0:192:192:fit_match_B101d:1 gsm8k:0:192:192:fit_match_R8:1 gsm8k:0:192:192:fit_match_mix:1 \
    calc:0:192:192:ev:0,1,2
run_trial gsm8k:192:1127:192:fit_match_A100d:1 gsm8k:192:1127:192:fit_match_mix:1 calc:192:1127:192:ev:0
if [[ -n "${TEACHER:-}" ]]; then
    for stage in generate fit; do
        "$P" -u -m colony_world.tools.vector_teacher "$stage" --model "$MODEL" --teacher "$TEACHER" --out "$OUT/fit"
    done
    run_trial gsm8k:0:192:192:fit_own_paired:1 gsm8k:0:192:192:fit_teacher_paired:1 gsm8k:0:192:192:fit_own_matched:1 gsm8k:0:192:192:fit_teacher_matched:1
fi
"$P" -m colony_world.tools.vector_dose_report --raw "$OUT/raw" --export "$OUT/ensayos.json"

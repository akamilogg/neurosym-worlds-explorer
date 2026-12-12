#!/bin/bash
# A/B: does a bigger teacher give the colony a better direction than the host's own rescues?
# One fresh colony (no starting stack), gsm8k only, one night, same slices and seeds. A = own samples only;
# B = Qwen2.5-7B in project + steps with the relaxed teacher filter. Then each colony on the full gsm8k test.
# Run from the repo root (WSL). Env: DISC=1 trains on rescues only (--discovered-only); SEEDS ("100 101"); PY; HOST_VLLM;
# TEACHER; BASE_EVAL (an earlier gsm8k_prefix_eval dir whose R0 passes are reused).
export PYTHONPATH=lib/python VLLM_LOGGING_LEVEL=WARNING
P=${PY:-python}; export HOST_VLLM=${HOST_VLLM:-runs/.models/qwen15}; TEACHER=${TEACHER:-runs/.models/qwen7b-awq}
SEEDS=${SEEDS:-100 101}; BASE_EVAL=${BASE_EVAL:-runs/gsm8k_full_prefix_eval}
TAG=ab; DISC_ARG=""
[ "${DISC:-0}" = 1 ] && { TAG=ab-disc; DISC_ARG="--discovered-only"; }
RUN=runs/ab-gsm8k; [ "$TAG" = ab-disc ] && RUN=runs/ab-gsm8k-disc
COMMON="--rounds gsm8k --always C --zero-shot-probes svamp,arc_easy,arc_challenge --stack-budget sqrt --stack-cap-max 3.0 --n-life 120 --min-discoveries 24 --max-life 340 --n-life-c 160 --n-holdout 80 --n-reserved 150 --n-reserved-c 250 --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --margin-cutoff 1.5 --max-steps 12 --rehearsal-cap 64 --mode live --worlds 12 --ticks 3000 --batch 28 --step-decay 0.5 --step-credit 0.5 --anneal-credit --anneal-floor 0.15 --prefix-credit --margin-tau 1.0 --channel-credit 0.4 --damage-mult 1.0 --margin-noise 0.1 --prio-temp 1.5 --learn lamarck --verify-scales 0.5,0.8,1.0 --top-k-verify 4 --resume-life-offset 4920 --resume-holdout-offset 20 --day-backend hf --host-model runs/.models/qwen15 --safeguard-only --fresh-life-slices --fresh-holdout-slices --day-hook fused $DISC_ARG --beta 0.04 --pca-k 8 --gen-backend vllm --gen-model-path $HOST_VLLM"
TEACH="--teacher-model $TEACHER --teacher-rounds 1 --teacher-mode project --proj-prompt steps --teacher-max-bifs 15 --teacher-min-margin -10 --drop-bare-teacher --proj-samples 3"
for S in $SEEDS; do
  echo "=== ARM A seed $S"; $P -m colony_world.tools.benchmark_loop $RUN-A-s$S $COMMON --seed $S || exit 1
  echo "=== ARM B seed $S"; $P -m colony_world.tools.benchmark_loop $RUN-B-s$S $COMMON $TEACH --seed $S || exit 1
done
for S in $SEEDS; do for R in A-s$S B-s$S; do
  [ -f $RUN-$R/round1_champion.pt ] || { echo "=== NO CHAMPION $R"; continue; }
  O=runs/gsm8k_full_prefix_eval_$TAG-$R; mkdir -p $O
  if [ -f $BASE_EVAL/host.json ] && [ ! -f $O/host.json ]; then
    $P -c "import json,sys; h=json.load(open(sys.argv[1],encoding='utf-8')); json.dump({k:v for k,v in h.items() if k.startswith('R0|')},open(sys.argv[2],'w',encoding='utf-8'))" $BASE_EVAL/host.json $O/host.json
  fi
  echo "=== EVAL $R"; OUT=$O STACK_DIRS=$RUN-$R PREFIXES=0,1 $P -m colony_world.tools.gsm8k_prefix_eval host || exit 1
done; done
echo "=== AB DONE"

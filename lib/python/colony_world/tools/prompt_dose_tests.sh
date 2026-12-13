#!/bin/bash
# The colonies of INFORME-RESCATES-VS-MAESTRO.md, measured from the repo: those of ab_gsm8k.sh (DISC=1) under other prompts, and their fixed mean vector at many doses.
#   prompts  full gsm8k test with the standard, the free (no "Be concise") and the bare prompt (vLLM, live colony)
#   sweep    400 gsm8k train questions no colony used, doses -4..12, random control; then 5 side tasks
#   confirm  full gsm8k test at the dose chosen in the sweep (fixed vector, HF)
#   vllm     the live colonies at several doses in vLLM, full gsm8k test (~12 min on an RTX 4060)
#   stacks   1 pass of the older results: stacks R8 and R13 (3B, 7B hybrid, 7B project) and the all-traces A/B colonies (~15 min)
#   calc     host and the two own-rescue colonies with "Show your calculations." before the concise prompt, 2 passes (~25 min)
# Run from the repo root (WSL): prompt_dose_tests.sh [vllm|calc|stacks|prompts|sweep|confirm ...]. Env: PY; HOST_VLLM. Finished work is skipped.
# The colonies and their vectors are versioned in $C, so nothing has to be trained first.
export PYTHONPATH=lib/python VLLM_LOGGING_LEVEL=WARNING HOST_VLLM=${HOST_VLLM:-runs/.models/qwen15}
P=${PY:-python}; C=resultados/rescates-vs-maestro/colonias; V="$P -m colony_world.tools.vector_dose runs/vector_dose"
A="--colony A100d=$C/A100d"; ALL="$A --colony A101d=$C/A101d --colony B100d=$C/B100d --colony B101d=$C/B101d"
ev(){ echo "=== $1 $2"; PASSES=on1,off1 PROTOCOL=$1 OUT=runs/gsm8k_prompts/$1-$2 STACK_DIRS=$4 PREFIXES=$3 $P -m colony_world.tools.gsm8k_prefix_eval host || exit 1; }
dose(){ echo "=== vllm $1 doses $3"; PASSES=on1 MAX_NEW=512 DOSES=$3 OUT=runs/vllm_dose/$1 STACK_DIRS=$C/$1 PREFIXES=$2 $P -m colony_world.tools.gsm8k_prefix_eval host || exit 1; }
calc(){ echo "=== calc $1 doses $3"; PASSES=on1,off1 PROTOCOL=calc MAX_NEW=512 DOSES=$3 OUT=runs/vllm_calc/$1 STACK_DIRS=$C/$1 PREFIXES=$2 $P -m colony_world.tools.gsm8k_prefix_eval host || exit 1; }
J=$C/pilas/v2-joint; R8=$J-multidomain-6n-q15,$J-resume-teacher3b-6n-q15
stack(){ echo "=== stack $1 prefixes $2"; PASSES=on1 OUT=runs/stacks/$1 STACK_DIRS=$3 PREFIXES=$2 $P -m colony_world.tools.gsm8k_prefix_eval host || exit 1; }
mkdir -p runs/vector_dose; cp -n $C/vector_*.pt runs/vector_dose/
for PHASE in ${@:-vllm prompts sweep confirm}; do case $PHASE in
  vllm) dose A100d 0,1 1,2,3,4; dose A101d 1 1,3; dose B100d 1 1,12; dose B101d 1 1,12 ;;
  calc) calc A100d 0,1 1,2,3; calc A101d 1 1,2,3 ;;
  stacks) stack 3B 0,8,13 $R8,$J-resume-vllm-6n-q15,$J-resume-vllm-6n-q15-night6; stack 7Bh 13 $R8,$J-resume-teacher7b-6n-q15
    stack 7Bp 13 $R8,$J-resume-teacher7b-proj-6n-q15; for k in A100 A101 B100 B101; do stack $k 1 $C/$k; done ;;
  prompts) for p in std free bare; do ev $p A100d 0,1 $C/A100d; done; ev std A101d 1 $C/A101d ;;
  sweep)
    $V $ALL --live --doses A100d:0,1,2,3,4,6 --doses random:3,6 --doses A101d:1,2,3,4 --doses B100d:1,4,8,12,16 \
      --doses B101d:1,4,8,12,16 --doses A100d:0.25,0.5,0.75,1.5,2.5,3.5,5,8,12 --doses A100d:-0.5,-1,-2,-4 \
      --doses A101d:0.5,1.5,2.5,6 --doses random:1,8,12 || exit 1
    $V $A --doses A100d:0,1,2,3,4,6 --doses random:3 --tasks commonsense_qa,openbookqa,arc_challenge,svamp,gsm8k_std || exit 1 ;;
  confirm)
    $V $ALL --split test --n 1319 --doses A100d:0,1,3 --doses A101d:1,3 --doses random:3 --doses B101d:12 || exit 1
    $V $A --split test --n 1319 --tasks gsm8k_std --doses A100d:0,3 || exit 1 ;;
  *) echo "unknown phase $PHASE"; exit 1 ;;
esac; done
echo "=== DONE"

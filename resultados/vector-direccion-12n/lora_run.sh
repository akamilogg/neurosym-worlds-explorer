#!/bin/bash
# LoRA (peft) and gradient-trained vector on the 12 nights' Day traces, chosen on holdout, then every test set paired
# with host, 12-night stack and the evolved (learned) vector.
set -e
cd /mnt/d/AntigravityWorkspace/neurosym-worlds-explorer
export PYTHONPATH=lib/python
PY=/home/camilo/.venv-colony-vllm/bin/python
T=lib/python/colony_world/tools
OUT=runs/lora-baseline
STACK=runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15
TASKS=gsm8k:1319,linear_cot:1000,commonsense_qa:1221,openbookqa:500,C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319

[ -f $OUT/train_lora.json ] && grep -q '"best"' $OUT/train_lora.json || \
  $PY -u $T/lora_train.py $OUT --mode lora --epochs 3 --lr 2e-4 > $OUT/train_lora.log 2>&1
[ -f $OUT/train_vector.json ] && grep -q '"best"' $OUT/train_vector.json || \
  $PY -u $T/lora_train.py $OUT --mode vector --epochs 3 --lr 1e-2 > $OUT/train_vector.log 2>&1

# host, stack and evolved vector on the trained tasks' test sets not measured before
[ -f $OUT/constant_transfer_trained3.json ] || \
  $PY -u $T/constant_direction_transfer.py $OUT --stack $STACK \
      --tasks linear_cot:1000,commonsense_qa:1221,openbookqa:500 --variants host,stack,constant --tag trained3 \
      > $OUT/eval_trained3.log 2>&1

REFS=runs/constant-transfer/constant_transfer_stack12n.json,$OUT/constant_transfer_trained3.json
BEST_LORA=$($PY -c 'import json; print(json.load(open("runs/lora-baseline/train_lora.json"))["best"]["file"])')
BEST_VEC=$($PY -c 'import json; print(json.load(open("runs/lora-baseline/train_vector.json"))["best"]["file"])')
echo "best lora $BEST_LORA; best vector $BEST_VEC" > $OUT/best.txt

$PY -u $T/constant_direction_transfer.py $OUT --lora $BEST_LORA --tasks $TASKS --variants constant --label lora \
    --ref-json $REFS --tag lora > $OUT/eval_lora.log 2>&1
$PY -u $T/constant_direction_transfer.py $OUT --vectors $BEST_VEC --tasks $TASKS --variants constant --label sft_vec \
    --ref-json $REFS --tag sft_vec > $OUT/eval_sft_vec.log 2>&1
echo done >> $OUT/best.txt

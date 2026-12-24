#!/usr/bin/env bash
set -euo pipefail

PY="/home/ubuntu/miniforge3/envs/mlip_ts/bin/python"
WORK="/home/ubuntu/dmy/stage4_single_ft"
LISIPS="/home/ubuntu/dmy/recheck_1224/lisips_val_150.extxyz"
PET_CKPT="/home/ubuntu/.cache/huggingface/hub/models--lab-cosmo--upet/snapshots/ee840128e3f6d8bf1bc47963950939174643ee41/models/pet-omat-s-v1.0.0.ckpt"

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONNOUSERSITE=1

cd "$WORK"

echo "=== [EXP 1] pet_omat_s zero-shot eval ==="
date -Is
"$PY" stage4_02_eval_all_benchmarks.py \
  --model-type pet_omat_s \
  --tag pet_omat_s_zs \
  --ckpt "$PET_CKPT" \
  --project-root /home/ubuntu/dmy \
  --lisips "$LISIPS" \
  --device cuda

echo "=== [EXP 2] MACE-OMAT-0 baseline_fullz FT + eval ==="
date -Is
"$PY" stage4_01_mace_antiforget_ft.py \
  --mode baseline_fullz \
  --project-root /home/ubuntu/dmy \
  --python-exe "$PY"
CKPT2="$("$PY" -c "import json; print(json.load(open('out_stage4_ft/baseline_fullz/stage4_ft_meta.json'))['checkpoint'])")"
echo "baseline_fullz ckpt: $CKPT2"
"$PY" stage4_02_eval_all_benchmarks.py \
  --model-type mace_ckpt \
  --tag s4_baseline_fullz \
  --ckpt "$CKPT2" \
  --project-root /home/ubuntu/dmy \
  --lisips "$LISIPS" \
  --device cuda

echo "=== [EXP 3] MACE-OMAT-0 low_lr_short (freeze=1) FT + eval ==="
date -Is
"$PY" stage4_01_mace_antiforget_ft.py \
  --mode low_lr_short \
  --project-root /home/ubuntu/dmy \
  --python-exe "$PY"
CKPT3="$("$PY" -c "import json; print(json.load(open('out_stage4_ft/low_lr_short/stage4_ft_meta.json'))['checkpoint'])")"
echo "low_lr_short ckpt: $CKPT3"
"$PY" stage4_02_eval_all_benchmarks.py \
  --model-type mace_ckpt \
  --tag s4_low_lr_short \
  --ckpt "$CKPT3" \
  --project-root /home/ubuntu/dmy \
  --lisips "$LISIPS" \
  --device cuda

echo "=== ALL 3 EXPERIMENTS DONE ==="
date -Is

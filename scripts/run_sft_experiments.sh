#!/usr/bin/env bash
# Second round: a short SFT warm start (50 demos, ~1 min), then GRPO from it, one GPU per run.
#
#   scripts/run_sft_experiments.sh <max_hours> <gpu> [<gpu> ...]
#
# GRPO from the base model settled on a box for every drawing (docs, Step 6); starting from
# the SFT policy puts cylinders and flanges in reach. Logs: outputs/logs/<run>.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/jiwon/miniconda3/envs/26-2_rl/bin/python}
HOURS=${1:?max hours per run}
shift
GPUS=("$@")
[ ${#GPUS[@]} -gt 0 ] || { echo "give at least one GPU id"; exit 1; }

SFT=outputs/sft_k10/final
[ -d "$SFT" ] || CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PY" -m train.train_sft --run_name sft_k10 --per_template 10

EXPS=(
  "exp7_sft_shaped --reward shaped"
  "exp6_sft_sharp --reward sharp"
  "exp8_sft_sparse --reward sparse"
  "exp9_sft_sharp_t13 --reward sharp --temperature 1.3"
)

mkdir -p outputs/logs
for i in "${!GPUS[@]}"; do
  [ "$i" -lt ${#EXPS[@]} ] || break
  read -r name rest <<<"${EXPS[$i]}"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup "$PY" -m train.train_grpo --run_name "$name" $rest \
    --init_adapter "$SFT" --max_steps 200 --max_hours "$HOURS" >"outputs/logs/$name.log" 2>&1 &
  echo "started $name on GPU ${GPUS[$i]} (pid $!, log outputs/logs/$name.log)"
done

#!/usr/bin/env bash
# Launch the GRPO experiments in the background, one GPU each, in priority order.
#
#   scripts/run_experiments.sh <max_hours> <gpu> [<gpu> ...]
#   scripts/run_experiments.sh 8 0 1 2      # exp1, exp2, exp3 on GPUs 0, 1, 2
#
# Each run needs ~19 GB of free GPU memory. Logs: outputs/logs/<run>.log
# TensorBoard: tensorboard --logdir outputs
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/jiwon/miniconda3/envs/26-2_rl/bin/python}
HOURS=${1:?max hours per run}
shift
GPUS=("$@")
[ ${#GPUS[@]} -gt 0 ] || { echo "give at least one GPU id"; exit 1; }

EXPS=(
  "exp1_sparse --reward sparse"
  "exp2_shaped --reward shaped"
  "exp3_shaped_beta0 --reward shaped --beta 0"
  "exp4_shaped_g8 --reward shaped --num_generations 8"
  "exp5_sharp --reward sharp --max_steps 100"
)

mkdir -p outputs/logs
for i in "${!GPUS[@]}"; do
  [ "$i" -lt ${#EXPS[@]} ] || break
  read -r name rest <<<"${EXPS[$i]}"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup "$PY" -m train.train_grpo --run_name "$name" $rest \
    --max_hours "$HOURS" >"outputs/logs/$name.log" 2>&1 &
  echo "started $name on GPU ${GPUS[$i]} (pid $!, log outputs/logs/$name.log)"
done

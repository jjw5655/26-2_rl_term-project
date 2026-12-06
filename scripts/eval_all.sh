#!/usr/bin/env bash
# After training: evaluate every finished run on the test set, then draw the slide figures.
#
#   scripts/eval_all.sh <gpu> [run ...]      # default runs: every outputs/exp*/final
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/jiwon/miniconda3/envs/26-2_rl/bin/python}
GPU=${1:?gpu id}
shift
if [ $# -gt 0 ]; then RUNS=("$@"); else
  RUNS=()
  for d in outputs/exp*/final; do [ -d "$d" ] && RUNS+=("$(basename "$(dirname "$d")")"); done
fi

[ -f outputs/eval/base.json ] || CUDA_VISIBLE_DEVICES=$GPU "$PY" -m eval.evaluate --name base
for r in "${RUNS[@]}"; do
  [ -f "outputs/eval/$r.json" ] && continue
  # a run started from an SFT adapter is evaluated with that adapter merged first
  init=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1])).get('init_adapter') or '')" "outputs/$r/run_args.json")
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m eval.evaluate --name "$r" --adapter $init "outputs/$r/final"
done

# slide figures: GRPO from the base model vs from the SFT warm start; the table lists every eval
ALL=()
for e in base exp1_sparse exp2_shaped exp3_shaped_beta0 exp4_shaped_g8 exp5_sharp sft_k10 \
         exp6_sft_sharp exp7_sft_shaped exp8_sft_sparse exp9_sft_sharp_t13; do
  [ -f "outputs/eval/$e.json" ] && ALL+=("$e")
done
"$PY" -m eval.plot_results --runs exp1_sparse exp2_shaped exp5_sharp exp7_sft_shaped \
  --evals base exp1_sparse sft_k10 exp7_sft_shaped --table "${ALL[@]}"
"$PY" -m eval.visualize --models exp1_sparse sft_k10 exp7_sft_shaped \
  --ids 0027_cylinder 0092_flange 0049_block_with_hole 0061_l_bracket --out outputs/figures/qualitative_main.png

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

"$PY" -m eval.plot_results --runs "${RUNS[@]}" --evals base "${RUNS[@]}"
best=$("$PY" -c "
import json, sys
runs = sys.argv[1:]
print(max(runs, key=lambda r: json.load(open(f'outputs/eval/{r}.json'))['summary']['all']['mean_iou']))
" "${RUNS[@]}")
"$PY" -m eval.visualize --models base "$best" --n 5

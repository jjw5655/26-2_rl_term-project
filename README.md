# 26-2 RL Term Project

GRPO fine-tuning of `Qwen2.5-VL-3B-Instruct` to turn an orthographic engineering drawing
(TOP / FRONT / RIGHT views with dimensions) into executable CadQuery code, rewarded by
3D IoU against the ground-truth B-Rep. Plan: [docs/term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md](docs/term_project_plan_vlm_rl_for_2d_to_3d_b_rep_generation.md), results: [docs/term_project_results.md](docs/term_project_results.md).

## Setup

conda env `26-2_rl` (Python 3.10, torch 2.14 cu130):

```bash
pip install transformers trl peft accelerate qwen-vl-utils cadquery trimesh
pip install torchvision --index-url https://download.pytorch.org/whl/cu130
```

## Pipeline

```bash
# 1. data (500 train / 100 test, ~6 s)
python -m data.generate_dataset --split train --per_template 100 --seed 0
python -m data.generate_dataset --split test --per_template 20 --seed 1 --exclude data/train/index.jsonl

# 2. checks for the sandboxed executor and rewards
python -m tests.test_env

# 3. zero-shot baseline -> outputs/eval/base.json
CUDA_VISIBLE_DEVICES=0 python -m eval.evaluate --name base

# 4. GRPO from the base model, one GPU each (~20-25 GB per run), stop after <max_hours>
scripts/run_experiments.sh 7 0 1 2 3
tensorboard --logdir outputs

# 5. SFT warm start on 50 ground-truth programs (~1 min), then GRPO from it
scripts/run_sft_experiments.sh 5 0 1 2 3

# 6. test-set evaluation of every run + slide figures -> outputs/figures/
scripts/eval_all.sh 0
```

GRPO from the base model learns to read the dimensions but settles on a box for every
drawing; starting from the SFT policy fixes cylinders and flanges. Results and analysis:
[docs/term_project_results.md](docs/term_project_results.md).

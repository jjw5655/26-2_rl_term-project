"""GRPO fine-tuning of Qwen2.5-VL-3B (LoRA) on drawing -> CadQuery, one GPU per run.

    CUDA_VISIBLE_DEVICES=0 python -m train.train_grpo --run_name exp2_shaped --reward shaped

Each rollout batch holds `prompts_per_step * num_generations` completions per optimizer
step; it is split over --updates_per_rollout optimizer steps, so the later steps are
off-policy and the PPO ratio clipping (epsilon) actually takes effect.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset, Image
from peft import LoraConfig
from transformers import Qwen2_5_VLForConditionalGeneration, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from env.cad_executor import execute_batch
from env.prompt import MODEL_ID, extract_code, load_processor, trl_prompt
from env.reward import REWARDS, sharp_reward, shaped_reward, sparse_reward, topo_reward

ROOT = Path(__file__).resolve().parents[1]
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_split(split: str) -> Dataset:
    data_dir = ROOT / "data" / split
    rows = [json.loads(line) for line in open(data_dir / "index.jsonl")]
    ds = Dataset.from_list([
        {"prompt": trl_prompt(), "image": str(data_dir / r["image"]), "gt_step": str(data_dir / r["gt_step"]),
         "template": r["template"], "id": r["id"]}
        for r in rows
    ])
    return ds.cast_column("image", Image())


def completion_text(c) -> str:
    if isinstance(c, str):
        return c
    content = c[-1]["content"]
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content


def make_reward_func(kind: str, workers: int):
    train_reward = REWARDS[kind]

    def cad_reward(prompts, completions, gt_step, template, log_metric=None, **kwargs):
        codes = [extract_code(completion_text(c)) for c in completions]
        ms = execute_batch(codes, gt_step, workers=workers)
        if log_metric is not None:
            n = len(ms)
            log_metric("cad/iou", sum(m["iou"] for m in ms) / n)
            log_metric("cad/valid_rate", sum(m["valid_solid"] for m in ms) / n)
            log_metric("cad/exec_rate", sum(m["exec_ok"] for m in ms) / n)
            log_metric("cad/syntax_rate", sum(m["syntax_ok"] for m in ms) / n)
            log_metric("cad/success@0.75", sum(m["iou"] >= 0.75 for m in ms) / n)
            # both rewards, whichever one is trained on, so runs can be compared on one scale
            log_metric("cad/sparse_reward", sum(map(sparse_reward, ms)) / n)
            log_metric("cad/shaped_reward", sum(map(shaped_reward, ms)) / n)
            log_metric("cad/sharp_reward", sum(map(sharp_reward, ms)) / n)
            log_metric("cad/topo_reward", sum(map(topo_reward, ms)) / n)
            log_metric("cad/genus_match", sum(m.get("genus_pred") == m.get("genus_gt") for m in ms if m["valid_solid"]) / n)
            for t in sorted(set(template)):
                ious = [m["iou"] for m, tt in zip(ms, template) if tt == t]
                log_metric(f"cad_iou/{t}", sum(ious) / len(ious))
        return [train_reward(m) for m in ms]

    cad_reward.__name__ = f"{kind}_reward"
    return cad_reward


class TimeLimit(TrainerCallback):
    """Stop (and save) once the wall-clock budget is spent."""

    def __init__(self, hours: float):
        self.deadline = time.time() + hours * 3600

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.deadline:
            control.should_training_stop = True
            control.should_save = True
        return control


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--reward", choices=list(REWARDS), default="shaped")
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the frozen base model")
    ap.add_argument("--num_generations", type=int, default=4, help="group size G")
    ap.add_argument("--completions_per_step", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--updates_per_rollout", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--max_hours", type=float, default=100.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_completion_length", type=int, default=384)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--reward_workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_adapter", default=None,
                    help="LoRA adapter (e.g. from train_sft) merged into the model first; it is also the KL reference")
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / args.run_name
    grad_accum = args.completions_per_step // args.micro_batch
    config = GRPOConfig(
        output_dir=str(out_dir),
        run_name=args.run_name,
        seed=args.seed,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,
        steps_per_generation=grad_accum * args.updates_per_rollout,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        epsilon=0.2,
        loss_type="grpo",
        scale_rewards="group",
        disable_dropout=True,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        logging_steps=1,
        report_to="tensorboard",
        save_strategy="steps",
        save_steps=args.save_steps,
        save_only_model=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    if args.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter).merge_and_unload()
    peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = GRPOTrainer(
        model=model,
        args=config,
        reward_funcs=[make_reward_func(args.reward, args.reward_workers)],
        train_dataset=load_split("train"),
        processing_class=load_processor(),
        peft_config=peft_config,
        callbacks=[TimeLimit(args.max_hours)],
    )
    (out_dir).mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=1))
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    print(f"done: {trainer.state.global_step} steps in {(time.time() - t0) / 3600:.2f} h, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

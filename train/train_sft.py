"""Short behaviour-cloning warm start before GRPO: LoRA SFT on a few ground-truth programs.

    CUDA_VISIBLE_DEVICES=0 python -m train.train_sft --run_name sft_k10 --per_template 10

GRPO from the base model never samples a correct cylinder or L profile, so it settles on
the bounding box (see docs). A handful of demonstrations puts those programs in the
policy's support; GRPO then starts from this policy (train_grpo --init_adapter).
Only the assistant reply is trained on.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration

from env.prompt import MODEL_ID, hf_messages, load_processor
from train.train_grpo import LORA_TARGETS

ROOT = Path(__file__).resolve().parents[1]


def pick(per_template: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in open(ROOT / "data" / "train" / "index.jsonl")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    out, count = [], {}
    for r in rows:
        if count.get(r["template"], 0) < per_template:
            out.append(r)
            count[r["template"]] = count.get(r["template"], 0) + 1
    return out


def encode(proc, row: dict) -> dict:
    data_dir = ROOT / "data" / "train"
    image = Image.open(data_dir / row["image"]).convert("RGB")
    code = row["gt_code"].strip()
    prompt = hf_messages(image)
    full = prompt + [{"role": "assistant", "content": [{"type": "text", "text": f"```python\n{code}\n```"}]}]
    p_text = proc.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    f_text = proc.apply_chat_template(full, tokenize=False)
    assert f_text.startswith(p_text)
    enc = proc(text=[f_text], images=[image], return_tensors="pt")
    n_prompt = proc(text=[p_text], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100
    enc["labels"] = labels
    return enc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--per_template", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    out_dir = ROOT / "outputs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = load_processor()
    rows = pick(args.per_template, args.seed)
    data = [encode(proc, r) for r in rows]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16).cuda()
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    t0, step, log = time.time(), 0, []
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i, j in enumerate(order):
            batch = {k: v.cuda() for k, v in data[j].items()}
            loss = model(**batch).loss
            (loss / args.grad_accum).backward()
            log.append(loss.item())
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(order):
                opt.step()
                opt.zero_grad()
                step += 1
        print(f"epoch {epoch + 1}: mean loss {sum(log[-len(order):]) / len(order):.4f}", flush=True)

    model.save_pretrained(str(out_dir / "final"))
    (out_dir / "run_args.json").write_text(json.dumps(
        vars(args) | {"ids": [r["id"] for r in rows], "losses": log}, indent=1))
    print(f"done: {len(rows)} demos, {step} optimizer steps in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

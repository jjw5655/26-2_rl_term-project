"""Evaluate the base model or a GRPO LoRA adapter on a dataset split (greedy decoding).

    python -m eval.evaluate --name base
    python -m eval.evaluate --name shaped --adapter outputs/exp2_shaped/checkpoint-300
    python -m eval.evaluate --name sft_grpo --adapter outputs/sft_k10/final outputs/exp6/final   # merged in order

Writes outputs/eval/<name>.json with a summary and every sample's reply and metrics.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration

from env.cad_executor import execute_batch
from env.prompt import MODEL_ID, extract_code, hf_messages, load_processor
from env.reward import shaped_reward, sparse_reward

ROOT = Path(__file__).resolve().parents[1]


def summarize(records: list[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        return {
            "n": n,
            "syntax_rate": sum(r["metrics"]["syntax_ok"] for r in rs) / n,
            "exec_rate": sum(r["metrics"]["exec_ok"] for r in rs) / n,
            "valid_rate": sum(r["metrics"]["valid_solid"] for r in rs) / n,
            "mean_iou": sum(r["metrics"]["iou"] for r in rs) / n,
            "success@0.9": sum(r["metrics"]["iou"] >= 0.9 for r in rs) / n,  # a box around a cylinder (pi/4) fails
            "success@0.75": sum(r["metrics"]["iou"] >= 0.75 for r in rs) / n,
            "success@0.5": sum(r["metrics"]["iou"] >= 0.5 for r in rs) / n,
            "mean_shaped_reward": sum(shaped_reward(r["metrics"]) for r in rs) / n,
            "mean_sparse_reward": sum(sparse_reward(r["metrics"]) for r in rs) / n,
            "avg_completion_tokens": sum(r["completion_tokens"] for r in rs) / n,
        }

    by_t = defaultdict(list)
    for r in records:
        by_t[r["template"]].append(r)
    return {"all": agg(records), **{t: agg(rs) for t, rs in by_t.items()}}


def load_model(adapters: list[str]):
    """Base model in bf16 on the GPU with the LoRA adapters merged in, in the given order."""
    for adapter in adapters:
        if not (Path(adapter) / "adapter_config.json").exists():
            raise SystemExit(f"no LoRA adapter at {adapter} (download the checkpoints first, see README)")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    for adapter in adapters:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def generate(model, proc, images: list, max_new_tokens: int = 512) -> tuple[list[str], list[int]]:
    """Greedy replies for one batch of drawings, and the number of generated tokens of each."""
    texts = [proc.apply_chat_template(hf_messages(im), tokenize=False, add_generation_prompt=True) for im in images]
    inp = proc(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inp["input_ids"].shape[1] :]
    return proc.batch_decode(gen, skip_special_tokens=True), (gen != proc.tokenizer.pad_token_id).sum(1).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", nargs="*", default=[], help="LoRA adapters, merged in this order")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=25)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    data_dir = ROOT / "data" / args.split
    rows = [json.loads(line) for line in open(data_dir / "index.jsonl")][: args.limit]

    proc = load_processor()
    model = load_model(args.adapter)

    t0 = time.time()
    replies, n_tokens = [], []
    for i in range(0, len(rows), args.batch_size):
        images = [Image.open(data_dir / r["image"]).convert("RGB") for r in rows[i : i + args.batch_size]]
        rep, n = generate(model, proc, images, args.max_new_tokens)
        replies += rep
        n_tokens += n
        print(f"generated {len(replies)}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)

    codes = [extract_code(r) for r in replies]
    metrics = execute_batch(codes, [str(data_dir / r["gt_step"]) for r in rows], workers=32)
    records = [
        {"id": r["id"], "template": r["template"], "reply": rep, "code": c, "completion_tokens": n, "metrics": m}
        for r, rep, c, n, m in zip(rows, replies, codes, n_tokens, metrics)
    ]
    summary = summarize(records)
    out_path = ROOT / "outputs" / "eval" / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"name": args.name, "adapter": args.adapter, "split": args.split,
                                    "summary": summary, "records": records}, indent=1))

    keys = ["valid_rate", "mean_iou", "success@0.75", "mean_shaped_reward", "avg_completion_tokens"]
    print(f"\n{'group':<16}" + "".join(f"{k:>22}" for k in keys))
    for g, s in summary.items():
        print(f"{g:<16}" + "".join(f"{s[k]:>22.3f}" for k in keys))
    print(f"\nsaved {out_path}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()

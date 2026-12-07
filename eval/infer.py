"""Run a trained model on a few test drawings: print each generated CadQuery program with its 3D IoU,
and save a figure [drawing | ground truth | prediction] to outputs/infer/<model>.png.

    python -m eval.infer                                     # SFT -> GRPO (best model), one drawing per shape
    python -m eval.infer --ids 0021_cylinder 0085_flange     # any ids from data/test/index.jsonl
    python -m eval.infer --adapter checkpoints/exp1_sparse   # GRPO from the base model: a box every time
    python -m eval.infer --adapter                           # no adapter: the zero-shot base model

Needs the test set (python -m data.generate_dataset, see README) and the released LoRA adapters
unzipped into checkpoints/. Decoding is greedy, as in eval.evaluate.
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from env.cad_executor import execute_batch
from env.prompt import extract_code, load_processor
from eval.evaluate import ROOT, generate, load_model
from eval.style import label
from eval.visualize import draw

BEST = ["checkpoints/sft_k10", "checkpoints/exp7_sft_shaped"]  # SFT adapter first, then the GRPO adapter
ONE_PER_SHAPE = ["0000_box", "0027_cylinder", "0049_block_with_hole", "0061_l_bracket", "0092_flange"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", nargs="*", default=BEST, help="LoRA adapters, merged in this order (none: base model)")
    ap.add_argument("--ids", nargs="+", default=ONE_PER_SHAPE, help="sample ids from data/<split>/index.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    data_dir = ROOT / "data" / args.split
    if not (data_dir / "index.jsonl").exists():
        raise SystemExit(f"no dataset at {data_dir} (generate it first, see README)")
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(data_dir / "index.jsonl")}
    unknown = [i for i in args.ids if i not in meta]
    if unknown:
        raise SystemExit(f"unknown ids {unknown}; ids look like 0027_cylinder (see {data_dir / 'index.jsonl'})")
    rows = [meta[i] for i in args.ids]
    # the run name of the last adapter picks the model's label and color in eval/style.py
    last = Path(args.adapter[-1]) if args.adapter else None
    name = "base" if last is None else last.parent.name if last.name == "final" or "checkpoint-" in last.name else last.name

    proc = load_processor()
    model = load_model(args.adapter)
    replies, _ = generate(model, proc, [Image.open(data_dir / r["image"]).convert("RGB") for r in rows],
                          args.max_new_tokens)
    codes = [extract_code(r) for r in replies]
    metrics = execute_batch(codes, [str(data_dir / r["gt_step"]) for r in rows])

    out_dir = ROOT / "outputs" / "infer" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nmodel: {label(name)}  (adapters: {' + '.join(args.adapter) or 'none'})")
    for r, code, m in zip(rows, codes, metrics):
        status = "valid solid" if m["valid_solid"] else f"no valid solid ({m['error'].split(':')[0] or 'not a solid'})"
        print(f"\n=== {r['id']}  IoU {m['iou']:.3f}  {status}\n{code}")
        (out_dir / f"{r['id']}.py").write_text(code + "\n")
    print(f"\nmean IoU over {len(rows)} drawings: {sum(m['iou'] for m in metrics) / len(rows):.3f}")

    fig = out_dir.with_suffix(".png")
    draw(args.ids, {name: dict(zip(args.ids, codes))}, data_dir, fig)
    print(f"code: {out_dir}/<id>.py\nfigure: {fig}")


if __name__ == "__main__":
    main()

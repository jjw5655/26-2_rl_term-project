"""Generate the synthetic drawing -> CadQuery dataset.

    python -m data.generate_dataset --split train --per_template 100 --seed 0
    python -m data.generate_dataset --split test  --per_template 20  --seed 1

Writes data/<split>/<id>/{image.png, gt_code.py, gt.step, meta.json} and data/<split>/index.jsonl.
"""

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import cadquery as cq

from data.drawing import render
from data.templates import TEMPLATES, gt_code, notes, sample_params

ROOT = Path(__file__).resolve().parent


def build(code: str) -> cq.Shape:
    ns: dict = {}
    exec(code, ns)
    shape = ns["result"].val()
    assert shape.isValid() and len(shape.Solids()) == 1, "GT shape must be one valid solid"
    return shape


def make_sample(job: tuple) -> dict:
    sid, name, params, out_dir = job
    d = Path(out_dir) / sid
    d.mkdir(parents=True, exist_ok=True)
    code = gt_code(name, params)
    shape = build(code)
    note = notes(name, params)
    (d / "gt_code.py").write_text(code)
    cq.exporters.export(cq.Workplane().add(shape), str(d / "gt.step"))
    issues = render(shape, str(d / "image.png"), notes=note)
    bb = shape.BoundingBox()
    meta = {
        "id": sid,
        "template": name,
        "params": params,
        "notes": note,
        "volume": shape.Volume(),
        "bbox": [bb.xlen, bb.ylen, bb.zlen],
        "layout_issues": issues,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return {**meta, "image": f"{sid}/image.png", "gt_step": f"{sid}/gt.step", "gt_code": code}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--per_template", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None, help="index.jsonl of another split whose params must not repeat")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen = set()
    if args.exclude:
        for line in open(args.exclude):
            r = json.loads(line)
            seen.add((r["template"], json.dumps(r["params"], sort_keys=True)))

    out_dir = ROOT / args.split
    jobs = []
    for name in TEMPLATES:
        for _ in range(args.per_template):
            while True:
                p = sample_params(name, rng)
                key = (name, json.dumps(p, sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    break
            jobs.append((f"{len(jobs):04d}_{name}", name, p, str(out_dir)))

    with Pool(args.workers) as pool:
        rows = pool.map(make_sample, jobs, chunksize=4)
    with open(out_dir / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    bad = [(r["id"], r["layout_issues"]) for r in rows if r["layout_issues"]]
    print(f"wrote {len(rows)} samples to {out_dir}; {len(bad)} with layout issues")
    for sid, issues in bad[:20]:
        print("  ", sid, issues)


if __name__ == "__main__":
    main()

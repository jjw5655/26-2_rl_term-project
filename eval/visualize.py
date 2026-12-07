"""Qualitative comparison: [drawing | ground truth | model A | model B ...], one row per test sample.

    python -m eval.visualize --models base exp2_shaped --n 5

Rows are picked per template where the last model gains the most IoU over the first
(or the best sample per template if only one model is given). Shapes are re-executed in the sandbox
and shown centred, at one scale per row.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from env.cad_executor import execute
from eval.render3d import render
from eval.style import TEXT, TEXT_2, color, label, plt, setup

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_NAMES = {"box": "Box", "cylinder": "Cylinder", "block_with_hole": "Block with hole",
                  "l_bracket": "L-bracket", "flange": "Flange"}


def pick_rows(evals: dict, n: int) -> list[str]:
    names = list(evals)
    first, last = evals[names[0]], evals[names[-1]]
    by_id = {r["id"]: r for r in first}
    best = {}
    for r in last:
        gain = r["metrics"]["iou"] - (by_id[r["id"]]["metrics"]["iou"] if len(names) > 1 else 0)
        if (len(names) == 1 or r["metrics"]["iou"] >= 0.5) and gain > best.get(r["template"], (None, -9))[1]:
            best[r["template"]] = (r["id"], gain)
    rows = sorted(best.values(), key=lambda t: -t[1])
    return sorted(i for i, _ in rows[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="eval JSON names under outputs/eval")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = ROOT / "data" / args.split
    evals = {m: json.load(open(ROOT / "outputs" / "eval" / f"{m}.json"))["records"] for m in args.models}
    ids = args.ids or pick_rows(evals, args.n)
    codes = {m: {r["id"]: r["code"] for r in rs} for m, rs in evals.items()}
    out = Path(args.out) if args.out else ROOT / "outputs" / "figures" / f"qualitative_{'_vs_'.join(args.models)}.png"
    draw(ids, codes, data_dir, out)
    print(out, ids)


def draw(ids: list[str], codes: dict[str, dict[str, str]], data_dir: Path, out: Path) -> None:
    """Save the figure: one row per sample id, columns drawing | ground truth | one per model.

    `codes` maps a model name (its label and color come from eval/style.py) to {sample id: code}.
    """
    setup()
    models = list(codes)
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(data_dir / "index.jsonl")}
    cols = 2 + len(models)
    fig, axes = plt.subplots(len(ids), cols, figsize=(3.0 * cols, 3.25 * len(ids)), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.22})
    for ax in axes.flat:
        ax.set_axis_off()
    with tempfile.TemporaryDirectory() as tmp:
        for row, sid in enumerate(ids):
            ax = axes[row, 0]
            ax.imshow(Image.open(data_dir / meta[sid]["image"]))
            ax.text(-0.03, 0.5, TEMPLATE_NAMES.get(meta[sid]["template"], meta[sid]["template"]),
                    transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=12, color=TEXT)

            gt_step = str(data_dir / meta[sid]["gt_step"])
            d = Path(tmp) / sid
            d.mkdir()
            assert execute(meta[sid]["gt_code"], gt_step, export_dir=str(d))["valid_solid"]
            panels = {"gt": (trimesh.load(d / "gt.stl"), None)}
            for m in models:
                (d / "pred.stl").unlink(missing_ok=True)  # never show a mesh left by an earlier run
                met = execute(codes[m][sid], gt_step, export_dir=str(d))
                ok = met["valid_solid"] and (d / "pred.stl").exists()
                panels[m] = (trimesh.load(d / "pred.stl") if ok else None, met)

            # one scale per row; a much larger prediction may be clipped
            r_gt = np.linalg.norm(panels["gt"][0].vertices, axis=1).max()
            radius = max([r_gt] + [min(np.linalg.norm(mesh.vertices, axis=1).max(), 1.5 * r_gt)
                                   for mesh, _ in panels.values() if mesh is not None])

            for c, (m, (mesh, met)) in enumerate(panels.items()):
                ax = axes[row, c + 1]
                if mesh is not None:
                    ax.imshow(render(mesh, color(m), radius, size=520))
                else:
                    err = (met["error"] or "").split(":")[0]
                    ax.imshow(np.ones((520, 520, 3)))
                    ax.text(0.5, 0.5, "no valid solid" + (f"\n({err})" if err else ""), transform=ax.transAxes,
                            ha="center", va="center", fontsize=11, color=TEXT_2, linespacing=1.6)
                if met is not None:
                    ax.text(0.5, -0.02, f"IoU {met['iou']:.2f}", transform=ax.transAxes, ha="center", va="top",
                            fontsize=11, color=TEXT)
        for c, name in enumerate(["Input drawing", label("gt")] + [label(m) for m in models]):
            axes[0, c].set_title(name, fontsize=12, color=TEXT, pad=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()

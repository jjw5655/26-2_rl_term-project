"""Qualitative comparison: [drawing | ground truth | model A | model B ...], one row per test sample.

    python -m eval.visualize --models base exp2_shaped --n 5

Rows are picked per template where the last model gains the most IoU over the first
(or the best samples if only one model is given). Shapes are re-executed in the sandbox
and shown centred, at one scale per row.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from env.cad_executor import execute
from eval.style import TEXT, TEXT_2, color, label, plt, setup

ROOT = Path(__file__).resolve().parents[1]
LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])


def shade(hex_color: str, normals: np.ndarray) -> np.ndarray:
    base = np.array([int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    k = 0.45 + 0.55 * np.clip(normals @ LIGHT, 0, 1)
    return np.clip(base[None, :] * k[:, None] + 0.12 * (1 - k[:, None]), 0, 1)


def draw_mesh(ax, mesh, hex_color: str, lim: float) -> None:
    tris = mesh.vertices[mesh.faces]
    ax.add_collection3d(Poly3DCollection(tris, facecolors=shade(hex_color, mesh.face_normals), edgecolor="none"))
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-lim, lim)


def pick_rows(evals: dict, n: int) -> list[str]:
    names = list(evals)
    first, last = evals[names[0]], evals[names[-1]]
    by_id = {r["id"]: r for r in first}
    best = {}
    for r in last:
        gain = r["metrics"]["iou"] - (by_id[r["id"]]["metrics"]["iou"] if len(names) > 1 else 0)
        if r["metrics"]["iou"] >= 0.5 and gain > best.get(r["template"], (None, -9))[1]:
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
    setup()

    data_dir = ROOT / "data" / args.split
    evals = {m: json.load(open(ROOT / "outputs" / "eval" / f"{m}.json"))["records"] for m in args.models}
    ids = args.ids or pick_rows(evals, args.n)
    recs = {m: {r["id"]: r for r in rs} for m, rs in evals.items()}
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(data_dir / "index.jsonl")}

    cols = 2 + len(args.models)
    fig = plt.figure(figsize=(3.2 * cols, 3.2 * len(ids)))
    with tempfile.TemporaryDirectory() as tmp:
        for row, sid in enumerate(ids):
            ax = fig.add_subplot(len(ids), cols, row * cols + 1)
            ax.imshow(Image.open(data_dir / meta[sid]["image"]))
            ax.set_axis_off()
            if row == 0:
                ax.set_title("Input drawing", fontsize=12, color=TEXT)

            meshes = {}
            for m in args.models:
                d = Path(tmp) / m / sid
                d.mkdir(parents=True)
                met = execute(recs[m][sid]["code"], str(data_dir / meta[sid]["gt_step"]), export_dir=str(d))
                if met["valid_solid"] and (d / "pred.stl").exists():
                    meshes[m] = (trimesh.load(d / "pred.stl"), met["iou"])
                else:
                    meshes[m] = (None, 0.0)
                if "gt" not in meshes:
                    gt_ref = execute(meta[sid]["gt_code"], str(data_dir / meta[sid]["gt_step"]), export_dir=str(d))
                    assert gt_ref["valid_solid"]
                    meshes["gt"] = (trimesh.load(d / "gt.stl"), 1.0)
            gt_mesh = meshes["gt"][0]
            lim = 0.6 * np.abs(gt_mesh.vertices).max() * 2
            for m, (mesh, _) in meshes.items():
                if mesh is not None:
                    lim = max(lim, min(0.6 * np.abs(mesh.vertices).max() * 2, 3 * lim))

            for c, m in enumerate(["gt"] + args.models):
                ax = fig.add_subplot(len(ids), cols, row * cols + 2 + c, projection="3d")
                ax.view_init(elev=24, azim=-58)
                ax.set_axis_off()
                ax.set_box_aspect((1, 1, 1))
                mesh, iou = meshes[m]
                if mesh is not None:
                    draw_mesh(ax, mesh, color(m), lim / 2 * 1.05)
                    sub = "" if m == "gt" else f"IoU {iou:.2f}"
                else:
                    ax.text2D(0.5, 0.5, "no valid solid", transform=ax.transAxes, ha="center", va="center",
                              fontsize=11, color=TEXT_2)
                    sub = "IoU 0.00"
                head = label(m) if row == 0 else ""
                ax.set_title(f"{head}\n{sub}" if head else sub, fontsize=11, color=TEXT)
    out = Path(args.out) if args.out else ROOT / "outputs" / "figures" / f"qualitative_{'_vs_'.join(args.models)}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    print(out, ids)


if __name__ == "__main__":
    main()

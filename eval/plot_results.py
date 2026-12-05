"""Slide figures: GRPO training curves (from TensorBoard logs) and test-set bar charts (from eval JSONs).

    python -m eval.plot_results --runs exp1_sparse exp2_shaped --evals base exp1_sparse exp2_shaped
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from eval.style import TEXT, TEXT_2, color, label, plt, setup

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"

CURVES = [
    ("train/cad/iou", "Mean 3D IoU (training rollouts)"),
    ("train/cad/valid_rate", "Valid solid rate"),
    ("train/cad/shaped_reward", "Shaped reward"),
    ("train/kl", "KL to base model"),
]


def read_scalars(run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, list] = {}
    for d in sorted(glob.glob(str(ROOT / "outputs" / run / "runs" / "*"))):
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            out.setdefault(tag, []).extend((e.step, e.value) for e in ea.Scalars(tag))
    return {t: tuple(np.array(v).T) for t, v in ((t, sorted(dict(v).items())) for t, v in out.items())}


def ema(y: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    s, out = y[0], []
    for v in y:
        s = alpha * s + (1 - alpha) * v
        out.append(s)
    return np.array(out)


def plot_curves(runs: list[str]) -> Path:
    data = {r: read_scalars(r) for r in runs}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (tag, title) in zip(axes.flat, CURVES):
        for r in runs:
            if tag not in data[r]:
                continue
            x, y = data[r][tag]
            ax.plot(x, y, color=color(r), lw=0.8, alpha=0.18)
            ys = ema(y)
            ax.plot(x, ys, color=color(r), lw=2, solid_capstyle="round", label=label(r))
            ax.plot(x[-1], ys[-1], "o", ms=6, color=color(r), mec="white", mew=1.5)
            ax.annotate(f"{ys[-1]:.2f}", (x[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=10, color=TEXT)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("optimizer step")
        ax.margins(x=0.08)
    axes[0, 0].legend(loc="upper left", fontsize=10)
    fig.suptitle("GRPO training on drawing → CadQuery (EMA-smoothed, raw values faint)", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    path = FIG_DIR / "training_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def grouped_bars(ax, groups: list[str], models: list[str], values: dict, fmt: str) -> None:
    n = len(models)
    width = min(0.8 / n, 0.22)
    x = np.arange(len(groups))
    for i, m in enumerate(models):
        xs = x + (i - (n - 1) / 2) * width
        vals = [values[m][g] for g in groups]
        ax.bar(xs, vals, width * 0.9, color=color(m), label=label(m))
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=9, color=TEXT_2)
    ax.set_xticks(x)
    ax.grid(axis="x", visible=False)


def plot_test(evals: list[str]) -> list[Path]:
    summ = {e: json.load(open(ROOT / "outputs" / "eval" / f"{e}.json"))["summary"] for e in evals}
    paths = []

    metrics = [("valid_rate", "Valid solid rate"), ("mean_iou", "Mean 3D IoU"), ("success@0.75", "Success (IoU ≥ 0.75)")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    grouped_bars(ax, [m for m, _ in metrics], evals, {e: summ[e]["all"] for e in evals}, "{:.2f}")
    ax.set_xticklabels([t for _, t in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_title("Test set (100 unseen drawings), greedy decoding", loc="left", fontsize=12)
    ax.legend(loc="upper left", fontsize=10, ncol=min(len(evals), 3))
    path = FIG_DIR / "test_metrics.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    templates = [t for t in summ[evals[0]] if t != "all" and all(t in summ[e] for e in evals)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, templates, evals, {e: {t: summ[e][t]["mean_iou"] for t in templates} for e in evals}, "{:.2f}")
    ax.set_xticklabels([t.replace("_", " ") for t in templates])
    ax.set_ylim(0, 1.08)
    ax.set_title("Mean 3D IoU per shape template (test set)", loc="left", fontsize=12)
    ax.legend(loc="upper right", fontsize=10, ncol=min(len(evals), 3))
    path = FIG_DIR / "test_iou_per_template.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    # same numbers as a markdown table for the slides / report
    keys = ["valid_rate", "mean_iou", "success@0.75", "success@0.5", "avg_completion_tokens"]
    lines = ["| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for e in evals:
        lines.append(f"| {label(e)} | " + " | ".join(f"{summ[e]['all'][k]:.3f}" for k in keys) + " |")
    lines += ["", "| model | " + " | ".join(templates) + " |", "|---" * (len(templates) + 1) + "|"]
    for e in evals:
        lines.append(f"| {label(e)} | " + " | ".join(f"{summ[e][t]['mean_iou']:.3f}" for t in templates) + " |")
    path = FIG_DIR / "test_table.md"
    path.write_text("\n".join(lines) + "\n")
    paths.append(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--evals", nargs="*", default=[])
    args = ap.parse_args()
    setup()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.runs:
        print(plot_curves(args.runs))
    if args.evals:
        for p in plot_test(args.evals):
            print(p)


if __name__ == "__main__":
    main()

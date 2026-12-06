"""Slide figures: GRPO training curves (from TensorBoard logs) and test-set bar charts (from eval JSONs).

    python -m eval.plot_results --runs exp1_sparse exp2_shaped --evals base exp1_sparse exp2_shaped
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from eval.evaluate import summarize
from eval.style import TEXT, TEXT_2, color, label, plt, setup

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"

# (tag, title, optional dashed reference line)
CURVES = [
    ("train/cad/iou", "Mean 3D IoU (training rollouts)", None),
    ("train/cad_iou/cylinder", "3D IoU on cylinder drawings (dashed: a box, π/4)", np.pi / 4),
    ("train/cad/valid_rate", "Valid solid rate", None),
    ("train/entropy", "Policy entropy (nats / token)", None),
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


def end_labels(ax, ends: list[tuple[float, float]], min_gap: float = 0.07) -> None:
    """Value labels at the line ends, pushed apart vertically when ends sit close together."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    x_span = np.ptp(ax.get_xlim())
    placed: list[tuple[float, float]] = []
    for x, y in sorted(ends, key=lambda e: e[1]):
        ty = y
        for px, py in placed:
            if abs(px - x) < 0.15 * x_span and ty - py < gap:
                ty = py + gap
        placed.append((x, ty))
        ax.annotate(f"{y:.2f}", (x, y), xytext=(x + 0.015 * x_span, ty), textcoords="data",
                    va="center", fontsize=10, color=TEXT)
    if placed and max(t for _, t in placed) > hi - 0.5 * gap:  # make room rather than run into the title
        ax.set_ylim(lo, max(t for _, t in placed) + 0.6 * gap)


def plot_curves(runs: list[str]) -> Path:
    data = {r: read_scalars(r) for r in runs}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    for ax, (tag, title, ref) in zip(axes.flat, CURVES):
        ends = []
        for r in runs:
            if tag not in data[r]:
                continue
            x, y = data[r][tag]
            ax.plot(x, y, color=color(r), lw=0.8, alpha=0.18)
            ys = ema(y)
            ax.plot(x, ys, color=color(r), lw=2, solid_capstyle="round", label=label(r))
            ax.plot(x[-1], ys[-1], "o", ms=6, color=color(r), mec="white", mew=1.5, zorder=3)
            ends.append((x[-1], ys[-1]))
        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("optimizer step")
        ax.margins(x=0.1)
        if ref is not None:
            ax.axhline(ref, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
        end_labels(ax, ends)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("GRPO training (EMA-smoothed, raw values faint)", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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


def plot_test(evals: list[str], table: list[str] | None = None) -> list[Path]:
    table = table or evals
    # re-summarise from the per-sample records, so older eval files get newer metrics too
    summ = {e: summarize(json.load(open(ROOT / "outputs" / "eval" / f"{e}.json"))["records"])
            for e in dict.fromkeys(evals + table)}
    paths = []

    metrics = [("valid_rate", "Valid solid rate"), ("mean_iou", "Mean 3D IoU"), ("success@0.9", "Near-exact (IoU ≥ 0.9)")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    grouped_bars(ax, [m for m, _ in metrics], evals, {e: summ[e]["all"] for e in evals}, "{:.2f}")
    ax.set_xticklabels([t for _, t in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_title("Test set (100 unseen drawings), greedy decoding", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10, ncol=len(evals))
    path = FIG_DIR / "test_metrics.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    templates = [t for t in summ[evals[0]] if t != "all" and all(t in summ[e] for e in evals)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped_bars(ax, templates, evals, {e: {t: summ[e][t]["mean_iou"] for t in templates} for e in evals}, "{:.2f}")
    ax.set_xticklabels([t.replace("_", " ") for t in templates])
    ax.set_ylim(0, 1.1)
    ax.set_title("Mean 3D IoU per shape template (test set)", loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10, ncol=len(evals))
    path = FIG_DIR / "test_iou_per_template.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)

    # same numbers as a markdown table for the slides / report
    keys = ["valid_rate", "mean_iou", "success@0.5", "success@0.75", "success@0.9", "avg_completion_tokens"]
    lines = ["| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for e in table:
        lines.append(f"| {label(e)} | " + " | ".join(f"{summ[e]['all'][k]:.3f}" for k in keys) + " |")
    lines += ["", "| model | " + " | ".join(templates) + " |", "|---" * (len(templates) + 1) + "|"]
    for e in table:
        lines.append(f"| {label(e)} | " + " | ".join(f"{summ[e][t]['mean_iou']:.3f}" for t in templates) + " |")
    path = FIG_DIR / "test_table.md"
    path.write_text("\n".join(lines) + "\n")
    paths.append(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--evals", nargs="*", default=[], help="models in the bar charts")
    ap.add_argument("--table", nargs="*", default=None, help="models in test_table.md (default: --evals)")
    args = ap.parse_args()
    setup()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.runs:
        print(plot_curves(args.runs))
    if args.evals:
        for p in plot_test(args.evals, args.table):
            print(p)


if __name__ == "__main__":
    main()

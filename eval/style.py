"""Shared figure style: one fixed color per model/run so identity never changes between figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

# fixed categorical order (reference palette slots); neutrals for the references.
# Slots 1-4 go to the runs the main figures compare; the rest only appear in tables.
MODELS = {
    "gt": ("Ground truth", "#4d4d4d"),
    "base": ("Base (zero-shot)", "#9c9c9c"),
    "exp1_sparse": ("GRPO, sparse reward", "#257de0"),
    "exp2_shaped": ("GRPO, shaped reward", "#f47230"),
    "exp7_sft_shaped": ("SFT → GRPO, shaped reward", "#00b894"),
    "sft_k10": ("SFT (50 demos)", "#f2a600"),
    "exp5_sharp": ("GRPO, sharp reward", "#ee7fac"),
    "exp3_shaped_beta0": ("GRPO, shaped, no KL (β=0)", "#008a17"),
    "exp4_shaped_g8": ("GRPO, shaped, G=8", "#6a4ce2"),
    "exp6_sft_sharp": ("SFT → GRPO, sharp reward", "#ec4647"),
    "exp8_sft_sparse": ("SFT → GRPO, sparse reward", "#6a4ce2"),
    "exp9_sft_sharp_t13": ("SFT → GRPO, sharp, T=1.3", "#008a17"),
}


def label(name: str) -> str:
    return MODELS.get(name, (name, None))[0]


def color(name: str) -> str:
    return MODELS.get(name, (None, "#6a4ce2"))[1]


def setup() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })

"""Shared chart style and a helper to save figures to reports/figures."""
from __future__ import annotations

import matplotlib.pyplot as plt

from . import config

BASELINE_COLOR = "#9aa0a6"
BAD_COLOR = "#d93025"
MODEL_COLOR = "#1a73e8"
ACCENT = "#e8710a"


def setup() -> None:
    plt.rcParams.update({
        "figure.figsize": (11, 4),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    })


def save(fig, name: str) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")

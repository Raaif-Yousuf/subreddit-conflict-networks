"""Shared figure style for every paper figure (issue #29).

Every plotting script calls `apply()` once (at import) and saves through `save()`, so all
figures/partN_*.{pdf,png} share fonts, sizes, colors and spines, and reruns give byte-identical PDFs
(the PDF creation date is left out).

Colors: SERIES is a fixed categorical order (colorblind-checked reference palette); assign slots in
order and never cycle. NEUTRAL is for reference lines (chance, baselines, nulls); POSITIVE and
NEGATIVE always mean positive and negative links (or balanced / unbalanced triads).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#8a8985"
POSITIVE = SERIES[0]   # positive links / balanced (blue)
NEGATIVE = SERIES[7]   # negative links / unbalanced (red)
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=SERIES),
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.8,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType so text stays editable / searchable in the paper
}


def apply() -> None:
    plt.rcParams.update(STYLE)


def save(fig, path: Path) -> None:
    """Write `path`.pdf (no creation date, so reruns are byte-identical) and `path`.png, then close."""
    path = Path(path)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


apply()

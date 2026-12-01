"""Issue #29: the pipeline overview figure (figures/pipeline_overview.{pdf,png}).

One diagram of the whole project: data -> data contract -> Parts 1-3 (with the research question
each answers and its main output) -> paper. Drawn with matplotlib so it is rebuilt by run_all.sh
and shares the style of every other figure. Run (from src/): python pipeline_diagram.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plot_style
from load import ROOT

FIG = ROOT / "figures"
INK, MUTED = plot_style.TEXT, plot_style.TEXT_SECONDARY
FILL = {"data": "#eeeeec", "p1": "#dbe8f8", "p2": "#fbe1d6", "p3": "#d4efe4", "out": "#eeeeec"}
EDGE = {"data": plot_style.NEUTRAL, "p1": plot_style.SERIES[0], "p2": plot_style.SERIES[1],
        "p3": plot_style.SERIES[2], "out": plot_style.NEUTRAL}

# (key, x, y, w, h, kind, title, body)
BOXES = [
    ("raw", 0.2, 4.4, 3.3, 1.2, "data", "SNAP Reddit hyperlinks",
     "858k links, 2014-2017;\nsign from a sentiment classifier"),
    ("contract", 0.2, 2.2, 3.3, 1.55, "data", "Data contract",
     "preprocess.py; core = 7,854\nsubreddits with >= 20 links;\nedges, nodes, quarterly snapshots"),
    ("p1", 4.2, 4.4, 3.8, 1.5, "p1", "Part 1: structure, RQ2",
     "descriptive stats, reciprocity,\nsigned triads (structural balance),\nattacker / target roles"),
    ("p2", 4.2, 2.1, 3.8, 1.8, "p2", "Part 2: communities, RQ1 + RQ3",
     "Leiden communities (47),\npolarization vs. sign-shuffle nulls,\nhostility matrix, over time,\nburstiness"),
    ("p3", 4.2, -0.05, 3.8, 1.8, "p3", "Part 3: prediction, RQ4",
     "first negative link u -> v in a\nlater window (temporal split);\nheuristics, LR / boosting,\nnode2vec, GraphSAGE, ablations"),
    ("out1", 8.8, 4.4, 3.0, 1.2, "out", "partN_*.csv / .pdf",
     "results/ and figures/,\none SUMMARY.md per part"),
    ("out2", 8.8, 2.1, 3.0, 1.5, "out", "Paper + slides",
     "methods and numbers from\nthe SUMMARY files;\npredict.py scores new pairs"),
]
ARROWS = [("raw", "contract", "s", "n"), ("contract", "p1", "e", "w"), ("contract", "p2", "e", "w"),
          ("contract", "p3", "e", "w"), ("p2", "p3", "s", "n"), ("p1", "out1", "e", "w"),
          ("p2", "out1", "e", "w"), ("p3", "out1", "e", "w"), ("out1", "out2", "s", "n")]
ARROW_LABELS = {("p2", "p3"): "communities as features"}


def anchor(box, side):
    _, x, y, w, h, *_ = box
    return {"n": (x + w / 2, y + h), "s": (x + w / 2, y), "e": (x + w, y + h / 2), "w": (x, y + h / 2)}[side]


def draw() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.set(xlim=(0, 12), ylim=(-0.2, 6.7))
    ax.axis("off")
    boxes = {b[0]: b for b in BOXES}
    for _, x, y, w, h, kind, title, body in BOXES:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=FILL[kind], ec=EDGE[kind], lw=1.2))
        ax.text(x + 0.15, y + h - 0.18, title, ha="left", va="top", fontsize=9, fontweight="bold", color=INK)
        ax.text(x + 0.15, y + h - 0.52, body, ha="left", va="top", fontsize=8, color=MUTED, linespacing=1.35)
    for a, b, sa, sb in ARROWS:
        p, q = anchor(boxes[a], sa), anchor(boxes[b], sb)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=MUTED,
                                     shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=0"))
        if (a, b) in ARROW_LABELS:
            ax.text((p[0] + q[0]) / 2 + 0.08, (p[1] + q[1]) / 2, ARROW_LABELS[a, b], fontsize=7.5,
                    color=MUTED, va="center", style="italic")
    ax.text(0.2, 6.6, "Pipeline overview: Reddit hyperlink conflict networks", fontsize=11,
            fontweight="bold", color=INK, va="top")
    return fig


def main() -> None:
    FIG.mkdir(exist_ok=True)
    plot_style.save(draw(), FIG / "pipeline_overview")


if __name__ == "__main__":
    main()

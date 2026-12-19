"""Recreate the Fig. C scatter style without a GPU or model dependencies."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = {"NoSteer": "#707581", "ODESteer": "#0072B2", "L2S": "#D55E00",
          "ReSteer": "#00886A"}
SWEEP = {"ReSteer T=3": "#9146A5", "ReSteer T=5": "#BE3A65"}
MARKERS = {"Train": "o", "Test": "s"}


def palette(groups):
    return COLORS | {method: color for method, color in SWEEP.items()
                     if (method, "Train") in groups}


def load_groups(path):
    groups = {(m, s): {} for m in COLORS | SWEEP for s in MARKERS}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["method"], row["split"]
            question = int(row["fold"]), int(row["q_idx"])
            if key not in groups or question in groups[key]:
                raise ValueError(f"Unexpected or duplicate observation: {key}, {question}")
            x, y = float(row["cosine_similarity"]), float(row["magnitude_relative_error"])
            if not (-1 <= x <= 1 and np.isfinite(y) and y >= 0):
                raise ValueError(f"Invalid vector diagnostic: {x}, {y}")
            groups[key][question] = x, y
    has_sweep = any(groups[m, s] for m in SWEEP for s in MARKERS)
    names = COLORS | SWEEP if has_sweep else COLORS
    for split in MARKERS:
        expected = groups["NoSteer", split].keys()
        if not expected or any(groups[m, split].keys() != expected for m in names):
            raise ValueError(f"{split}: all methods must cover the same questions")
    return {key: np.array(list(points.values())) for key, points in groups.items() if key[0] in names}


def draw(groups, *, official_l2s=False):
    colors = palette(groups)
    sweep = len(colors) > len(COLORS)
    fig, ax = plt.subplots(figsize=(8.3, 4.5) if sweep else (6.85, 4.15))
    ax.axvline(0, color="0.68", ls=":", lw=1)
    ax.axhline(1, color="0.68", ls=":", lw=1)
    for method, color in colors.items():
        train, test = (groups[method, split].mean(axis=0) for split in MARKERS)
        near_overlap = np.linalg.norm(train - test) < .025
        if not near_overlap:
            ax.annotate("", xy=test, xytext=train, zorder=4, arrowprops={
                "arrowstyle": "->", "color": color, "lw": 1.45, "shrinkA": 5, "shrinkB": 5,
            })
        for split, marker in MARKERS.items():
            points = groups[method, split]
            # NoSteer's points all coincide; avoid rendering a pile of opaque dots.
            if method != "NoSteer":
                ax.scatter(*points.T, marker=marker, s=10, color=color, alpha=.10 if sweep else .16,
                           linewidths=0, rasterized=True, zorder=2)
            center = points.mean(axis=0)
            # Nest nearby centroids instead of letting the square hide the circle.
            size = 29 if near_overlap and split == "Test" else 85
            ax.scatter(*center, marker=marker, s=size, facecolor="white", edgecolor=color,
                       linewidth=1.8, zorder=6 if split == "Test" else 5)

    method_handles = [
        Line2D([], [], color=c, lw=2.3,
               label=("L2S (official)" if official_l2s and m == "L2S"
                      else "ReSteer T=1" if sweep and m == "ReSteer" else m))
        for m, c in colors.items()
    ]
    split_handles = [
        Line2D([], [], marker=marker, markerfacecolor="white", markeredgecolor="0.2",
               markersize=6, ls="none", label=split) for split, marker in MARKERS.items()
    ]
    ax.legend(handles=method_handles + split_handles, ncol=4 if sweep else 6, loc="lower left",
              bbox_to_anchor=(0, 1, 1, 0), mode="expand", frameon=False,
              borderaxespad=0, handlelength=1.65, handletextpad=.45,
              columnspacing=.7)

    x, y = np.concatenate(list(groups.values())).T
    ax.set_xlim(max(-1.04, x.min() - .06), min(1.04, max(.22, x.max() + .06)))
    # The reference fixed its y-axis at 1. Keep the 1.0 reference line but
    # never hide valid relative errors above 1 or the NoSteer marker itself.
    if y.max() > 1.25:
        # Keep the reference's [0, 1] region legible without dropping outliers.
        ax.set_yscale("function", functions=(
            lambda v: np.where(v <= 1, v, 1 + .09 * (v - 1)),
            lambda v: np.where(v <= 1, v, 1 + (v - 1) / .09),
        ))
        ax.set_yticks([0, .25, .5, .75, 1, *range(2, int(y.max()) + 1)])
        ax.axhspan(1, y.max() + .25, color="#f0f1f3", alpha=.42, zorder=-1)
        ax.text(.988, .975, "Compressed scale above 1", transform=ax.transAxes,
                ha="right", va="top", color=".38", fontsize=8)
    ax.set_ylim(-.035, max(1.07, y.max() + .25))
    ax.set_xlabel("Cosine similarity to target vector (higher is better)")
    ax.set_ylabel("Relative norm error (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out")
    fig.subplots_adjust(left=.125, right=.985, bottom=.13, top=.82 if sweep else .855)
    fig.suptitle("TruthfulQA · Steering-vector reliability", fontsize=13, weight="semibold")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "diagnostics_question.csv")
    parser.add_argument("--output-prefix", type=Path, default=HERE / "truthfulqa_vector_reliability")
    args = parser.parse_args()
    groups = load_groups(args.input)
    run_path = args.input.with_name("run.json")
    official_l2s = run_path.is_file() and "official_l2s" in json.loads(run_path.read_text())
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "savefig.dpi": 300}):
        fig = draw(groups, official_l2s=official_l2s)
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".png", ".pdf"):
            fig.savefig(args.output_prefix.with_suffix(ext))
        plt.close(fig)
    for method in palette(groups):
        train, test = (groups[method, s].mean(axis=0) for s in MARKERS)
        print(f"{method:8}  train={train.round(4)}  test={test.round(4)}"
              f"  test-train={(test-train).round(4)}")


if __name__ == "__main__":
    main()

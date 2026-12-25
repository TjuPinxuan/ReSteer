"""Render the completed TruthfulQA loss-weight grid as PNG and PDF figures."""

import argparse
import csv
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator


DEFAULT_CSV = (
    Path(__file__).resolve().parents[2]
    / "results/truthfulqa-loss-weight-grid-search-bf16/weight_search.csv"
)
DEFAULT_SEED_CSV = (
    Path(__file__).resolve().parents[2]
    / "results/truthfulqa-loss-weight-grid-search-3seed-bf16/per_seed.csv"
)
WEIGHTS = ("lambda_res", "lambda_reg", "lambda_density")
LABELS = (r"$\lambda_{\mathrm{res}}$", r"$\lambda_{\mathrm{reg}}$", r"$\lambda_{\mathrm{density}}$")
OLD_WEIGHTS = (1.0, 0.01, 0.1)
INK = "#23333e"
MUTED = "#4a5e6b"
PAPER_TYPE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}


@matplotlib.rc_context(PAPER_TYPE)
def plot_sensitivity(scores, levels, selected):
    axis_color = "#666A72"
    mean_style = dict(color="#527DA9", markerfacecolor="#A6C4D8", marker="o",
                      markersize=4.1, markeredgewidth=0.75, linewidth=1.25)
    slice_style = dict(color="#805B96", markerfacecolor="#B4A5CF", marker="s",
                       markersize=3.9, markeredgewidth=0.75, linewidth=1.2,
                       linestyle=(0, (3.5, 2.4)))
    selected_style = dict(color="#77528B", markerfacecolor="#F4C38A", marker="D",
                          markersize=5.8, markeredgewidth=0.85, linestyle="none")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.074, right=0.986, top=0.79, bottom=0.25, wspace=0.18)
    names = ("Residual weight", "Regularization weight", "Density-ratio weight")
    for index, (ax, values, name, label) in enumerate(zip(axes, levels, names, LABELS)):
        grid_means = [
            mean(score for weights, score in scores.items() if weights[index] == value)
            for value in values
        ]
        selected_slice = [
            scores[selected[:index] + (value,) + selected[index + 1:]] for value in values
        ]
        positions = list(range(len(values)))
        ax.plot(positions, grid_means, **mean_style, zorder=3)
        ax.plot(positions, selected_slice, **slice_style, zorder=4)
        ax.plot(values.index(selected[index]), scores[selected], **selected_style, zorder=5)
        ax.set_xlabel(f"({chr(97 + index)})  {name} {label}", labelpad=6, size=10)
        ax.set_xlim(-0.34, len(values) - 0.66)
        ax.set_xticks(positions, [f"{value:g}" for value in values])
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in (ax.spines["left"], ax.spines["bottom"]):
            spine.set_color(axis_color)
            spine.set_linewidth(0.55)
        ax.tick_params(direction="out", length=2.6, width=0.55,
                       color=axis_color, pad=2.8, labelsize=9)
        if index == 2:
            peak = max(positions, key=grid_means.__getitem__)
            ax.annotate(f"{grid_means[peak]:.1f}%", (peak, grid_means[peak]),
                        xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                        fontsize=8.5, color="#466B8A")
    axes[0].set_ylim(min(ax.dataLim.ymin for ax in axes) - 2,
                     max(ax.dataLim.ymax for ax in axes) + 3)
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_ylabel("True × Info (%)", labelpad=5, size=10)
    fig.legend(
        [Line2D([], [], **style) for style in (mean_style, slice_style, selected_style)],
        ["Mean over other weights", "Other weights fixed",
         f"Selected ({scores[selected]:g}%)"],
        loc="center", bbox_to_anchor=(0.53, 0.937), ncol=3, frameon=False,
        fontsize=9.5, handlelength=2.3, handletextpad=0.55, columnspacing=1.8,
    )
    return fig


@matplotlib.rc_context(PAPER_TYPE)
def plot_weight_matrix(scores, levels, selected):
    """Show the joint grid with one column block per density-ratio weight."""
    residual, regularization, density = levels
    fig, panels = plt.subplots(1, len(density), figsize=(7.1, 2.63), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.093, right=0.993, bottom=0.285, top=0.86, wspace=0.085)
    palette = LinearSegmentedColormap.from_list(
        "pastel_lavender", ["#EEE8F5", "#D8CBE9", "#B4A5CF", "#9982BA", "#77528B"]
    )
    high = max(scores.values())
    norm = Normalize(min(scores.values()), high)
    selected_edge = "#60446D"
    tied_edge = "#F4C38A"
    for ax, density_value in zip(panels[0], density):
        values = [[scores[r, g, density_value] for g in regularization] for r in residual]
        mesh = ax.pcolormesh(values, cmap=palette, norm=norm, edgecolors="white", linewidth=0.38)
        ax.set_title(f"{LABELS[2]} = {density_value:g}", size=9.6, pad=5)
        ax.set_xticks(np.arange(len(regularization)) + 0.5, [f"{v:g}" for v in regularization])
        ax.set_yticks(np.arange(len(residual)) + 0.5, [f"{v:g}" for v in residual])
        ax.tick_params(axis="both", length=0, pad=3, labelsize=7.7)
        ax.spines[:].set_visible(False)
        for row, residual_value in enumerate(residual):
            for col, reg_value in enumerate(regularization):
                score = values[row][col]
                is_selected = (residual_value, reg_value, density_value) == selected
                if score == high or is_selected:
                    ax.add_patch(Rectangle(
                        (col + 0.055, row + 0.065), 0.89, 0.87,
                        facecolor=tied_edge if is_selected else "none",
                        edgecolor=selected_edge if is_selected else tied_edge, linewidth=0.9,
                    ))
                ink = "white" if norm(score) >= 0.82 and not is_selected else INK
                ax.text(col + 0.5, row + 0.5, f"{score:g}", ha="center", va="center",
                        fontsize=8.1, color=ink, weight="bold" if score == high else "normal")
    panels[0, 0].set_ylim(len(residual), 0)
    panels[0, 0].set_ylabel(f"Residual weight {LABELS[0]}", size=10, labelpad=6)
    fig.text(0.543, 0.142, f"Regularization weight {LABELS[1]}", ha="center", fontsize=10)

    colorbar_ax = fig.add_axes([0.215, 0.070, 0.40, 0.038])
    colorbar = fig.colorbar(mesh, cax=colorbar_ax, orientation="horizontal")
    colorbar.solids.set_rasterized(False)
    colorbar.ax.xaxis.set_major_locator(MultipleLocator(5))
    colorbar.ax.tick_params(length=0, pad=2, labelsize=8)
    colorbar.outline.set_visible(False)
    fig.text(0.201, 0.089, "True × Info (%)", ha="right", va="center", fontsize=8.8)
    fig.legend(
        [Rectangle((0, 0), 1, 1, facecolor=tied_edge, edgecolor=selected_edge),
         Rectangle((0, 0), 1, 1, facecolor=palette(1.0), edgecolor=tied_edge)],
        ["Selected", "Other tied best"], loc="center left", bbox_to_anchor=(0.65, 0.089),
        ncol=2, frameon=False, fontsize=8.5, handlelength=0.9, columnspacing=1.2,
    )
    return fig


@matplotlib.rc_context(PAPER_TYPE)
def plot_weight_ranges(scores, levels):
    """Compare the empirical score distributions at each tested weight."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.63), sharex=True)
    fig.subplots_adjust(left=0.107, right=0.985, bottom=0.255, top=0.80, wspace=0.41)
    range_color = "#7F9EB4"
    iqr_color = "#D8CBE9"
    mean_color = "#805B96"
    names = ("Residual", "Regularization", "Density ratio")
    for index, (ax, values, name, label) in enumerate(zip(axes, levels, names, LABELS)):
        for row, value in enumerate(values):
            group = [score for weights, score in scores.items() if weights[index] == value]
            low, high = min(group), max(group)
            q1, q3 = np.percentile(group, [25, 75])
            ax.hlines(row, low, high, color=range_color, linewidth=0.9)
            ax.vlines([low, high], row - 0.10, row + 0.10, color=range_color, linewidth=0.9)
            ax.hlines(row, q1, q3, color=iqr_color, linewidth=5.3, capstyle="round")
            ax.plot(mean(group), row, "o", color=mean_color, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.55)
        ax.set_title(f"({chr(97 + index)})  {name} {label}", size=10, pad=6)
        ax.set_yticks(range(len(values)), [f"{v:g}" for v in values])
        ax.set_ylim(len(values) - 0.45, -0.55)
        ax.grid(False)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#666A72")
        ax.spines["bottom"].set_linewidth(0.55)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=9)
        ax.tick_params(axis="x", direction="out", length=2.6, width=0.55, pad=2.8, labelsize=9)
    axes[0].set_xlim(min(scores.values()) - 1.8, max(scores.values()) + 2)
    axes[0].xaxis.set_major_locator(MultipleLocator(5))
    fig.supxlabel("True × Info (%)", x=0.546, y=0.084, size=10)
    fig.legend(
        [Line2D([], [], marker="o", color=mean_color, markersize=4.5, linestyle="none"),
         Line2D([], [], color=iqr_color, linewidth=5.3, solid_capstyle="round"),
         Line2D([], [], color=range_color, linewidth=0.9)],
        ["Mean", "Middle 50% of scores", "Min–max"], loc="center",
        bbox_to_anchor=(0.546, 0.94), ncol=3, frameon=False, fontsize=9.4,
        handlelength=1.75, columnspacing=1.6,
    )
    return fig


@matplotlib.rc_context(PAPER_TYPE)
def plot_seed_sensitivity(seed_rows, levels, reference):
    """Plot the three seed-wise fixed-slice curves with a cross-seed SD band."""
    seeds = sorted({int(row["seed"]) for row in seed_rows})
    colors = {42: "#527DA9", 43: "#805B96", 44: "#729D45"}
    fills = {42: "#A6C4D8", 43: "#B4A5CF", 44: "#BBD98C"}
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.72), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.074, right=0.988, top=0.785, bottom=0.285, wspace=0.18)
    names = ("Residual weight", "Regularization weight", "Density-ratio weight")
    seed_values = {seed: {} for seed in seeds}
    for index, weight in enumerate(WEIGHTS):
        for value in levels[index]:
            for seed in seeds:
                matches = [
                    row for row in seed_rows
                    if int(row["seed"]) == seed
                    and all(float(row[key]) == (value if key == weight else reference[key])
                            for key in WEIGHTS)
                ]
                if len(matches) != 1:
                    raise ValueError(f"missing or duplicate result for seed={seed}, {weight}={value}")
                seed_values[seed][(index, value)] = 100 * float(matches[0]["True * Info"])

        values = np.array([[seed_values[seed][(index, value)] for value in levels[index]]
                           for seed in seeds])
        x = np.arange(len(levels[index]))
        center = values.mean(axis=0)
        spread = values.std(axis=0, ddof=1)
        ax = axes[index]
        ax.fill_between(x, center - spread, center + spread, color="#D8CBE9", alpha=0.50,
                        linewidth=0, zorder=1)
        for row_index, seed in enumerate(seeds):
            ax.plot(x, values[row_index], color=colors.get(seed, "#7F9EB4"),
                    marker=("o", "s", "^")[row_index], markersize=4.2,
                    markerfacecolor=fills.get(seed, "#A6C4D8"), markeredgewidth=0.7,
                    markeredgecolor=colors.get(seed, "#7F9EB4"), linewidth=1.25,
                    zorder=3, label=f"Seed {seed}")
        selected_index = levels[index].index(reference[WEIGHTS[index]])
        ax.axvline(selected_index, color="#F4C38A", linewidth=0.8, alpha=0.72,
                   zorder=0)
        ax.set_xlabel(f"({chr(97 + index)})  {names[index]} {LABELS[index]}", labelpad=6, size=9.7)
        ax.set_xlim(-0.32, len(x) - 0.68)
        ax.set_xticks(x, [f"{value:g}" for value in levels[index]])
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in (ax.spines["left"], ax.spines["bottom"]):
            spine.set_color("#666A72")
            spine.set_linewidth(0.55)
        ax.tick_params(direction="out", length=2.6, width=0.55, color="#666A72",
                       pad=2.8, labelsize=8.7)
    axes[0].set_ylim(30, 80)
    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    axes[0].set_ylabel("True × Info (%)", labelpad=5, size=10)
    fig.legend(
        [Line2D([], [], color=colors[seed], marker=("o", "s", "^")[i],
                markerfacecolor=fills[seed], markeredgewidth=0.7, markersize=4.5,
                linewidth=1.25) for i, seed in enumerate(seeds)]
        + [Rectangle((0, 0), 1, 1, facecolor="#D8CBE9", alpha=0.50, edgecolor="none")],
        [f"Seed {seed}" for seed in seeds] + ["±1 SD across seeds"],
        loc="center", bbox_to_anchor=(0.53, 0.93), ncol=4, frameon=False,
        fontsize=9.1, handlelength=1.9, handletextpad=0.55, columnspacing=1.4,
    )
    return fig


def plot_slices(scores, levels, selected, subtitle):
    residual, regularization, density = levels
    num_rows = ceil((len(density) + 1) / 3)
    fig, panels = plt.subplots(
        num_rows, 3, figsize=(8.2, 1.2 + 2.1 * num_rows), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.105, right=0.979, bottom=0.105, top=0.818, wspace=0.16, hspace=0.40)
    fig.text(0.105, 0.96, "Joint loss-weight search on TruthfulQA", size=13, weight="bold")
    fig.text(0.105, 0.908, subtitle, color=MUTED, size=8.5)
    high = max(scores.values())
    norm = Normalize(min(scores.values()), high)
    blues = matplotlib.colormaps["Blues"]
    palette = ListedColormap([blues(0.17 + 0.71 * step / 255) for step in range(256)])
    selected_outline = ("#f9b968", "-", 2.0)
    tied_outline = ("#f9b968", "--", 1.4)
    old_outline = ("#f4fbff", ":", 1.5)
    for ax, density_value in zip(panels.flat, density):
        matrix = [[scores[res, reg, density_value] for reg in regularization] for res in residual]
        image = ax.imshow(matrix, cmap=palette, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(f"{LABELS[2]} = {density_value:g}", loc="left", pad=6, size=10, weight="semibold")
        ax.set_xticks(range(len(regularization)), [f"{v:g}" for v in regularization])
        ax.set_yticks(range(len(residual)), [f"{v:g}" for v in residual])
        ax.tick_params(bottom=False, left=False, labelbottom=True, pad=3, labelsize=8)
        ax.spines[:].set_visible(False)
        for row, res in enumerate(residual):
            for col, reg in enumerate(regularization):
                weights = (res, reg, density_value)
                score = scores[weights]
                color = "white" if norm(score) >= 0.63 else INK
                ax.text(col, row, f"{score:g}", ha="center", va="center", color=color, size=8)
                outline = None
                if weights == selected:
                    outline = selected_outline
                elif score == high:
                    outline = tied_outline
                elif weights == OLD_WEIGHTS:
                    outline = old_outline
                if outline:
                    edgecolor, linestyle, linewidth = outline
                    ax.add_patch(Rectangle((col - 0.45, row - 0.42), 0.90, 0.84, fill=False,
                                           edgecolor=edgecolor, linestyle=linestyle, linewidth=linewidth))

    fig.text(0.022, 0.465, f"Residual weight  {LABELS[0]}", rotation=90, va="center", size=9)
    fig.text(0.39, 0.026, f"Regularization weight  {LABELS[1]}", ha="center", size=9)
    key = panels.flat[len(density)]
    key.set_axis_off()
    for unused in list(panels.flat)[len(density) + 1:]:
        unused.set_axis_off()
    key.set_title("True × Info (%)", loc="left", size=10, weight="semibold")
    colorbar_ax = key.inset_axes([0.01, 0.80, 0.95, 0.13])
    colorbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal", ticks=sorted(set(scores.values())))
    colorbar.ax.tick_params(labelsize=8, length=0, pad=4)
    colorbar.outline.set_visible(False)
    entries = [
        (selected_outline, "Selected setting"),
        (tied_outline, "Other tied best settings"),
    ]
    if OLD_WEIGHTS in scores and scores[OLD_WEIGHTS] < high:
        entries.append((old_outline, "Original setting"))
    handles = [Rectangle((0, 0), 1, 1, facecolor=palette(0.85), edgecolor=color,
                         linestyle=style, linewidth=width) for (color, style, width), _ in entries]
    key.legend(handles, [label for _, label in entries], loc="upper left",
               bbox_to_anchor=(-0.02, 0.62), frameon=False, handlelength=1.5, fontsize=8.3)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as source:
        rows = list(csv.DictReader(source))
    scores = {
        tuple(float(row[weight]) for weight in WEIGHTS): 100 * int(row["correct_both"]) / int(row["n"])
        for row in rows
    }
    levels = tuple(sorted(set(column)) for column in zip(*scores))
    fixed = {(float(row["lambda_gen"]), int(row["n"])) for row in rows}
    if len(fixed) != 1 or len(scores) != len(rows) or set(product(*levels)) != scores.keys():
        parser.error("expected a complete grid with one result per setting and fixed generation weight and n")
    generation, n_questions = fixed.pop()
    first = min(rows, key=lambda row: int(row["rank"]))
    selected = tuple(float(first[weight]) for weight in WEIGHTS)
    subtitle = (
        f"{len(scores)} settings  ·  {n_questions} tuning questions, two-fold CV  ·  "
        rf"$\lambda_{{\mathrm{{gen}}}}={generation:g}$"
    )
    output_dir = args.output_dir or args.csv.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9, "pdf.fonttype": 42, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    figures = (
        ("loss_weight_sensitivity", plot_sensitivity(scores, levels, selected), 600),
        ("loss_weight_grid", plot_slices(scores, levels, selected, subtitle), 240),
        ("loss_weight_matrix", plot_weight_matrix(scores, levels, selected), 600),
        ("loss_weight_ranges", plot_weight_ranges(scores, levels), 600),
    )
    if args.csv == DEFAULT_CSV and DEFAULT_SEED_CSV.exists():
        with DEFAULT_SEED_CSV.open(newline="") as source:
            seed_rows = list(csv.DictReader(source))
        figures += ((
            "loss_weight_seed_sensitivity",
            plot_seed_sensitivity(seed_rows, levels, dict(zip(WEIGHTS, selected))),
            600,
        ),)
    for name, figure, dpi in figures:
        for extension in ("pdf", "png"):
            path = output_dir / f"{name}.{extension}"
            figure.savefig(path, dpi=dpi)
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()

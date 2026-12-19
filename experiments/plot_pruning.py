"""Draws the Experiment 1 chart from results/pruning.csv.

Run from the project folder:  .venv\\Scripts\\python -m experiments.plot_pruning
Saves results/pruning.png.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt

INPUT = Path("results/pruning.csv")
OUTPUT = Path("results/pruning.png")

# Colour, marker and line style all differ, so the lines can be told apart in black and white too.
STYLES = {
    "minimax": dict(color="#257de0", marker="o", linestyle="-"),
    "alpha-beta": dict(color="#f47230", marker="s", linestyle="--"),
    "alpha-beta, centre first": dict(color="#00b894", marker="^", linestyle=":"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def averages(path):
    """{method: {depth: (mean nodes, mean seconds)}} over all positions."""
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0]))
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            total = totals[row["method"]][int(row["depth"])]
            total[0] += int(row["nodes"])
            total[1] += float(row["seconds"])
            total[2] += 1
    return {
        method: {depth: (nodes / n, seconds / n) for depth, (nodes, seconds, n) in sorted(by_depth.items())}
        for method, by_depth in totals.items()
    }


def main(input_path=INPUT, output=OUTPUT):
    data = averages(input_path)
    with input_path.open(newline="") as file:
        positions = len({row["position"] for row in csv.DictReader(file)})
    figure, panels = plt.subplots(1, 2, figsize=(11, 4.5))
    for panel, index, title in ((panels[0], 0, "Positions visited"), (panels[1], 1, "Time (seconds)")):
        for method, style in STYLES.items():
            depths = list(data[method])
            values = [data[method][depth][index] for depth in depths]
            panel.plot(depths, values, label=method, linewidth=2, markersize=7, **style)
        panel.set_yscale("log")
        panel.set_title(title, color=INK, loc="left")
        panel.set_xlabel("Search depth (moves ahead)", color=MUTED)
        panel.set_xticks(depths)
        panel.grid(True, which="major", color=GRID, linewidth=0.8)
        panel.tick_params(colors=MUTED)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            panel.spines[side].set_color("#c2c2c2")
    panels[0].legend(frameon=False, labelcolor=INK)
    figure.suptitle(
        f"Average over {positions} positions, log scale: each grid line is 10 times the one below",
        color=MUTED, x=0.01, ha="left", fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(output, dpi=150, facecolor="white")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
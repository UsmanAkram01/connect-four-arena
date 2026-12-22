"""Draws Net A against Net B by game stage, from results/network_by_stage.csv.

Run from the project folder:  .venv\\Scripts\\python -m experiments.plot_network
Saves results/network_by_stage.png.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt
import numpy as np

INPUT = Path("results/network_by_stage.csv")
OUTPUT = Path("results/network_by_stage.png")

# Same colours as the pruning chart; marker and line style differ too, so it reads in black and white.
STYLES = {
    "A": dict(color="#257de0", marker="o", linestyle="-", label="Net A: UCI positions only"),
    "B": dict(color="#f47230", marker="s", linestyle="--", label="Net B: UCI + self-play"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def main(input_path=INPUT, output=OUTPUT):
    scores = defaultdict(lambda: defaultdict(list))  # net -> stage -> macro-F1 per seed
    with input_path.open(newline="") as file:
        for row in csv.DictReader(file):
            scores[row["net"]][row["moves"]].append(float(row["macro_f1"]))
    stages = list(scores["A"])
    figure, panel = plt.subplots(figsize=(8, 4.5))
    for net, style in STYLES.items():
        means = [np.mean(scores[net][s]) for s in stages]
        spreads = [np.std(scores[net][s]) for s in stages]
        panel.errorbar(stages, means, yerr=spreads, linewidth=2, markersize=7, capsize=4, **style)
    panel.axvspan(0.6, 1.4, color="#f2f2f2", zorder=0)
    panel.annotate("UCI positions\nall have 8 moves", (1, 0.02), xycoords=("data", "axes fraction"),
                   ha="center", color=MUTED, fontsize=9)
    panel.set_ylim(0, 1)
    panel.set_title("Macro-F1 on self-play test games, by moves already played", color=INK, loc="left")
    panel.set_xlabel("Moves already played", color=MUTED)
    panel.set_ylabel("Macro-F1 (1 = perfect)", color=MUTED)
    panel.grid(True, axis="y", color=GRID, linewidth=0.8)
    panel.tick_params(colors=MUTED)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color("#c2c2c2")
    panel.legend(frameon=False, labelcolor=INK, loc="lower right")
    seeds = len(scores["A"][stages[0]])
    figure.text(0.01, 0.01, f"Mean of {seeds} training seeds; bars show the standard deviation.",
                color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(output, dpi=150, facecolor="white")
    print(f"saved {output}")


if __name__ == "__main__":
    main()

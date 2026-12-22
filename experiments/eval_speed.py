"""How fast each evaluation is, and how deep that lets the search go (PLAN step 3.8).

Run from the project folder:  .venv\\Scripts\\python -m experiments.eval_speed
Writes results/eval_speed.csv. Times depend on the PC; run it on an otherwise idle machine.
"""

import csv
import time
from pathlib import Path

from experiments.pruning import fixed_positions
from src.heuristic import evaluate as heuristic
from src.network import Network, make_evaluate
from src.search import alphabeta, iterative_deepening

OUTPUT = Path("results/eval_speed.csv")
REPEATS = 200  # evaluations of each position when timing a single call
DEPTH = 5
TIME_LIMIT = 0.1


def main():
    boards = [board for _, board in fixed_positions()]
    evaluations = {"heuristic": heuristic, "network": make_evaluate(Network.load())}
    rows = []
    for name, evaluate in evaluations.items():
        start = time.perf_counter()
        for board in boards:
            for _ in range(REPEATS):
                evaluate(board)
        per_call = (time.perf_counter() - start) / (len(boards) * REPEATS)

        nodes = seconds = 0
        for board in boards:
            start = time.perf_counter()
            nodes += alphabeta(board, DEPTH, evaluate, ordered=True)[2]
            seconds += time.perf_counter() - start

        depths = [iterative_deepening(board, TIME_LIMIT, evaluate)[3] for board in boards]
        rows.append({
            "evaluation": name,
            "microseconds_per_evaluation": round(per_call * 1e6, 1),
            f"alphabeta_depth{DEPTH}_mean_nodes": round(nodes / len(boards)),
            f"alphabeta_depth{DEPTH}_mean_seconds": round(seconds / len(boards), 4),
            f"deepening_{TIME_LIMIT}s_mean_depth": round(sum(depths) / len(depths), 2),
        })
        print(rows[-1])
    with OUTPUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUTPUT)


if __name__ == "__main__":
    main()

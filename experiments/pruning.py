"""Experiment 1: how many positions minimax and alpha-beta visit at depths 2-8.

Run from the project folder:  .venv\\Scripts\\python -m experiments.pruning
Writes results/pruning.csv. Plain minimax at depth 8 is slow, so the full run takes a while.
"""

import csv
import random
import time
from pathlib import Path

from src.board import Board
from src.heuristic import evaluate
from src.search import alphabeta, minimax

DEPTHS = range(2, 9)
POSITIONS = 20
OUTPUT = Path("results/pruning.csv")

METHODS = {
    "minimax": lambda board, depth: minimax(board, depth, evaluate),
    "alpha-beta": lambda board, depth: alphabeta(board, depth, evaluate),
    "alpha-beta, centre first": lambda board, depth: alphabeta(board, depth, evaluate, ordered=True),
}


def fixed_positions(count=POSITIONS, seed=0):
    """Fixed positions after 4, 5, 6 ... moves of random play, so early, middle and late game all appear.

    A position is skipped if the game is over or the player to move can win at once, since those are searched in
    an instant and say little about pruning.
    """
    rng = random.Random(seed)
    positions = []
    for pieces in range(4, 4 + count):
        while True:
            moves, board = [], Board()
            while len(moves) < pieces and not board.is_over():
                column = rng.choice(board.legal_moves())
                moves.append(column)
                board = board.drop(column)
            wins_at_once = any(board.drop(column).last_mover_won for column in board.legal_moves())
            if len(moves) == pieces and not board.is_over() and not wins_at_once:
                positions.append(("".join(map(str, moves)), board))
                break
    return positions


def main(depths=DEPTHS, count=POSITIONS, output=OUTPUT):
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["position", "moves", "pieces", "depth", "method", "nodes", "seconds", "score"])
        for number, (moves, board) in enumerate(fixed_positions(count), start=1):
            for depth in depths:
                scores = set()
                for method, search in METHODS.items():
                    start = time.perf_counter()
                    score, _, nodes = search(board, depth)
                    seconds = time.perf_counter() - start
                    scores.add(score)
                    writer.writerow([number, moves, len(moves), depth, method, nodes, f"{seconds:.6f}", score])
                # All three must agree, or the comparison is meaningless.
                assert len(scores) == 1, f"position {number}, depth {depth}: scores differ {scores}"
                file.flush()  # keep finished rows on disk if the run is stopped
            print(f"position {number}/{count} done ({len(moves)} pieces)", flush=True)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
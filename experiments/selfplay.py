"""Self-play games: positions from every stage of the game, labelled with how the game ended.

The UCI file only has positions after exactly 8 moves, but the search asks the network about positions from the
whole game. These games fill that gap. Each game starts with a few random moves, so the games differ, and then both
sides play alpha-beta (depth 4, hand-written evaluation) to the end.

Run from the project folder:  .venv\\Scripts\\python -m experiments.selfplay
Writes data/raw/selfplay.npz (not stored in git; the same seed gives the same file).
"""

import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.board import Board
from src.heuristic import evaluate
from src.search import alphabeta

OUTPUT = Path("data/raw/selfplay.npz")
GAMES = 10_000
DEPTH = 4
OPENING_MOVES = (2, 12)  # random moves before the search takes over


def play_game(rng, depth=DEPTH):
    """One game. Returns ([(board, label), ...], winner): every position before a move, with the result for the
    player to move there (0 loss, 1 draw, 2 win, as in src.dataset.LABELS), and "X", "O" or None."""
    board, history = Board(), []
    for _ in range(rng.randint(*OPENING_MOVES)):
        if board.is_over():
            break
        history.append(board)
        board = board.drop(rng.choice(board.legal_moves()))
    while not board.is_over():
        history.append(board)
        _, column, _ = alphabeta(board, depth, evaluate, ordered=True)
        board = board.drop(column)
    winner = board.winner()
    labels = [1 if winner is None else 2 if b.player == winner else 0 for b in history]
    return list(zip(history, labels)), winner


def _game_rows(args):
    game, seed = args
    positions, _ = play_game(random.Random(seed * 1_000_003 + game))
    return [(b.mine, b.theirs, label, game, b.moves) for b, label in positions]


def generate(games=GAMES, seed=0, workers=None):
    """All positions of `games` games as arrays: mine, theirs (bitboards), label, game number, moves played."""
    jobs = [(game, seed) for game in range(games)]
    if workers == 1:
        results = map(_game_rows, jobs)
    else:
        with Pool(workers) as pool:
            results = pool.map(_game_rows, jobs, chunksize=50)
    rows = [row for game_rows in results for row in game_rows]
    columns = np.array(rows, dtype=np.int64).T
    return dict(zip(("mine", "theirs", "label", "game", "moves"), columns))


def split_by_game(data, seed=0, fractions=(0.70, 0.15, 0.15)):
    """Train, validation and test index arrays, with whole games in one part only.

    The agent always answers a position the same way, so early positions (the empty board, for one) turn up in many
    games. Any validation or test position that also appears in training is dropped, so it can't be remembered.
    """
    games = np.random.default_rng(seed).permutation(np.unique(data["game"]))
    n_train, n_val = round(fractions[0] * len(games)), round(fractions[1] * len(games))
    parts = [np.flatnonzero(np.isin(data["game"], chosen))
             for chosen in (games[:n_train], games[n_train:n_train + n_val], games[n_train + n_val:])]
    seen = set(zip(data["mine"][parts[0]], data["theirs"][parts[0]]))
    for i in (1, 2):
        keep = [(m, t) not in seen for m, t in zip(data["mine"][parts[i]], data["theirs"][parts[i]])]
        parts[i] = parts[i][np.array(keep, dtype=bool)]
    return tuple(parts)


if __name__ == "__main__":
    data = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **data)
    print(f"{GAMES} games, {len(data['label'])} positions -> {OUTPUT}")

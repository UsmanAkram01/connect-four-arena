"""Experiment 2: a round robin between six agents, 100 games per pairing.

Run from the project folder:  .venv\\Scripts\\python -m experiments.tournament
Writes one row per game to results/tournament.csv. If the run stops, start it again: games already in the file are
skipped. For a short check first:  .venv\\Scripts\\python -m experiments.tournament --openings 1 --output results/trial.csv
"""

import argparse
import csv
import itertools
import random
from pathlib import Path

from src.agents import RandomAgent
from src.board import Board
from src.heuristic import evaluate
from src.network import Network, make_evaluate
from src.search import AlphaBetaAgent, IterativeDeepeningAgent, MinimaxAgent

OPENINGS = 50
OUTPUT = Path("results/tournament.csv")
COLUMNS = ["x_agent", "o_agent", "opening", "result", "moves", "plies",
           "x_mean_depth", "o_mean_depth", "x_mean_seconds", "o_mean_seconds", "x_nodes", "o_nodes"]


def make_agents():
    """name -> a function that creates the agent for one game, given that game's seed.

    Only Random uses the seed; the other agents always play the same move in the same position. A fresh, seeded
    Random for each game means a restarted run plays exactly the same games as an uninterrupted one.
    """
    network = make_evaluate(Network.load())
    return {
        "Random": lambda seed: RandomAgent(seed),
        "Minimax d4 (heuristic)": lambda seed: MinimaxAgent(4, evaluate),
        "Alpha-beta d5 (heuristic)": lambda seed: AlphaBetaAgent(5, evaluate, ordered=True),
        "Alpha-beta d5 (network)": lambda seed: AlphaBetaAgent(5, network, ordered=True),
        "Deepening 0.1 s (heuristic)": lambda seed: IterativeDeepeningAgent(0.1, evaluate),
        "Deepening 0.1 s (network)": lambda seed: IterativeDeepeningAgent(0.1, network),
    }


def openings(count=OPENINGS, seed=0):
    """Different random 4-move starts after which the player to move (X) cannot win at once."""
    rng = random.Random(seed)
    found = []
    while len(found) < count:
        moves = "".join(str(rng.randrange(7)) for _ in range(4))
        board = play(moves)
        if moves in found or board is None or board.is_over():
            continue
        if any(board.drop(column).last_mover_won for column in board.legal_moves()):
            continue
        found.append(moves)
    return found


def play(moves):
    """The board after these moves, or None if one of them is illegal (a full column)."""
    board = Board()
    for column in map(int, moves):
        if column not in board.legal_moves():
            return None
        board = board.drop(column)
    return board


def play_game(x_name, o_name, opening, agents):
    """One game from the opening to the end. Returns a row for the CSV."""
    seed = f"{x_name} | {o_name} | {opening}"
    x_agent, o_agent = agents[x_name](seed), agents[o_name](seed)
    board, moves = play(opening), opening
    stats = {"X": [], "O": []}
    while not board.is_over():
        player = board.player
        move = (x_agent if player == "X" else o_agent).choose(board)
        stats[player].append(move)
        moves += str(move.column)
        board = board.drop(move.column)

    def mean(side, field):
        values = [getattr(move, field) for move in stats[side]]
        return round(sum(values) / len(values), 4) if values else 0

    return {
        "x_agent": x_name, "o_agent": o_name, "opening": opening,
        "result": board.winner() or "draw", "moves": moves, "plies": len(moves),
        "x_mean_depth": mean("X", "depth"), "o_mean_depth": mean("O", "depth"),
        "x_mean_seconds": mean("X", "seconds"), "o_mean_seconds": mean("O", "seconds"),
        "x_nodes": sum(move.nodes for move in stats["X"]), "o_nodes": sum(move.nodes for move in stats["O"]),
    }


def finished_games(path):
    """(x_agent, o_agent, opening) of every game already saved, so a restarted run can skip them."""
    if not path.exists():
        return set()
    with path.open(newline="") as file:
        return {(row["x_agent"], row["o_agent"], row["opening"]) for row in csv.DictReader(file)}


def main(count=OPENINGS, output=OUTPUT, agents=None):
    agents = agents or make_agents()
    starts = openings(count)
    done = finished_games(output)
    games = [(x, o, opening)
             for a, b in itertools.combinations(agents, 2)
             for opening in starts
             for x, o in ((a, b), (b, a))]  # each opening twice, sides swapped
    todo = [game for game in games if game not in done]
    print(f"{len(games)} games in total, {len(games) - len(todo)} already saved, {len(todo)} to play", flush=True)

    output.parent.mkdir(exist_ok=True)
    new_file = not output.exists()
    with output.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for number, (x, o, opening) in enumerate(todo, start=1):
            writer.writerow(play_game(x, o, opening, agents))
            file.flush()  # every finished game is on disk at once
            if number % 25 == 0 or number == len(todo):
                print(f"{number}/{len(todo)} games played", flush=True)
    print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--openings", type=int, default=OPENINGS, help="openings per pairing (each played twice)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    main(arguments.openings, arguments.output)
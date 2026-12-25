"""Experiment 2, a closer look: where the network lost to the hand-written heuristic.

Run from the project folder:  .venv\\Scripts\\python -m experiments.lost_games
Reads results/tournament.csv and writes results/lost_games.txt.

For each loss, a deeper search (alpha-beta, 8 moves ahead, scoring only wins and losses) finds the network's first
move after which its opponent can force a win. If the network was already lost before its first move, the opening
decided the game. "Not lost" only means no forced loss within 8 moves. Takes under a minute.
"""

import csv
from pathlib import Path

from src.heuristic import evaluate as heuristic
from src.network import Network, make_evaluate
from src.search import WIN_SCORE, AlphaBetaAgent, alphabeta, no_evaluation
from experiments.tournament import play

INPUT = Path("results/tournament.csv")
OUTPUT = Path("results/lost_games.txt")
PAIRINGS = [  # (heuristic agent, network agent, how many losses to show)
    ("Alpha-beta d5 (heuristic)", "Alpha-beta d5 (network)", 3),
    ("Deepening 0.1 s (heuristic)", "Deepening 0.1 s (network)", 2),
]
SOLVE_DEPTH = 8  # 10 would see further, but takes up to 9 s per early position instead of 0.5 s


def forced_win(board, depth=SOLVE_DEPTH):
    """Plies until the player to move wins by force, or None if no forced win is seen within `depth`."""
    score, _, _ = alphabeta(board, depth, no_evaluation, ordered=True)
    return depth - (score - WIN_SCORE) if score > WIN_SCORE / 2 else None


def is_lost(board, depth=SOLVE_DEPTH):
    """True if the player to move loses by force within `depth` plies."""
    score, _, _ = alphabeta(board, depth, no_evaluation, ordered=True)
    return score < -WIN_SCORE / 2


def first_network_board(row, network_side):
    """The position when the network moves for the first time."""
    board = play(row["opening"])
    for column in map(int, row["moves"][4:]):
        if board.player == network_side:
            return board
        board = board.drop(column)
    return board


def first_mistake(row, network_side):
    """The network's first move that turned a position it could hold into a forced loss, or None if the
    position was already lost before the network moved at all."""
    board = play(row["opening"])
    for ply, column in enumerate(map(int, row["moves"][4:]), start=4):
        if board.player == network_side:
            if is_lost(board):
                return None  # every move loses here: the damage was done earlier, or by the opening
            if forced_win(board.drop(column)) is not None:
                return ply, board, column
        board = board.drop(column)
    return None


def network_losses(rows, heuristic_name, network_name):
    """Games the network lost in this pairing, shortest first, with the side it played."""
    losses = []
    for row in rows:
        if {row["x_agent"], row["o_agent"]} == {heuristic_name, network_name}:
            network_side = "X" if row["x_agent"] == network_name else "O"
            if row["result"] not in (network_side, "draw"):
                losses.append((row, network_side))
    return sorted(losses, key=lambda loss: int(loss[0]["plies"]))


def describe(row, network_side, mistake, network_eval):
    ply, board, column = mistake
    safe = [c for c in board.legal_moves() if c != column and forced_win(board.drop(c)) is None]
    heuristic_choice = AlphaBetaAgent(5, heuristic, ordered=True).choose(board).column
    lines = [
        f"Game {row['x_agent']} (X) vs {row['o_agent']} (O), opening {row['opening']}, moves {row['moves']}",
        f"The network played {network_side}. Its mistake was move {ply + 1}, column {column + 1}:",
        str(board),
        f"After it, the opponent wins by force in {forced_win(board.drop(column))} more moves.",
        f"Columns that avoided a forced loss: {', '.join(str(c + 1) for c in safe) or 'none found'}."
        f" Alpha-beta depth 5 with the heuristic would play column {heuristic_choice + 1}.",
        "What a depth-5 search with each evaluation thought of each move, from the network's side "
        "(higher is better for the network; about 1,000,000 means it saw its own loss):",
    ]
    for c in safe + [column]:
        child = board.drop(c)
        label = "mistake" if c == column else "safe"
        by_network = -alphabeta(child, 4, network_eval, ordered=True)[0]
        by_heuristic = -alphabeta(child, 4, heuristic, ordered=True)[0]
        lines.append(f"  column {c + 1} ({label}): network {by_network:+.0f}, heuristic {by_heuristic:+.0f}")
    return "\n".join(lines)


def main(input_path=INPUT, output=OUTPUT):
    with input_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    network_eval = make_evaluate(Network.load())
    report = []
    shown = set()  # the two network agents sometimes made the very same mistake; show each one once
    for heuristic_name, network_name, show in PAIRINGS:
        losses = network_losses(rows, heuristic_name, network_name)
        from_start = sum(is_lost(first_network_board(row, side)) for row, side in losses)
        mistakes = []
        for row, side in losses:
            if len(mistakes) == show:
                break
            mistake = first_mistake(row, side)
            if mistake is not None:
                _, board, column = mistake
                if (board, column) not in shown:
                    mistakes.append((row, side, mistake))
                    shown.add((board, column))
        report.append(f"== {network_name} against {heuristic_name}: {len(losses)} losses ==")
        report.append(f"Already lost when the network first moved: {from_start} of {len(losses)}.")
        report.append(f"The {len(mistakes)} shortest losses with a clear mistake:\n")
        for row, side, mistake in mistakes[:show]:
            report.append(describe(row, side, mistake, network_eval) + "\n")
        print(f"{network_name}: {len(losses)} losses, {from_start} lost from the start", flush=True)
    output.write_text("\n".join(report), encoding="utf-8")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
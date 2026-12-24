"""Experiment 2 statistics: win/draw/loss tables with 95% confidence intervals, and the depth each agent reached.

Run from the project folder:  .venv\\Scripts\\python -m experiments.tournament_stats
Reads results/tournament.csv and writes results/tournament_pairings.csv and results/tournament_agents.csv.

Score = (wins + draws / 2) / games, so 0.5 means even. The two games played from one opening are related (same start,
sides swapped), so the confidence intervals resample whole openings, not single games (a bootstrap).
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

INPUT = Path("results/tournament.csv")
PAIRINGS = Path("results/tournament_pairings.csv")
AGENTS = Path("results/tournament_agents.csv")
RESAMPLES = 10_000


def load(path=INPUT):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def points(row, agent):
    """1 for a win, 0.5 for a draw, 0 for a loss, from this agent's side."""
    side = "X" if row["x_agent"] == agent else "O"
    return 0.5 if row["result"] == "draw" else float(row["result"] == side)


def confidence_interval(points_by_opening, seed=0):
    """95% interval for the mean score: resample the openings with replacement, many times."""
    totals = np.array([sum(p) for p in points_by_opening.values()])
    games = sum(len(p) for p in points_by_opening.values())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(totals), size=(RESAMPLES, len(totals)))
    scores = totals[picks].sum(axis=1) / games
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def summary(games, agent):
    """Wins, draws, losses, score and its interval for one agent over these games."""
    by_opening = defaultdict(list)
    for row in games:
        by_opening[row["opening"]].append(points(row, agent))
    results = [point for game in by_opening.values() for point in game]
    low, high = confidence_interval(by_opening)
    return {
        "games": len(results), "wins": results.count(1.0), "draws": results.count(0.5), "losses": results.count(0.0),
        "score": round(sum(results) / len(results), 3), "ci_low": round(low, 3), "ci_high": round(high, 3),
    }


def agent_moves(row, side):
    """Moves this side made itself: the 4 opening moves don't count, and X moves first after them."""
    made = int(row["plies"]) - 4
    return (made + 1) // 2 if side == "X" else made // 2


def mean_depth_and_time(rows, agent):
    """Average depth reached and seconds per move, over every move the agent made."""
    moves = depth = seconds = 0
    for row in rows:
        for side in "XO":
            if row[f"{side.lower()}_agent"] == agent:
                n = agent_moves(row, side)
                moves += n
                depth += n * float(row[f"{side.lower()}_mean_depth"])
                seconds += n * float(row[f"{side.lower()}_mean_seconds"])
    return round(depth / moves, 2), round(seconds / moves, 4)


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(input_path=INPUT, pairings_path=PAIRINGS, agents_path=AGENTS):
    rows = load(input_path)
    agents = list(dict.fromkeys(name for row in rows for name in (row["x_agent"], row["o_agent"])))

    pairing_rows = []
    for agent in agents:
        for opponent in agents:
            if agent != opponent:
                games = [row for row in rows if {row["x_agent"], row["o_agent"]} == {agent, opponent}]
                pairing_rows.append({"agent": agent, "opponent": opponent, **summary(games, agent)})

    agent_rows = []
    for agent in agents:
        games = [row for row in rows if agent in (row["x_agent"], row["o_agent"])]
        depth, seconds = mean_depth_and_time(rows, agent)
        agent_rows.append({"agent": agent, **summary(games, agent), "mean_depth": depth, "mean_seconds_per_move": seconds})
    agent_rows.sort(key=lambda row: -row["score"])

    write(pairings_path, pairing_rows)
    write(agents_path, agent_rows)
    for row in agent_rows:
        print(f"{row['agent']:28} score {row['score']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]  "
              f"depth {row['mean_depth']:.2f}")
    print(f"saved {pairings_path} and {agents_path}")


if __name__ == "__main__":
    main()
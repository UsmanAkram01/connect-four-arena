"""The Results tab: both experiments, read from the files in results/ every time the page is drawn.

Nothing here is typed in by hand, so the page always matches the result files.
"""

import csv
from collections import defaultdict
from pathlib import Path

import streamlit as st

RESULTS = Path(__file__).parent.parent / "results"
METHODS = {"minimax": "Minimax", "alpha-beta": "Alpha-beta", "alpha-beta, centre first": "Alpha-beta, centre first"}
# Head-to-head colours: red = lost, grey = even, blue = won (a diverging scale with a neutral middle)
LOSS, EVEN, WIN = (192, 57, 43), (236, 233, 225), (31, 95, 209)


def read(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def pruning_averages():
    """{depth: {method: mean positions visited}} over the fixed test positions."""
    totals = defaultdict(lambda: defaultdict(list))
    for row in read("pruning.csv"):
        totals[int(row["depth"])][row["method"]].append(int(row["nodes"]))
    return {depth: {method: sum(n) / len(n) for method, n in by_method.items()} for depth, by_method in sorted(totals.items())}


def agents():
    """Rows of tournament_agents.csv, best score first."""
    return sorted(read("tournament_agents.csv"), key=lambda row: float(row["score"]), reverse=True)


def head_to_head():
    """{agent: {opponent: {"score", "ci_low", "ci_high", "wins", "draws", "losses"}}}"""
    grid = defaultdict(dict)
    for row in read("tournament_pairings.csv"):
        grid[row["agent"]][row["opponent"]] = {
            key: float(row[key]) if key.startswith(("score", "ci")) else int(row[key])
            for key in ("score", "ci_low", "ci_high", "wins", "draws", "losses")
        }
    return grid


def colour(score):
    """Background for a head-to-head score from 0 to 1, and a text colour that stays readable on it."""
    pole = WIN if score >= 0.5 else LOSS
    t = abs(score - 0.5) * 2  # 0 at an even score, 1 at always won or always lost
    rgb = [round(e + (p - e) * t) for e, p in zip(EVEN, pole)]
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})", ("#ffffff" if t > 0.55 else "#1d1d1f")


def head_to_head_html(names, grid):
    header = "".join(f"<th>{i}</th>" for i in range(1, len(names) + 1))
    rows = []
    for i, name in enumerate(names, 1):
        cells = []
        for opponent in names:
            if opponent == name:
                cells.append('<td class="c4-self">–</td>')
                continue
            pair = grid[name][opponent]
            background, text = colour(pair["score"])
            tip = (f"{name} against {opponent}: score {pair['score']:g}, {pair['wins']} W, {pair['draws']} D, {pair['losses']} L, "
                   f"95% CI {pair['ci_low']:g} to {pair['ci_high']:g}")
            cells.append(f'<td style="background: {background}; color: {text}" title="{tip}">{pair["score"]:.2f}</td>')
        rows.append(f'<tr><th class="c4-name">{i}. {name}</th>{"".join(cells)}</tr>')
    return (
        '<div class="c4-grid-box"><table class="c4-grid"><thead><tr><th></th>' + header + "</tr></thead><tbody>" + "".join(rows)
        + "</tbody></table></div>"
    )


def show():
    st.subheader("Experiment 1: how much pruning saves")
    st.image(str(RESULTS / "pruning.png"))
    averages = pruning_averages()
    st.dataframe(
        [{"Depth": depth, **{METHODS[m]: f"{averages[depth][m]:,.0f}" for m in METHODS}} for depth in averages],
        hide_index=True,
    )
    deepest = max(averages)
    saving = averages[deepest]["minimax"] / averages[deepest]["alpha-beta, centre first"]
    st.caption(
        f"Mean positions visited over the fixed test positions (results/pruning.csv). At depth {deepest}, alpha-beta "
        f"with centre-first ordering visits about {saving:.0f} times fewer positions than plain minimax."
    )

    st.subheader("Experiment 2: round-robin tournament")
    rows = agents()
    games = sum(int(row["games"]) for row in rows) // 2  # every game has two players
    st.dataframe(
        [
            {
                "Agent": row["agent"],
                "Wins": int(row["wins"]),
                "Draws": int(row["draws"]),
                "Losses": int(row["losses"]),
                "Score": f"{float(row['score']):.3f}",
                "95% CI": f"{float(row['ci_low']):.3f} to {float(row['ci_high']):.3f}",
                "Mean depth": f"{float(row['mean_depth']):.2f}",
                "Seconds per move": f"{float(row['mean_seconds_per_move']):.3f}",
            }
            for row in rows
        ],
        hide_index=True,
    )
    st.caption(
        f"{games:,} games (results/tournament_agents.csv). Score = (wins + draws / 2) / games. Each pairing plays "
        "every opening twice, once with each colour; the 95% confidence interval comes from resampling the openings."
    )

    st.markdown("**Head to head:** the score of each row's agent against each column's agent.")
    names = [row["agent"] for row in rows]
    st.html(head_to_head_html(names, head_to_head()))
    st.caption("1 = won every game, 0.5 = even, 0 = lost every game. On a computer, point at a square for wins, draws, losses and "
               "the 95% CI (results/tournament_pairings.csv).")

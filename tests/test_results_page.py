import csv

import pytest

from streamlit.testing.v1 import AppTest

from src.results_page import RESULTS, agents, head_to_head, pruning_averages


def test_pruning_averages_match_the_csv():
    averages = pruning_averages()
    assert sorted(averages) == list(range(2, 9))
    with (RESULTS / "pruning.csv").open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["depth"] == "8" and row["method"] == "minimax"]
    assert averages[8]["minimax"] == sum(int(row["nodes"]) for row in rows) / len(rows)
    assert set(averages[8]) == {"minimax", "alpha-beta", "alpha-beta, centre first"}


def test_agents_are_sorted_best_first():
    rows = agents()
    assert len(rows) == 6
    scores = [float(row["score"]) for row in rows]
    assert scores == sorted(scores, reverse=True)


def test_head_to_head_grid_has_every_pairing_once_each_way():
    names = [row["agent"] for row in agents()]
    grid = head_to_head()
    for a in names:
        for b in names:
            if a != b:
                assert grid[a][b]["score"] + grid[b][a]["score"] == pytest.approx(1)  # one side's wins are the other's losses


def test_results_page_opens():
    app = AppTest.from_string("from src.results_page import show\nshow()", default_timeout=20).run()
    assert not app.exception
    assert len(app.dataframe) == 2  # pruning table and tournament table

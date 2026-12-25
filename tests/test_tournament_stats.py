from experiments.lost_games import forced_win, is_lost, network_losses
from experiments.tournament import play
from experiments.tournament_stats import agent_moves, confidence_interval, points, summary


def game(x, o, result, opening="3333", plies=10):
    return {"x_agent": x, "o_agent": o, "result": result, "opening": opening, "plies": str(plies)}


def test_points_are_from_the_agents_side():
    row = game("A", "B", "X")
    assert (points(row, "A"), points(row, "B")) == (1.0, 0.0)
    assert points(game("A", "B", "draw"), "B") == 0.5


def test_moves_after_the_opening_are_split_between_the_players():
    row = game("A", "B", "X", plies=11)  # 7 moves after the 4-move opening: X made 4, O made 3
    assert (agent_moves(row, "X"), agent_moves(row, "O")) == (4, 3)


def test_summary_counts_and_scores():
    games = [game("A", "B", "X", opening="1111"), game("B", "A", "draw", opening="1111"),
             game("A", "B", "O", opening="2222"), game("B", "A", "X", opening="2222")]
    result = summary(games, "A")
    assert (result["wins"], result["draws"], result["losses"]) == (1, 1, 2)
    assert result["score"] == 0.375
    assert result["ci_low"] <= result["score"] <= result["ci_high"]


def test_interval_is_a_point_when_every_opening_scores_the_same():
    assert confidence_interval({"1111": [1.0, 1.0], "2222": [1.0, 1.0]}) == (1.0, 1.0)


def test_interval_is_repeatable():
    by_opening = {"1111": [1.0, 0.0], "2222": [0.5, 1.0], "3333": [0.0, 0.0]}
    assert confidence_interval(by_opening) == confidence_interval(by_opening)


def test_forced_win_counts_the_moves_to_the_win():
    assert forced_win(play("001122")) == 1  # X completes the bottom row at once
    assert forced_win(play("")) is None


def test_a_double_threat_is_a_forced_loss():
    assert is_lost(play("16263"))  # X has columns 2-4 with both ends open; O can block only one


def test_only_the_networks_losses_are_picked():
    rows = [game("H", "N", "X", plies=20), game("N", "H", "X"), game("H", "N", "draw"), game("N", "H", "O", plies=9)]
    losses = network_losses(rows, "H", "N")
    assert [(row["plies"], side) for row, side in losses] == [("9", "X"), ("20", "O")]
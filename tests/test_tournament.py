import csv

from experiments.tournament import finished_games, main, make_agents, openings, play, play_game
from src.agents import RandomAgent
from src.search import MinimaxAgent

QUICK_AGENTS = {
    "Random": lambda seed: RandomAgent(seed),
    "Minimax d1": lambda seed: MinimaxAgent(1),
}


def test_openings_are_different_repeatable_and_fair():
    starts = openings(50)
    assert len(set(starts)) == 50
    assert starts == openings(50)
    for moves in starts:
        board = play(moves)
        assert len(moves) == 4 and not board.is_over()
        assert not any(board.drop(column).last_mover_won for column in board.legal_moves())


def test_play_rejects_a_move_into_a_full_column():
    assert play("0000000") is None


def test_a_game_is_played_to_the_end_and_recorded():
    row = play_game("Minimax d1", "Random", "3333", QUICK_AGENTS)
    board = play(row["moves"])
    assert board.is_over()
    assert row["moves"].startswith("3333") and row["plies"] == len(row["moves"])
    assert row["result"] == (board.winner() or "draw")
    assert (row["x_agent"], row["o_agent"]) == ("Minimax d1", "Random")


def test_random_plays_the_same_moves_in_the_same_game():
    first = play_game("Random", "Random", "3333", QUICK_AGENTS)["moves"]
    assert play_game("Random", "Random", "3333", QUICK_AGENTS)["moves"] == first


def test_each_opening_is_played_twice_with_sides_swapped(tmp_path):
    output = tmp_path / "games.csv"
    main(2, output, QUICK_AGENTS)
    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 4
    for opening in openings(2):
        sides = {(row["x_agent"], row["o_agent"]) for row in rows if row["opening"] == opening}
        assert sides == {("Random", "Minimax d1"), ("Minimax d1", "Random")}


def test_a_stopped_run_carries_on_where_it_stopped(tmp_path):
    output = tmp_path / "games.csv"
    main(2, output, QUICK_AGENTS)
    complete = output.read_text()
    output.write_text("".join(complete.splitlines(keepends=True)[:3]))  # header and 2 of the 4 games
    assert len(finished_games(output)) == 2
    main(2, output, QUICK_AGENTS)
    assert output.read_text() == complete
    main(2, output, QUICK_AGENTS)  # nothing left to play: the file stays the same
    assert output.read_text() == complete


def test_the_six_tournament_agents_have_different_names():
    agents = make_agents()
    assert len(agents) == 6
    assert all(agents[name]("seed").choose(play("3333")).column in range(7) for name in agents)
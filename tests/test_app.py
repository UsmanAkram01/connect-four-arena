"""Runs the real app without a browser."""
import pytest
from streamlit.testing.v1 import AppTest


def start():
    app = AppTest.from_file("../app.py", default_timeout=20)
    app.session_state["pause"] = 0  # no waiting for animations in tests
    app.run()
    assert not app.exception
    return app


def pieces(app):
    board = app.session_state["boards"][-1]
    return board.moves


def test_app_opens_with_an_empty_board():
    app = start()
    assert pieces(app) == 0
    assert all(not app.button(key=f"column-{c}").disabled for c in range(7))


def test_clicking_a_column_plays_you_and_the_computer():
    app = start()
    app.button(key="column-3").click().run()
    assert not app.exception
    assert pieces(app) == 2
    assert app.session_state["boards"][-1].cell(3, 0) == "X"


def test_computer_can_start():
    app = start()
    app.segmented_control(key="starter").set_value("Computer").run()
    assert not app.exception
    assert pieces(app) == 1


def test_undo_takes_back_your_move_and_the_reply():
    app = start()
    app.button(key="column-3").click().run()
    app.button(key="undo").click().run()
    assert pieces(app) == 0


def test_buttons_are_off_when_the_game_is_over_and_new_game_resets():
    app = start()
    for _ in range(21):
        board = app.session_state["boards"][-1]
        if board.is_over():
            break
        app.button(key=f"column-{board.legal_moves()[0]}").click().run()
        assert not app.exception
    assert app.session_state["boards"][-1].is_over()
    assert all(app.button(key=f"column-{c}").disabled for c in range(7))
    app.button(key="new-game").click().run()
    assert pieces(app) == 0


def test_minimax_can_be_chosen_and_blocks_a_line_of_three():
    app = start()
    app.selectbox(key="opponent").set_value("Minimax (depth 4)").run()
    for _ in range(3):
        app.button(key="column-3").click().run()
    assert not app.exception
    column = [app.session_state["boards"][-1].cell(3, row) for row in range(4)]
    assert column == ["X", "X", "X", "O"]

def test_difficulty_buttons_pick_the_opponent():
    app = start()
    assert app.session_state["opponent"] == "Alpha-beta (depth 4)"  # Medium
    app.segmented_control(key="level").set_value("Easy").run()
    assert app.session_state["opponent"] == "Random"
    app.segmented_control(key="level").set_value("Hard").run()
    assert app.session_state["opponent"] == "Iterative deepening (1 second)"


def test_choosing_from_more_opponents_updates_the_difficulty():
    app = start()
    app.selectbox(key="opponent").set_value("Random").run()
    assert app.session_state["level"] == "Easy"
    app.selectbox(key="opponent").set_value("Network (alpha-beta depth 4)").run()
    assert app.session_state["level"] is None  # not one of the three levels


def test_thinking_box_holds_the_computers_last_move():
    app = start()
    app.button(key="column-3").click().run()
    move = app.session_state["last_move"]
    board = app.session_state["boards"][-1]
    assert "O" in [board.cell(move.column, row) for row in range(6)]
    assert move.nodes > 0  # Medium searches


@pytest.mark.parametrize("opponent", ["Alpha-beta (depth 6)", "Iterative deepening (1 second)", "Network (alpha-beta depth 4)"])
def test_new_opponents_can_be_chosen_and_stop_a_column_of_four(opponent):
    app = start()
    app.selectbox(key="opponent").set_value(opponent).run()
    for _ in range(3):
        app.button(key="column-3").click().run()
    assert not app.exception
    board = app.session_state["boards"][-1]
    assert board.winner() != "X"
    assert "O" in [board.cell(3, row) for row in range(4)]
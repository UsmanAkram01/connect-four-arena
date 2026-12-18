import random

import pytest

from src.board import Board


def play(columns):
    """Board after dropping pieces in the given columns, X first."""
    board = Board()
    for column in columns:
        board = board.drop(column)
    return board


# A full game with no four in a row for either side.
DRAWN_GAME = [int(c) for c in "010101101010232323323232454545545454666666"]


def test_empty_board_has_seven_moves_and_x_to_play():
    board = Board()
    assert board.legal_moves() == [0, 1, 2, 3, 4, 5, 6]
    assert board.player == "X"
    assert board.moves == 0
    assert not board.is_over()


def test_pieces_stack_and_players_alternate():
    board = play([3, 3, 4])
    assert board.cell(3, 0) == "X"
    assert board.cell(3, 1) == "O"
    assert board.cell(4, 0) == "X"
    assert board.cell(3, 2) is None
    assert board.player == "O"


def test_drop_leaves_the_old_board_unchanged():
    before = Board()
    before.drop(3)
    assert before.cell(3, 0) is None
    assert before.moves == 0


@pytest.mark.parametrize(
    "columns, line",
    [
        ([0, 0, 1, 1, 2, 2, 3], {(0, 0), (1, 0), (2, 0), (3, 0)}),
        ([3, 3, 4, 4, 5, 5, 6], {(3, 0), (4, 0), (5, 0), (6, 0)}),
        ([6, 0, 6, 0, 6, 0, 6], {(6, 0), (6, 1), (6, 2), (6, 3)}),
        ([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3], {(0, 0), (1, 1), (2, 2), (3, 3)}),
        ([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3], {(6, 0), (5, 1), (4, 2), (3, 3)}),
    ],
    ids=["horizontal-left", "horizontal-right", "vertical", "diagonal-up", "diagonal-down"],
)
def test_win_in_every_direction(columns, line):
    assert play(columns[:-1]).winner() is None
    board = play(columns)
    assert board.winner() == "X"
    assert board.is_over()
    assert board.legal_moves() == []
    assert set(board.winning_cells()) == line


def test_o_can_win():
    assert play([0, 1, 0, 1, 0, 1, 6, 1]).winner() == "O"


def test_vertical_line_does_not_wrap_into_next_column():
    # X holds the top two squares of column 0 and the bottom two of column 1.
    board = play([6, 0, 6, 0, 0, 0, 0, 5, 0, 5, 1, 4, 1])
    assert [board.cell(0, r) for r in (4, 5)] == ["X", "X"]
    assert [board.cell(1, r) for r in (0, 1)] == ["X", "X"]
    assert board.winner() is None


def test_full_column_is_not_legal_and_raises():
    board = play([0] * 6)
    assert 0 not in board.legal_moves()
    with pytest.raises(ValueError):
        board.drop(0)


@pytest.mark.parametrize("column", [-1, 7])
def test_column_outside_the_board_raises(column):
    with pytest.raises(ValueError):
        Board().drop(column)


def test_no_moves_after_the_game_is_won():
    with pytest.raises(ValueError):
        play([0, 0, 1, 1, 2, 2, 3]).drop(5)


def test_full_board_without_a_line_is_a_draw():
    assert not play(DRAWN_GAME[:-1]).is_draw()
    board = play(DRAWN_GAME)
    assert board.moves == 42
    assert board.winner() is None
    assert board.is_draw()
    assert board.is_over()


def test_mirror_flips_left_and_right():
    assert play([0, 1, 6]).mirror() == play([6, 5, 0])


def test_mirror_twice_gives_the_same_board():
    board = play([0, 1, 6, 3, 3])
    assert board.mirror().mirror() == board


def test_text_display_has_row_one_at_the_bottom():
    lines = str(play([0, 0, 6])).splitlines()
    assert lines[-1] == "1 2 3 4 5 6 7"
    assert lines[-2] == "X . . . . . X"
    assert lines[-3] == "O . . . . . ."
    assert len(lines) == 7


def test_number_of_reachable_positions():
    level = {Board()}
    counts = []
    for _ in range(4):
        level = {board.drop(c) for board in level for c in board.legal_moves()}
        counts.append(len(level))
    assert counts == [7, 49, 238, 1120]


def slow_winner(board):
    """Looks at every line of four square by square, to check the fast version."""
    for c in range(7):
        for r in range(6):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                squares = [(c + i * dc, r + i * dr) for i in range(4)]
                if all(0 <= x < 7 and 0 <= y < 6 for x, y in squares):
                    pieces = {board.cell(x, y) for x, y in squares}
                    if len(pieces) == 1 and None not in pieces:
                        return pieces.pop()
    return None


def test_fast_win_check_agrees_with_slow_one_on_random_games():
    rng = random.Random(1)
    for _ in range(300):
        board = Board()
        while not board.is_over():
            board = board.drop(rng.choice(board.legal_moves()))
            assert board.winner() == slow_winner(board)

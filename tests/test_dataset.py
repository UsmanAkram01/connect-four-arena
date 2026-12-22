import numpy as np
import pytest

from src.board import Board
from src.dataset import LABELS, RAW_FILE, add_mirrors, encode, encode_many, load, parse_line, split, unlzw

EMPTY = ["b"] * 42


def uci_line(squares, label="win"):
    """A UCI row from {name: piece}, where names run a1..a6, b1..g6 (letter = column, number = row from the bottom)."""
    cells = list(EMPTY)
    for name, piece in squares.items():
        column, row = "abcdefg".index(name[0]), int(name[1]) - 1
        cells[column * 6 + row] = piece
    return ",".join(cells + [label])


def test_line_puts_pieces_on_the_right_squares():
    board, label = parse_line(uci_line({"a1": "x", "g6": "o", "d1": "x", "d2": "o"}, "draw"))
    assert board.cell(0, 0) == "X"
    assert board.cell(6, 5) == "O"
    assert board.cell(3, 0) == "X" and board.cell(3, 1) == "O"
    assert LABELS[label] == "draw"


def test_x_is_the_player_to_move_in_every_uci_position():
    board, _ = parse_line(uci_line({"a1": "x", "a2": "o", "b1": "x", "b2": "o"}))
    assert board.player == "X"
    assert board.mine == Board().drop(0).drop(0).drop(1).drop(1).mine


def test_empty_board_encodes_to_zeros():
    assert encode(Board()).shape == (84,)
    assert not encode(Board()).any()


def test_encoding_is_from_the_view_of_the_player_to_move():
    after_one_move = Board().drop(3)  # X played the bottom of column d, so now O is to move
    inputs = encode(after_one_move)
    assert inputs.sum() == 1
    assert inputs[42 + 3 * 6] == 1  # the second half holds the opponent's pieces


def test_encoding_order_matches_the_uci_columns():
    board, _ = parse_line(uci_line({"a1": "x", "g6": "o"}))
    inputs = encode(board)
    assert inputs[0] == 1  # a1, mine
    assert inputs[42 + 41] == 1  # g6, theirs


def test_encode_many_matches_encode():
    boards = [Board(), Board().drop(3), Board().drop(3).drop(4)]
    assert np.array_equal(encode_many(boards), np.stack([encode(b) for b in boards]))


def test_split_is_stratified_disjoint_and_repeatable():
    labels = np.array([0] * 100 + [1] * 40 + [2] * 260)
    train, val, test = split(labels, seed=1)
    assert len(train) + len(val) + len(test) == len(labels)
    assert len(set(train) | set(val) | set(test)) == len(labels)
    for part, share in ((train, 0.70), (val, 0.15), (test, 0.15)):
        for label in range(3):
            expected = share * (labels == label).sum()
            assert abs((labels[part] == label).sum() - expected) <= 1
    again = split(labels, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), again))


def test_mirrors_are_added_except_for_symmetric_boards():
    lopsided = Board().drop(0)
    symmetric = Board().drop(3)
    boards, labels = add_mirrors([lopsided, symmetric], np.array([2, 0]))
    assert boards == [lopsided, symmetric, lopsided.mirror()]
    assert list(labels) == [2, 0, 2]


def test_unlzw_rejects_other_files():
    with pytest.raises(ValueError):
        unlzw(b"PK\x03\x04 not a .Z file")


@pytest.mark.skipif(not RAW_FILE.exists(), reason="run  python -m src.dataset  to download the data")
def test_real_file_has_the_known_counts():
    boards, labels = load()
    assert len(boards) == 67_557
    assert [int((labels == i).sum()) for i in range(3)] == [16_635, 6_449, 44_473]  # loss, draw, win
    assert all(b.moves == 8 and b.player == "X" for b in boards)

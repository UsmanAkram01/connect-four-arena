import random

import numpy as np

from experiments.selfplay import generate, play_game, split_by_game
from src.board import Board


def test_labels_are_the_result_for_the_player_to_move():
    for seed in range(10):
        positions, winner = play_game(random.Random(seed))
        for board, label in positions:
            if winner is None:
                assert label == 1
            else:
                assert label == (2 if board.player == winner else 0)


def test_finished_boards_are_not_included():
    positions, _ = play_game(random.Random(3))
    assert not any(board.is_over() for board, _ in positions)
    assert positions[0][0] == Board()


def test_generate_is_repeatable_and_numbers_the_games():
    first = generate(4, seed=7, workers=1)
    again = generate(4, seed=7, workers=1)
    assert all(np.array_equal(first[key], again[key]) for key in first)
    assert set(first["game"]) == {0, 1, 2, 3}
    assert np.array_equal(first["moves"], [Board(m, t).moves for m, t in zip(first["mine"], first["theirs"])])


def test_split_keeps_each_game_in_one_part_and_drops_repeats():
    data = generate(30, seed=1, workers=1)
    train, val, test = split_by_game(data, seed=0)
    games = [set(data["game"][part]) for part in (train, val, test)]
    assert not (games[0] & games[1] or games[0] & games[2] or games[1] & games[2])
    seen = set(zip(data["mine"][train], data["theirs"][train]))
    for part in (val, test):
        assert not seen & set(zip(data["mine"][part], data["theirs"][part]))

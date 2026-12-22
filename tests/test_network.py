import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

from src.board import Board
from src.dataset import encode
from src.network import MODEL_FILE, Network, make_evaluate
from src.search import WIN_SCORE

ROOT = Path(__file__).parent.parent


def count_net(win_bias=0.0):
    """A one-layer net whose 'win' output = my pieces - their pieces + win_bias."""
    w = np.zeros((84, 3), dtype=np.float32)
    w[:42, 2] = 1
    w[42:, 2] = -1
    b = np.array([0, 0, win_bias], dtype=np.float32)
    return Network([(w, b)])


def test_probabilities_match_a_hand_calculation():
    rng = np.random.default_rng(0)
    layers = [(rng.normal(size=(84, 5)), rng.normal(size=5)), (rng.normal(size=(5, 3)), rng.normal(size=3))]
    x = rng.integers(0, 2, size=(4, 84)).astype(float)
    hidden = np.maximum(x @ layers[0][0] + layers[0][1], 0)
    logits = hidden @ layers[1][0] + layers[1][1]
    expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    got = Network(layers).probabilities(x)
    assert np.allclose(got, expected)
    assert np.allclose(got.sum(axis=1), 1)


def test_save_and_load_give_the_same_answers(tmp_path):
    net = count_net(0.5)
    net.save(tmp_path / "net.npz")
    x = encode(Board().drop(3).drop(2))
    assert np.allclose(Network.load(tmp_path / "net.npz").probabilities(x), net.probabilities(x))


def test_evaluation_is_from_the_view_of_the_player_to_move():
    evaluate = make_evaluate(count_net())
    assert evaluate(Board()) == 0
    assert evaluate(Board().drop(3)) < 0  # O to move, and X has the only piece
    assert evaluate(Board().drop(3).drop(3).drop(4)) < 0
    assert evaluate(Board().drop(3).drop(3)) == 0


def test_evaluation_stays_far_below_a_win():
    evaluate = make_evaluate(count_net(win_bias=100.0))
    assert 0 < evaluate(Board()) <= WIN_SCORE / 100


def test_shipped_network_loads():
    net = Network.load(MODEL_FILE)
    assert net.layers[0][0].shape[0] == 84 and net.layers[-1][0].shape[1] == 3


def random_positions(count, seed=0):
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = Board()
        for _ in range(rng.randint(0, 30)):
            if board.is_over():
                break
            board = board.drop(rng.choice(board.legal_moves()))
        if not board.is_over():
            boards.append(board)
    return boards


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None, reason="needs requirements-train.txt")
def test_numpy_and_keras_agree_on_1000_positions():
    import keras

    model = keras.models.load_model(MODEL_FILE.with_suffix(".keras"))
    x = np.stack([encode(b) for b in random_positions(1000)])
    expected = model.predict(x, verbose=0)
    assert np.abs(Network.load(MODEL_FILE).probabilities(x) - expected).max() < 1e-5

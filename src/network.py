"""The trained network, run with NumPy only, so playing needs no TensorFlow.

The network is trained in Keras (experiments/train_network.py); its weights are saved to a .npz file and this file
repeats the same sums: each hidden layer is inputs @ weights + bias with ReLU, and the last layer uses softmax to give
P(loss), P(draw), P(win) for the player to move.
"""

from pathlib import Path

import numpy as np

from src.dataset import encode

MODEL_FILE = Path(__file__).parent.parent / "models" / "network.npz"
SCALE = 1000  # evaluate() returns SCALE * (P(win) - P(loss)), so at most 1,000: far below a real win (1,000,000)


class Network:
    def __init__(self, layers):
        self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers]

    @classmethod
    def load(cls, path=MODEL_FILE):
        with np.load(path) as saved:
            return cls([(saved[f"w{i}"], saved[f"b{i}"]) for i in range(len(saved.files) // 2)])

    def save(self, path):
        np.savez(path, **{f"{name}{i}": array for i, layer in enumerate(self.layers)
                          for name, array in zip("wb", layer)})

    def probabilities(self, inputs):
        """Rows of P(loss), P(draw), P(win), one row per input row of 84 numbers."""
        x = np.atleast_2d(inputs)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
        x = np.exp(x - x.max(axis=1, keepdims=True))  # subtracting the largest value avoids overflow
        return x / x.sum(axis=1, keepdims=True)


def make_evaluate(network, scale=SCALE):
    """An evaluate(board) for the search: positive when the player to move is likely to win."""

    def evaluate(board):
        loss, _, win = network.probabilities(encode(board))[0]
        return float(scale * (win - loss))

    return evaluate

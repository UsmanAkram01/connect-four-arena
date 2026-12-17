"""What every agent looks like, plus the random one.

An agent has a `name` and a method `choose(board) -> Move`. The app and the tournament only use those two things, so
any new agent that follows this works in both.
"""

import random
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    column: int
    score: float = 0.0  # positive = good for the player who is moving
    nodes: int = 0  # positions visited by the search
    depth: int = 0  # deepest fully searched level
    seconds: float = 0.0


class RandomAgent:
    """Picks any legal column. The weakest opponent, used as a baseline."""

    name = "Random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose(self, board):
        start = time.perf_counter()
        column = self.rng.choice(board.legal_moves())
        return Move(column, seconds=time.perf_counter() - start)

"""Game-tree search. Part 1: minimax. Part 2 adds alpha-beta and iterative deepening."""

import time

from src.agents import Move

WIN_SCORE = 1_000_000  # every evaluate() result must stay well below this


def no_evaluation(board):
    """Used until Part 2 adds the heuristic: every unfinished position counts as equal."""
    return 0.0


def minimax(board, depth, evaluate):
    """Best play for both sides, looking `depth` moves ahead. Returns (score, column, nodes).

    score   positive = good for board's player to move. A faster win scores higher and a slower loss scores higher,
            so a win must be worth a little less the more moves it takes.
    column  the best column, or None when the search stops at this board
    nodes   positions visited, counting this one

    The search stops when the game is over or depth is 0. The score is always from the view of the player to move,
    so a child's score has to change sign before its parent can use it.
    """
    if board.last_mover_won:
        # The player to move has lost. More depth left means it happened sooner, which is worse.
        return -(WIN_SCORE + depth), None, 1
    if board.is_over():
        return 0.0, None, 1
    if depth == 0:
        return evaluate(board), None, 1

    best_score, best_column, nodes = float("-inf"), None, 1
    for column in board.legal_moves():
        reply_score, _, visited = minimax(board.drop(column), depth - 1, evaluate)
        nodes += visited
        score = -reply_score  # what is good for the opponent is bad for us
        if score > best_score:
            best_score, best_column = score, column
    return best_score, best_column, nodes


class MinimaxAgent:
    def __init__(self, depth=4, evaluate=no_evaluation):
        self.depth = depth
        self.evaluate = evaluate
        self.name = f"Minimax (depth {depth})"

    def choose(self, board):
        start = time.perf_counter()
        score, column, nodes = minimax(board, self.depth, self.evaluate)
        return Move(column, score, nodes, self.depth, time.perf_counter() - start)

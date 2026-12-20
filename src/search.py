"""Game-tree search: depth-limited minimax and alpha-beta."""

import time

from src.agents import Move
from src.board import SQUARES

WIN_SCORE = 1_000_000  # every evaluate() result must stay well below this
CENTRE_FIRST = (3, 2, 4, 1, 5, 0, 6)  # columns from the middle outward: usually the strongest moves first

def no_evaluation(board):
    """Default when no evaluation is given: every unfinished position counts as equal."""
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

class TimeUp(Exception):
    """Raised inside the search when the time limit has passed."""


def alphabeta(board, depth, evaluate, alpha=float("-inf"), beta=float("inf"), ordered=False, deadline=None, first=None):
    """Minimax that skips moves which cannot change the result. Returns (score, column, nodes) like minimax.

    alpha    the score the player to move is already sure of from an earlier move
    beta     the score the opponent is already sure of, seen from this player's side. If a move here reaches beta,
             the opponent will never allow this position, so the other moves don't need checking.
    ordered  try centre columns first, which finds good moves sooner and so prunes more
    deadline a time.perf_counter() value; past it, the search stops by raising TimeUp
    first    a column to try before all others, at this board only (iterative deepening passes the last best move)
    """
    if deadline is not None and time.perf_counter() > deadline:
        raise TimeUp
    if board.last_mover_won:
        return -(WIN_SCORE + depth), None, 1
    if board.is_over():
        return 0.0, None, 1
    if depth == 0:
        return evaluate(board), None, 1

    best_score, best_column, nodes = float("-inf"), None, 1
    moves = board.legal_moves()
    if ordered:
        moves = [column for column in CENTRE_FIRST if column in moves]
    if first in moves:
        moves.remove(first)
        moves.insert(0, first)
    for column in moves:
        # The child is scored from the opponent's side, so its window is flipped and negated too.
        reply_score, _, visited = alphabeta(board.drop(column), depth - 1, evaluate, -beta, -alpha, ordered, deadline)
        nodes += visited
        score = -reply_score
        if score > best_score:
            best_score, best_column = score, column
        alpha = max(alpha, score)
        if alpha >= beta:
            break  # the opponent already has a better option earlier on, so stop looking here
    return best_score, best_column, nodes


class AlphaBetaAgent:
    def __init__(self, depth=5, evaluate=no_evaluation, ordered=False):
        self.depth = depth
        self.evaluate = evaluate
        self.ordered = ordered
        self.name = f"Alpha-beta (depth {depth}{', centre first' if ordered else ''})"

    def choose(self, board):
        start = time.perf_counter()
        score, column, nodes = alphabeta(board, self.depth, self.evaluate, ordered=self.ordered)
        return Move(column, score, nodes, self.depth, time.perf_counter() - start)
    
    
def iterative_deepening(board, time_limit, evaluate, ordered=True):
    """Alpha-beta at depth 1, 2, 3... until time runs out. Returns (score, column, nodes, depth).

    The answer comes from the deepest search that finished; a search cut off halfway is thrown away, because it may
    not have looked at the best move yet. Each new depth tries the last best move first, which is usually still best.
    nodes counts finished searches only.
    """
    deadline = time.perf_counter() + time_limit
    # Depth 1 runs without the deadline, so there is always a legal move to return.
    score, column, nodes = alphabeta(board, 1, evaluate, ordered=ordered)
    depth = 1
    # Stop early when the board has no squares left to search, or a forced win or loss has been found.
    while depth < SQUARES - board.moves and abs(score) < WIN_SCORE:
        try:
            new_score, new_column, new_nodes = alphabeta(
                board, depth + 1, evaluate, ordered=ordered, deadline=deadline, first=column
            )
        except TimeUp:
            break
        score, column, nodes, depth = new_score, new_column, nodes + new_nodes, depth + 1
    return score, column, nodes, depth


class IterativeDeepeningAgent:
    def __init__(self, time_limit=0.1, evaluate=no_evaluation, ordered=True):
        self.time_limit = time_limit
        self.evaluate = evaluate
        self.ordered = ordered
        self.name = f"Iterative deepening ({time_limit} s)"

    def choose(self, board):
        start = time.perf_counter()
        score, column, nodes, depth = iterative_deepening(board, self.time_limit, self.evaluate, self.ordered)
        return Move(column, score, nodes, depth, time.perf_counter() - start)
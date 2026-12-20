import random

from src.board import Board
from src.heuristic import LINES, evaluate
from src.search import WIN_SCORE

def random_positions(count, seed=0): # unfinished positions from random games, diff lengths each time
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        board = Board()
        for _ in range(rng.randrange(1, 30)):
            board = board.drop(rng.choice(board.legal_moves()))
            if board.is_over():
                break
        if not board.is_over():
            positions.append(board)
    return positions

def test_there_are_69_lines_of_four():
    assert len(LINES) == 69


def test_every_line_has_four_squares():
    assert all(line.bit_count() == 4 for line in LINES)


def test_no_line_is_listed_twice():
    assert len(set(LINES)) == 69
    
    
def test_empty_board_scores_zero():
    assert evaluate(Board()) == 0


def test_swapping_the_players_flips_the_sign():
    for board in random_positions(200):
        swapped = Board(board.theirs, board.mine)
        assert evaluate(swapped) == -evaluate(board)


def test_scores_stay_far_below_a_win():
    for board in random_positions(200, seed=1):
        assert abs(evaluate(board)) < WIN_SCORE / 100
        
        
def test_centre_piece_gets_a_bonus(): # Bonus points
    from src.heuristic import CENTRE_BONUS
    assert evaluate(Board().drop(0)) == -3  # corner: 3 lines, no bonus
    assert evaluate(Board().drop(3)) == -(7 + CENTRE_BONUS)  # centre: 7 lines plus the bonus
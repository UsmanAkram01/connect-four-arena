import pytest
import random
from src.agents import RandomAgent
from src.board import Board
from src.search import WIN_SCORE, AlphaBetaAgent, IterativeDeepeningAgent, MinimaxAgent, alphabeta, minimax
from src.heuristic import evaluate
from src.search import WIN_SCORE, AlphaBetaAgent, MinimaxAgent, alphabeta, minimax

# X or O to move, and every move loses: the opponent wins 2 or 4 moves from now.
LOSS_IN_TWO = [6, 0, 4, 3, 0, 2, 5, 3, 6, 5, 2, 3]
LOSS_IN_FOUR = [4, 2, 2, 2, 4, 3, 2, 2, 1, 4, 1]


def play(columns):
    board = Board()
    for column in columns:
        board = board.drop(column)
    return board


@pytest.mark.parametrize("depth", [1, 2, 5])
def test_takes_a_win_in_one(depth):
    move = MinimaxAgent(depth).choose(play([0, 0, 1, 1, 2, 2]))
    assert move.column == 3
    assert move.score > WIN_SCORE / 2


def test_blocks_a_loss_in_one():
    assert MinimaxAgent(2).choose(play([6, 0, 6, 1, 5, 2])).column == 3


def test_finds_a_win_in_three_plies():
    board = play([2, 2, 3, 3])  # two in a row with open squares on both sides
    assert MinimaxAgent(2).choose(board).score == 0
    move = MinimaxAgent(3).choose(board)
    assert move.column in (1, 4)
    assert move.score > WIN_SCORE / 2


def test_faster_win_scores_higher():
    win_in_one = MinimaxAgent(3).choose(play([0, 0, 1, 1, 2, 2])).score
    win_in_three = MinimaxAgent(3).choose(play([2, 2, 3, 3])).score
    assert win_in_one > win_in_three


def test_slower_loss_scores_higher():
    loses_in_two = MinimaxAgent(4).choose(play(LOSS_IN_TWO)).score
    loses_in_four = MinimaxAgent(4).choose(play(LOSS_IN_FOUR)).score
    assert loses_in_two < loses_in_four < -WIN_SCORE / 2


def test_evaluation_is_read_from_the_right_players_side():
    def centre_pieces(board):
        centre = [board.cell(3, row) for row in range(6)]
        mine = centre.count(board.player)
        return float(mine - (6 - centre.count(None) - mine))

    move = MinimaxAgent(1, centre_pieces).choose(Board())
    assert (move.column, move.score) == (3, 1.0)


def test_full_board_is_not_scored_by_the_evaluation():
    almost_full = play([int(c) for c in "01010110101023232332323245454554545466666"])
    assert MinimaxAgent(3, lambda board: 50.0).choose(almost_full).score == 0


def test_counts_every_position_it_visits():
    assert MinimaxAgent(1).choose(Board()).nodes == 1 + 7
    assert MinimaxAgent(4).choose(Board()).nodes == 1 + 7 + 49 + 343 + 2401


def test_depth_four_beats_random_in_at_least_95_of_100_games():
    minimax = MinimaxAgent(4)
    wins = 0
    for game in range(100):
        random_agent = RandomAgent(seed=game)
        minimax_side = "X" if game % 2 == 0 else "O"
        board = Board()
        while not board.is_over():
            agent = minimax if board.player == minimax_side else random_agent
            board = board.drop(agent.choose(board).column)
        wins += board.winner() == minimax_side
    print(f"minimax won {wins} of 100")
    assert wins >= 95

@pytest.mark.parametrize("depth", [1, 2, 5])
def test_alphabeta_takes_a_win_in_one(depth):
    move = AlphaBetaAgent(depth).choose(play([0, 0, 1, 1, 2, 2]))
    assert move.column == 3
    assert move.score > WIN_SCORE / 2


def test_alphabeta_blocks_a_loss_in_one():
    assert AlphaBetaAgent(2).choose(play([6, 0, 6, 1, 5, 2])).column == 3


def test_alphabeta_agrees_with_minimax_from_the_start():
    score, column, _ = minimax(Board(), 4, evaluate)
    assert alphabeta(Board(), 4, evaluate)[:2] == (score, column)


def test_alphabeta_visits_fewer_positions_than_minimax():
    assert alphabeta(Board(), 4, evaluate)[2] < minimax(Board(), 4, evaluate)[2]
    
def random_positions(count, seed=0):
    """Unfinished positions from random games of different lengths, including the empty board."""
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        board = Board()
        for _ in range(rng.randrange(0, 30)):
            board = board.drop(rng.choice(board.legal_moves()))
            if board.is_over():
                break
        if not board.is_over():
            positions.append(board)
    return positions


@pytest.mark.slow
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_alphabeta_gives_exactly_the_same_score_as_minimax(depth):
    for board in random_positions(200):
        assert alphabeta(board, depth, evaluate)[0] == minimax(board, depth, evaluate)[0]


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_ordering_does_not_change_the_score(depth):
    for board in random_positions(50):
        plain = alphabeta(board, depth, evaluate)[0]
        assert alphabeta(board, depth, evaluate, ordered=True)[0] == plain


def test_ordering_visits_fewer_positions():
    plain = alphabeta(Board(), 6, evaluate)[2]
    centre_first = alphabeta(Board(), 6, evaluate, ordered=True)[2]
    assert centre_first < plain


def test_ordered_agent_says_so_in_its_name():
    assert AlphaBetaAgent(5, ordered=True).name == "Alpha-beta (depth 5, centre first)"
    assert AlphaBetaAgent(5).name == "Alpha-beta (depth 5)"
    
"-----"

def test_trying_a_move_first_does_not_change_the_score():
    plain = alphabeta(Board(), 5, evaluate)[0]
    for column in range(7):
        assert alphabeta(Board(), 5, evaluate, ordered=True, first=column)[0] == plain


def test_deepening_always_returns_a_legal_move():
    agent = IterativeDeepeningAgent(0.02, evaluate)
    for board in random_positions(30, seed=2):
        assert agent.choose(board).column in board.legal_moves()


def test_deepening_stays_close_to_the_time_limit():
    move = IterativeDeepeningAgent(0.2, evaluate).choose(Board())
    assert move.seconds < 0.3


def test_more_time_reaches_deeper():
    quick = IterativeDeepeningAgent(0.02, evaluate).choose(Board())
    slow = IterativeDeepeningAgent(0.3, evaluate).choose(Board())
    assert slow.depth > quick.depth


def test_deepening_stops_as_soon_as_it_sees_a_win():
    move = IterativeDeepeningAgent(1.0, evaluate).choose(play([0, 0, 1, 1, 2, 2]))
    assert (move.column, move.depth) == (3, 1)
    assert move.seconds < 0.5


def test_deepening_stops_when_the_board_is_nearly_full():
    almost_full = play([int(c) for c in "01010110101023232332323245454554545466666"])
    move = IterativeDeepeningAgent(1.0, evaluate).choose(almost_full)
    assert move.depth == 1
    assert move.seconds < 0.5
    
    
def play_match(agent, opponent, openings=10, seed=0):
    """Games from random 2-move openings, each played twice with sides swapped. Returns agent's wins."""
    rng = random.Random(seed)
    wins = 0
    for _ in range(openings):
        opening = [rng.randrange(7), rng.randrange(7)]
        for agent_side in ("X", "O"):
            board = play(opening)
            while not board.is_over():
                player = agent if board.player == agent_side else opponent
                board = board.drop(player.choose(board).column)
            wins += board.winner() == agent_side
    return wins


@pytest.mark.slow
def test_iterative_deepening_clearly_beats_depth_four_minimax():
    wins = play_match(IterativeDeepeningAgent(0.1, evaluate), MinimaxAgent(4))
    print(f"iterative deepening won {wins} of 20")
    assert wins >= 16
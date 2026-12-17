from src.agents import Move, RandomAgent
from src.board import Board


def play_out(seed):
    """Columns chosen when a random agent plays both sides."""
    agent, board, columns = RandomAgent(seed=seed), Board(), []
    while not board.is_over():
        move = agent.choose(board)
        assert move.column in board.legal_moves()
        board = board.drop(move.column)
        columns.append(move.column)
    return columns


def test_random_agent_plays_legal_moves_until_the_game_ends():
    for seed in range(50):
        assert 7 <= len(play_out(seed)) <= 42


def test_same_seed_gives_the_same_game():
    assert play_out(5) == play_out(5)


def test_different_seeds_give_different_games():
    assert len({tuple(play_out(seed)) for seed in range(10)}) > 1


def test_move_carries_search_details():
    move = RandomAgent(seed=0).choose(Board())
    assert isinstance(move, Move)
    assert (move.score, move.nodes, move.depth) == (0.0, 0, 0)
    assert move.seconds >= 0

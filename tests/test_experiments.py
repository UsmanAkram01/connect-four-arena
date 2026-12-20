from experiments.pruning import fixed_positions


def test_experiment_positions_are_fixed_and_spread_over_the_game():
    first, again = fixed_positions(), fixed_positions()
    assert [moves for moves, _ in first] == [moves for moves, _ in again]
    assert [board.moves for _, board in first] == list(range(4, 24))


def test_experiment_positions_have_no_win_in_one():
    for _, board in fixed_positions():
        assert not board.is_over()
        assert not any(board.drop(column).last_mover_won for column in board.legal_moves())
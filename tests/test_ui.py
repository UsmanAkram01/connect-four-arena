from src.agents import Move
from src.board import Board
from src.ui import board_html, thinking_html


def play(*columns):
    board = Board()
    for column in columns:
        board = board.drop(column)
    return board


def pieces(page):
    """The board part of the page, without the landing script."""
    return page.split("<script>")[0]


def test_empty_board_has_42_holes_and_no_pieces():
    page = board_html(Board())
    assert page.count('class="c4-cell"') == 42
    assert "c4-piece" not in page
    assert "<script>" not in page


def test_only_the_new_piece_falls_and_makes_a_sound():
    page = board_html(play(3, 3), new_piece=(3, 1))
    assert pieces(page).count("c4-piece") == 2
    assert pieces(page).count(" drop") == 1
    assert "c4.land(" in page


def test_winning_line_is_marked():
    won = play(0, 1, 0, 1, 0, 1, 0)  # four in column 0
    page = board_html(won)
    assert page.count("data-win") == 4
    assert page.count(" win") == 4  # glowing straight away when nothing is falling


def test_falling_winner_glows_only_after_it_lands():
    won = play(0, 1, 0, 1, 0, 1, 0)
    page = board_html(won, new_piece=(0, 3), celebrate=True)
    assert pieces(page).count("data-win") == 4
    assert " win" not in pieces(page)  # ui.js adds the glow when the piece lands
    assert "true)" in page  # confetti


def test_thinking_box_shows_the_real_search_numbers():
    page = thinking_html(Move(column=4, score=12, nodes=12345, depth=6, seconds=0.25))
    assert "5" in page  # column 4 is shown as 5
    assert "12,345" in page
    assert "6" in page
    assert "0.25 s" in page


def test_thinking_box_for_random_and_before_the_first_move():
    assert "random" in thinking_html(Move(column=0))
    assert "Make a move" in thinking_html(None)

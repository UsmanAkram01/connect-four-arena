from src.heuristic import LINES

def test_there_are_69_lines_of_four():
    assert len(LINES) == 69


def test_every_line_has_four_squares():
    assert all(line.bit_count() == 4 for line in LINES)


def test_no_line_is_listed_twice():
    assert len(set(LINES)) == 69
"""Connect 4 rules, stored as two integers (a "bitboard").

Each square is one bit. Bits are numbered up the columns, with one spare bit on top of each column:

     6 13 20 27 34 41 48   <- spare row, always 0
     5 12 19 26 33 40 47
     4 11 18 25 32 39 46
     3 10 17 24 31 38 45
     2  9 16 23 30 37 44
     1  8 15 22 29 36 43
     0  7 14 21 28 35 42

So +1 is one square up, +7 is one square right, +8 is up-right and +6 is down-right. The spare row stops a line
from running off the top of one column into the bottom of the next.
"""

COLUMNS = 7
ROWS = 6
SQUARES = COLUMNS * ROWS
DIRECTIONS = (1, 7, 8, 6)  # vertical, horizontal, diagonal up, diagonal down

HEIGHT = ROWS + 1  # bits per column, including the spare one
COLUMN_MASK = (1 << ROWS) - 1


def has_four(pieces):
    """True if this set of pieces contains four in a row."""
    for step in DIRECTIONS:
        pairs = pieces & (pieces >> step)  # squares whose neighbour is also ours
        if pairs & (pairs >> 2 * step):  # two such pairs, two steps apart
            return True
    return False


class Board:
    """One position. It never changes: drop() returns a new board, so undo means keeping the old one."""

    __slots__ = ("mine", "theirs", "moves", "last_mover_won")

    def __init__(self, mine=0, theirs=0):
        self.mine = mine  # pieces of the player to move
        self.theirs = theirs  # pieces of the player who just moved
        self.moves = (mine | theirs).bit_count()
        self.last_mover_won = has_four(theirs)

    @property
    def player(self):
        """Who moves next. X always starts."""
        return "X" if self.moves % 2 == 0 else "O"

    def legal_moves(self):
        """Columns that can be played, left to right. Empty once the game is over."""
        if self.last_mover_won:
            return []
        filled = self.mine | self.theirs
        return [c for c in range(COLUMNS) if not filled >> (c * HEIGHT + ROWS - 1) & 1]

    def drop(self, column):
        """The board after the player to move drops a piece in this column (0-6)."""
        if column not in self.legal_moves():
            raise ValueError(f"column {column} can't be played")
        filled = self.mine | self.theirs
        # Adding 1 at the bottom of a column carries up to its first empty square.
        in_column = filled & (COLUMN_MASK << column * HEIGHT)
        new_piece = in_column + (1 << column * HEIGHT) & ~in_column
        return Board(self.theirs, self.mine | new_piece)

    def winner(self):
        """ "X", "O" or None. Only the player who just moved can have won."""
        if not self.last_mover_won:
            return None
        return "O" if self.player == "X" else "X"

    def is_draw(self):
        return self.moves == SQUARES and not self.last_mover_won

    def is_over(self):
        return self.last_mover_won or self.moves == SQUARES

    def cell(self, column, row):
        """ "X", "O" or None. Row 0 is the bottom."""
        bit = 1 << column * HEIGHT + row
        if self.mine & bit:
            return self.player
        if self.theirs & bit:
            return "O" if self.player == "X" else "X"
        return None

    def winning_cells(self):
        """The (column, row) squares of the winning line, or an empty list."""
        cells = set()
        for start in range(COLUMNS * HEIGHT):
            for step in DIRECTIONS:
                line = [start + i * step for i in range(4)]
                if all(self.theirs >> bit & 1 for bit in line):
                    cells.update(divmod(bit, HEIGHT) for bit in line)
        return sorted(cells)

    def mirror(self):
        """The same position with left and right swapped."""

        def flip(pieces):
            columns = [pieces >> c * HEIGHT & COLUMN_MASK for c in range(COLUMNS)]
            return sum(bits << (COLUMNS - 1 - c) * HEIGHT for c, bits in enumerate(columns))

        return Board(flip(self.mine), flip(self.theirs))

    def __eq__(self, other):
        return isinstance(other, Board) and (self.mine, self.theirs) == (other.mine, other.theirs)

    def __hash__(self):
        return hash((self.mine, self.theirs))

    def __str__(self):
        rows = [" ".join(self.cell(c, r) or "." for c in range(COLUMNS)) for r in reversed(range(ROWS))]
        return "\n".join(rows + ["1 2 3 4 5 6 7"])

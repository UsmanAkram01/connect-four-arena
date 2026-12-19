# To look at all 69 possible lines of four...
# We can use a heuristic to determine which lines are more likely to be completed. 
# For example, we can assign a score to each line based on the number of pieces already in that line and the number of empty spaces. 
# The higher the score, the more likely it is that the line will be completed.

# Across --> 4 col x 6 rows = 24; Up --> 7 col x 3 rows = 21; Diagonal --> 4 x 3 = 12 two times (diag and off-diag), so 24; Total = 69

from src.board import COLUMN_MASK, COLUMNS, HEIGHT, ROWS

DIRECTIONS = ((1,0), (0,1), (1,1), (1,-1)) # across, up and both diags

def all_lines():
    lines = []
    for col in range(COLUMNS):
        for row in range(ROWS):
            for dc, dr in DIRECTIONS:
                last_col, last_row = col + 3 * dc, row + 3 * dr
                if 0 <= last_col < COLUMNS and 0 <= last_row < ROWS:
                    line = 0
                    for i in range(4): # set to 4 because we are looking for lines of four
                        line |= 1 << ((col + i * dc) * HEIGHT + row + i * dr)
                    lines.append(line)
    return lines

LINES = all_lines()

LINE_SCORES = [0, 1, 4, 16]  # a line with 0, 1, 2 or 3 pieces of one player and none of the other
CENTRE = COLUMN_MASK << 3 * HEIGHT  # every square of the middle column (column 3)
CENTRE_BONUS = 2  # points per piece in the middle column

def evaluate(board): # def score for the player to move, +ve is good, -ve is bad (good for opponent)
    score = 0
    for line in LINES:
        mine = (board.mine & line).bit_count()
        theirs = (board.theirs & line).bit_count()
        if mine and theirs:
            continue  # both players are in this line, so nobody can complete it
        score += LINE_SCORES[mine] - LINE_SCORES[theirs]
    centre = (board.mine & CENTRE).bit_count() - (board.theirs & CENTRE).bit_count()
    return score + CENTRE_BONUS * centre
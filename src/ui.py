"""HTML for the game page: the board, the status line, the "thinking" box and the end-of-game screen.

The look is in ui.css and the landing effects (clack, shake, confetti) are in ui.js. app.py shows these with st.html.
"""

from pathlib import Path

from src.board import COLUMNS, ROWS

HERE = Path(__file__).parent
COLOURS = {"X": "red", "O": "yellow"}


def read(name):
    """Read on every page run, so a change to ui.css or ui.js shows up without restarting Streamlit."""
    return (HERE / name).read_text(encoding="utf-8")


def style():
    return f"<style>{read('ui.css')}</style>"


def fall_seconds(row):
    """A piece takes longer to reach a lower hole."""
    return round(0.12 + 0.05 * (ROWS - row), 2)


def piece_html(board, column, row, falling, winning, glow_now):
    who = board.cell(column, row)
    if who is None:
        return ""
    classes = ["c4-piece", COLOURS[who]]
    attributes = ""
    if falling:
        classes.append("drop")
        start = -(ROWS - row + 0.5) * 118  # in % of the piece's height: from just above the board
        attributes += f' style="--fall: {fall_seconds(row)}s; --from: {start:.0f}%"'
    if winning:
        attributes += " data-win"
        if glow_now:
            classes.append("win")  # otherwise ui.js lights the line up once the last piece lands
    return f'<div class="{" ".join(classes)}"{attributes}></div>'


def board_html(board, new_piece=None, celebrate=False):
    """The board with its stands. new_piece = (column, row) of a piece that has just been played: it falls in and
    makes the landing sound. celebrate = confetti when it lands."""
    winning = set(board.winning_cells())
    holes = []
    for row in reversed(range(ROWS)):  # HTML draws top to bottom
        for column in range(COLUMNS):
            square = (column, row)
            piece = piece_html(board, column, row, square == new_piece, square in winning, new_piece is None)
            holes.append(f'<div class="c4-cell">{piece}</div>')
    board_id = f"c4-board-{board.moves}"
    page = (
        '<div class="c4-stage"><div class="c4-stand left"></div><div class="c4-stand right"></div>'
        f'<div class="c4-floor"></div><div class="c4-board" id="{board_id}">{"".join(holes)}</div></div>'
    )
    if new_piece:
        column, row = new_piece
        strength = 0.6 + 0.08 * (ROWS - row)  # a longer fall lands louder
        call = f'c4.land("{board_id}", {fall_seconds(row)}, {strength:.2f}, {str(celebrate).lower()});'
        page += f"<script>{read('ui.js')}\n{call}</script>"
    return page


def status_html(text, colour=None):
    dot = f'<span class="c4-dot {colour}"></span>' if colour else ""
    return f'<div class="c4-status">{dot}{text}</div>'


def thinking_html(move):
    """The numbers behind the computer's last move, from its Move."""
    if move is None:
        return '<p class="c4-explain">Make a move and the computer\'s reasoning shows up here.</p>'
    stats = [(move.column + 1, "column chosen")]
    if move.nodes == 0:
        explain = "This opponent picks any free column at random."
    else:
        stats += [(f"{move.nodes:,}", "positions checked"), (move.depth, "moves ahead")]
        explain = (
            f"It looked {move.depth} moves ahead, counting both players' moves, and picked the column whose worst "
            "case was best for it."
        )
    stats.append((f"{move.seconds:.2f} s", "time"))
    boxes = "".join(f'<div class="c4-stat"><b>{value}</b><span>{label}</span></div>' for value, label in stats)
    return f'<div class="c4-stats">{boxes}</div><p class="c4-explain">{explain}</p>'


def result_html(title, subtitle, colour=None):
    chip = f'<div class="c4-chip {colour}"></div>' if colour else ""
    return f'<div class="c4-result">{chip}<div class="c4-big">{title}</div><p class="c4-sub">{subtitle}</p></div>'

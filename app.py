"""Streamlit app: play Connect 4 against an agent."""

import time

import streamlit as st

from src import results_page, ui
from src.agents import RandomAgent
from src.board import COLUMNS, ROWS, Board
from src.heuristic import evaluate
from src.network import Network, make_evaluate
from src.search import AlphaBetaAgent, IterativeDeepeningAgent, MinimaxAgent

AGENTS = {  # name shown in the app -> how to create the agent
    "Random": RandomAgent,
    "Minimax (depth 2)": lambda: MinimaxAgent(2),
    "Minimax (depth 4)": lambda: MinimaxAgent(4),
    "Alpha-beta (depth 4)": lambda: AlphaBetaAgent(4, evaluate, ordered=True),
    "Alpha-beta (depth 6)": lambda: AlphaBetaAgent(6, evaluate, ordered=True),
    "Iterative deepening (1 second)": lambda: IterativeDeepeningAgent(1.0, evaluate),
    "Network (alpha-beta depth 4)": lambda: AlphaBetaAgent(4, make_evaluate(Network.load()), ordered=True),
}
LEVELS = {"Easy": "Random", "Medium": "Alpha-beta (depth 4)", "Hard": "Iterative deepening (1 second)"}
LEVEL_NOTES = {"Easy": "Random moves.", "Medium": "Looks 4 moves ahead.", "Hard": "Thinks for 1 second a move."}
PAUSE = 0.7  # seconds for a falling piece to land before the computer answers (tests set it to 0)


def pause():
    return st.session_state.get("pause", PAUSE)


def you():
    return "O" if st.session_state.starter == "Computer" else "X"


def new_game():
    st.session_state.boards = [Board()]  # every position so far, so undo can step back
    st.session_state.agent = AGENTS[st.session_state.opponent]()
    st.session_state.last_move = None  # for "What the computer was thinking"
    st.session_state.new_piece = None  # (column, row) of the piece to animate
    st.session_state.thinking = you() == "O"  # the computer moves at the end of the next page run


def pick_level():
    level = st.session_state.level
    if level is not None:  # clicking the chosen level again un-selects it: keep the same opponent then
        st.session_state.opponent = LEVELS[level]
        new_game()


def pick_opponent():
    levels = [level for level, name in LEVELS.items() if name == st.session_state.opponent]
    st.session_state.level = levels[0] if levels else None
    new_game()


def place(column):
    board = st.session_state.boards[-1].drop(column)
    st.session_state.boards.append(board)
    row = max(r for r in range(ROWS) if board.cell(column, r))
    st.session_state.new_piece = (column, row)


def your_move(column):
    board = st.session_state.boards[-1]
    if column in board.legal_moves() and not st.session_state.thinking:  # ignores a late click
        place(column)
        st.session_state.thinking = not st.session_state.boards[-1].is_over()


def computer_move():
    """Called at the end of a page run, after your piece is on screen, so you see it land before the reply."""
    # The browser version only sends the page to the screen while Python waits, not while it searches, so wait a
    # moment first. Without this, Hard (which searches for a full second) showed your piece only with its reply.
    time.sleep(0.05)
    start = time.perf_counter()
    move = st.session_state.agent.choose(st.session_state.boards[-1])
    time.sleep(max(0, pause() - (time.perf_counter() - start)))
    place(move.column)
    st.session_state.last_move = move
    st.session_state.thinking = False
    st.rerun()


def undo():
    boards = st.session_state.boards
    boards.pop()
    while boards[-1].player != you():
        boards.pop()
    st.session_state.new_piece = None


def status(board):
    if st.session_state.thinking:
        return ui.status_html("The computer is thinking…", ui.COLOURS[board.player])
    if board.is_draw():
        return ui.status_html("It's a draw.")
    if board.is_over():
        text = "You win! 🎉" if board.winner() == you() else "The computer wins."
        return ui.status_html(text, ui.COLOURS[board.winner()])
    return ui.status_html("Your turn", ui.COLOURS[you()])


@st.dialog("Game over")
def show_result(board):
    if board.is_draw():
        st.html(ui.result_html("It's a draw", "The board is full and nobody got four in a row."))
    elif board.winner() == you():
        your_moves = (board.moves + (you() == "X")) // 2
        text = f"Four in a row in {your_moves} moves. Try a harder level?"
        st.html(ui.result_html("You win!", text, ui.COLOURS[you()]))
    else:
        text = 'Open "What the computer was thinking" to see how it planned it.'
        st.html(ui.result_html("The computer wins", text, ui.COLOURS[board.winner()]))
    with st.container(horizontal=True, key="result-buttons"):
        if st.button("See the board"):
            st.rerun()
        if st.button("Play again", type="primary"):
            new_game()
            st.rerun()


st.set_page_config(page_title="Connect-Four Arena", page_icon="🔴")
st.session_state.setdefault("level", "Medium")
st.session_state.setdefault("opponent", LEVELS["Medium"])
st.session_state.setdefault("starter", "You")
if "boards" not in st.session_state:
    new_game()
board = st.session_state.boards[-1]

st.html(ui.style())
st.html('<h1 class="c4-title"><span class="r">Connect</span>-<span class="y">Four</span> Arena</h1>')
st.caption("Get four in a row before the computer does.")

play_tab, results_tab = st.tabs(["Play", "Results"])
with play_tab:
    st.segmented_control("Difficulty", list(LEVELS), key="level", on_change=pick_level, width="stretch")
    if st.session_state.level:
        st.caption(LEVEL_NOTES[st.session_state.level])
    with st.expander("More opponents"):
        st.selectbox("Opponent", list(AGENTS), key="opponent", on_change=pick_opponent)
    st.segmented_control(
        "Who starts?", ["You", "Computer"], key="starter", required=True, on_change=new_game, width="stretch"
    )

    st.html(status(board))
    with st.container(key="drop"):
        for c in range(COLUMNS):
            playable = c in board.legal_moves() and not st.session_state.thinking
            st.button("▼", key=f"column-{c}", help=f"Drop in column {c + 1}", disabled=not playable,
                      on_click=your_move, args=(c,))

    new_piece, st.session_state.new_piece = st.session_state.new_piece, None  # animate a piece only once
    celebrate = new_piece is not None and board.winner() == you()
    st.html(ui.board_html(board, new_piece, celebrate), unsafe_allow_javascript=True)

    with st.container(horizontal=True, key="actions"):
        your_moves_made = len(st.session_state.boards) > (2 if you() == "O" else 1)
        st.button("↶ Undo", key="undo", disabled=st.session_state.thinking or not your_moves_made, on_click=undo)
        st.button("New game", key="new-game", type="primary", on_click=new_game)

    with st.expander("What the computer was thinking", expanded=True):
        st.html(ui.thinking_html(st.session_state.last_move))
with results_tab:
    results_page.show()

if st.session_state.thinking:
    computer_move()
elif board.is_over() and st.session_state.get("announced") != board:
    st.session_state.announced = board  # show the pop-up once per finished game
    time.sleep(2 * pause())  # let the winning line light up first
    show_result(board)

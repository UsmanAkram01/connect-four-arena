"""Plain Streamlit app: play Connect 4 against an agent."""

import streamlit as st

from src.agents import RandomAgent
from src.board import COLUMNS, ROWS, Board
from src.heuristic import evaluate
from src.network import Network, make_evaluate
from src.search import AlphaBetaAgent, IterativeDeepeningAgent, MinimaxAgent

AGENTS = {  # name shown in the app -> how to create the agent
    "Random": RandomAgent,
    "Minimax (depth 2)": lambda: MinimaxAgent(2),
    "Minimax (depth 4)": lambda: MinimaxAgent(4),
    "Alpha-beta (depth 6)": lambda: AlphaBetaAgent(6, evaluate, ordered=True),
    "Iterative deepening (1 second)": lambda: IterativeDeepeningAgent(1.0, evaluate),
    "Network (alpha-beta depth 4)": lambda: AlphaBetaAgent(4, make_evaluate(Network.load()), ordered=True),
}

PIECES = {"X": "🔴", "O": "🟡", None: "⚪"}


def new_game():
    st.session_state.boards = [Board()]  # every position so far, so undo can step back
    st.session_state.agent = AGENTS[st.session_state.get("opponent", "Random")]()
    if you() == "O":
        computer_move()


def you():
    return "O" if st.session_state.get("starter") == "Computer" else "X"


def computer_move():
    board = st.session_state.boards[-1]
    if not board.is_over():
        move = st.session_state.agent.choose(board)
        st.session_state.boards.append(board.drop(move.column))


def your_move(column):
    board = st.session_state.boards[-1]
    if column in board.legal_moves():  # ignores a late click on a full column or finished game
        st.session_state.boards.append(board.drop(column))
        computer_move()


def undo():
    boards = st.session_state.boards
    boards.pop()
    while boards[-1].player != you():
        boards.pop()


def status(board):
    if board.is_draw():
        return "It's a draw."
    if board.is_over():
        return "You win!" if board.winner() == you() else "The computer wins."
    return f"Your turn. You are {PIECES[you()]}"


st.set_page_config(page_title="Connect-Four Arena", page_icon="🔴")
st.title("Connect-Four Arena")

st.selectbox("Opponent", list(AGENTS), key="opponent", on_change=new_game)
st.radio("Who starts?", ["You", "Computer"], key="starter", horizontal=True, on_change=new_game)

if "boards" not in st.session_state:
    new_game()
board = st.session_state.boards[-1]

st.write(status(board))

# One row of 7 buttons above a 7-wide grid. CSS grid keeps them lined up on a phone, where Streamlit would stack them.
st.html(
    """<style>
    .st-key-drop, .board { display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; max-width: 420px; }
    .st-key-drop > *, .st-key-drop .stButton, .st-key-drop button { width: 100% !important; min-width: 0; padding: 0; }
    .board { text-align: center; font-size: 1.8rem; line-height: 1.4; }
    </style>"""
)
with st.container(key="drop"):
    for c in range(COLUMNS):
        st.button(str(c + 1), key=f"column-{c}", disabled=c not in board.legal_moves(), on_click=your_move, args=(c,))
squares = [PIECES[board.cell(c, r)] for r in reversed(range(ROWS)) for c in range(COLUMNS)]
st.html('<div class="board">' + "".join(f"<span>{s}</span>" for s in squares) + "</div>")

with st.container(horizontal=True):
    your_moves_made = len(st.session_state.boards) > (2 if you() == "O" else 1)
    st.button("Undo", key="undo", disabled=not your_moves_made, on_click=undo)
    st.button("New game", key="new-game", on_click=new_game)

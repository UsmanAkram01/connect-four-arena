# Connect-Four Arena

Play Connect 4 against a computer that looks a few moves ahead.

Play it here: https://usmanakram01.github.io/connect-four-arena/ (the first load takes about 10 seconds)

The project compares ways of choosing a move: random play, minimax, alpha-beta pruning and a small neural network.
We want to know whether a network trained on labelled positions beats a hand-written scoring function, first at the
same search depth and then with the same thinking time.

So far you can play against a random opponent, minimax at depth 2 or 4, alpha-beta at depth 6, or iterative deepening
with one second per move. The neural network and the tournament between them aren't built yet.

## Run the game on your computer

You need Python 3.14. On Windows:

```
git clone https://github.com/UsmanAkram01/connect-four-arena.git
cd connect-four-arena
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

On Mac or Linux, replace the two `.venv` lines with `python3.14 -m venv .venv` and `source .venv/bin/activate`.

Run the tests with `python -m pytest`. A few slower checks, such as alpha-beta giving the same scores as minimax, run
with `python -m pytest -m slow` (about a minute and a half).

## Where the code lives

The rules, the opponents and the page are separate files, so each can be changed and tested alone.

| File | What it does |
|---|---|
| `app.py` | The page you play on |
| `src/board.py` | Rules of the game, with the board stored as two integers |
| `src/agents.py` | What every opponent has in common, and the random one |
| `src/heuristic.py` | Scores an unfinished position by counting open lines of four |
| `src/search.py` | Minimax, alpha-beta and iterative deepening |
| `experiments/` | Scripts that measure the search and draw charts |
| `results/` | Measured results, such as how many positions each search visits |
| `index.html` | Runs the same app inside a browser, without a server |
| `tests/` | Tests for all of the above |

## Team

- [@UsmanAkram01](https://github.com/UsmanAkram01)
- [@OmerSubzwari](https://github.com/OmerSubzwari)

## Licence

[MIT](LICENSE)

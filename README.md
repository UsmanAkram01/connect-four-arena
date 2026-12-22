# Connect-Four Arena

Play Connect 4 against a computer that looks a few moves ahead.

Play it here: https://usmanakram01.github.io/connect-four-arena/ (the first load takes about 10 seconds)

The project compares ways of choosing a move: random play, minimax, alpha-beta pruning and a small neural network.
We want to know whether a network trained on labelled positions beats a hand-written scoring function, first at the
same search depth and then with the same thinking time.

So far you can play against a random opponent, minimax at depth 2 or 4, alpha-beta at depth 6, iterative deepening
with one second per move, or alpha-beta at depth 4 that scores positions with the neural network. The tournament
between them isn't built yet.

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
| `src/dataset.py` | Downloads the UCI positions, turns boards into network inputs, splits the data |
| `src/network.py` | Runs the trained network with NumPy, so playing doesn't need TensorFlow |
| `models/` | The trained networks' weights |
| `experiments/` | Scripts that generate self-play games, train the network, measure the search and draw charts |
| `results/` | Measured results, such as how many positions each search visits |
| `index.html` | Runs the same app inside a browser, without a server |
| `tests/` | Tests for all of the above |

## The neural network

The network reads a board as 84 numbers (42 squares for the player to move, 42 for the opponent) and gives the
chances of a loss, a draw and a win. Inside the search, a position scores 1000 × (P(win) − P(loss)).

It learns from two sources:

- **UCI Connect-4** (67,557 positions, CC BY 4.0, see [data/README.md](data/README.md)). Every one of these positions
  has exactly 8 pieces, but the search asks about positions from the whole game.
- **Self-play:** 10,000 games between two alpha-beta players (depth 4, hand-written scoring), each starting with 2-12
  random moves. Each position is labelled with how its game ended. Games are split whole into training, validation
  and test, and test positions that also appear in training are dropped.

Net A learns from the UCI data only; Net B from both. The main score is macro-F1, the average F1 over loss, draw
and win, because two thirds of the UCI positions are wins and guessing "win" every time would look good on accuracy.
Test scores are the mean ± standard deviation over 3 training seeds ([results/network_seeds.csv](results/network_seeds.csv)).

| Model | UCI test macro-F1 | Self-play test macro-F1 |
|---|---|---|
| Always "win" | 0.265 | |
| Logistic regression | 0.499 | |
| Net A (UCI only) | 0.731 ± 0.006 | 0.430 ± 0.020 |
| Net B (UCI + self-play) | 0.628 ± 0.019 | 0.539 ± 0.004 |

Both nets have two hidden layers of 256 and 128 units, the best of three sizes on the validation set
([results/network_sizes.csv](results/network_sizes.csv)). Net A is better on 8-piece positions, but Net B is better at
every stage of the self-play games, most of all near the end ([chart](results/network_by_stage.png)), so Net B plays in
the search. It was picked on
the self-play validation set, not the test set.

The network is slower than the hand-written scoring: 48.8 against 11.5 microseconds per position on our PC. With 0.1
seconds per move, iterative deepening reaches depth 4.7 on average with the network and 5.55 with the hand-written
scoring ([results/eval_speed.csv](results/eval_speed.csv)).

To train it again (about 5 minutes on a CPU):

```
pip install -r requirements-train.txt
python -m src.dataset
python -m experiments.selfplay
python -m experiments.train_network
python -m experiments.plot_network
python -m experiments.eval_speed
```

## Team

- [@UsmanAkram01](https://github.com/UsmanAkram01)
- [@OmerSubzwari](https://github.com/OmerSubzwari)

## Licence

[MIT](LICENSE)

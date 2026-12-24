# Connect-Four Arena

Play Connect 4 against a computer that looks a few moves ahead.

Play it here: https://usmanakram01.github.io/connect-four-arena/ (the first load takes about 10 seconds)

The project compares ways of choosing a move: random play, minimax, alpha-beta pruning and a small neural network.
We want to know whether a network trained on labelled positions beats a hand-written scoring function, first at the
same search depth and then with the same thinking time.

There are three levels: Easy plays random moves, Medium is alpha-beta looking 4 moves ahead, and Hard is iterative
deepening with one second per move. "More opponents" lists every opponent, including alpha-beta that scores positions
with the neural network. The Results tab shows both experiments.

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
If PowerShell refuses to run `.venv\Scripts\activate`, skip that line and start the next commands with
`.venv\Scripts\python -m`, for example `.venv\Scripts\python -m pip install -r requirements-dev.txt`.

Run the tests with `python -m pytest`. A few slower checks, such as alpha-beta giving the same scores as minimax, run
with `python -m pytest -m slow` (about a minute and a half).

## Where the code lives

The rules, the opponents and the page are separate files, so each can be changed and tested alone.

| File | What it does |
|---|---|
| `app.py` | The page you play on, with the Play and Results tabs |
| `src/ui.py`, `ui.css`, `ui.js` | The board, the falling pieces, the landing sound and the end-of-game screen |
| `src/results_page.py` | The Results tab, read from the files in `results/` |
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

## Experiment 1: how much alpha-beta saves

Positions visited, averaged over 20 fixed positions ([results/pruning.csv](results/pruning.csv),
[chart](results/pruning.png)):

| Depth | Minimax | Alpha-beta | Alpha-beta, centre first |
|---|---|---|---|
| 4 | 2,323 | 644 | 290 |
| 6 | 94,086 | 9,316 | 3,450 |
| 8 | 3,672,553 | 128,799 | 40,659 |

At depth 8, alpha-beta that tries the centre columns first visits about 90 times fewer positions than minimax and
takes 0.47 seconds instead of 51.

## Experiment 2: round-robin tournament

Six agents played every other agent 100 times, 1,500 games in all. Each pairing played 50 random four-move openings
twice, once from each side. Score = (wins + draws / 2) / games, and the 95% confidence interval comes from resampling
the openings ([results/tournament_agents.csv](results/tournament_agents.csv)):

| Agent | Score (95% CI) | Wins / draws / losses | Mean depth |
|---|---|---|---|
| Iterative deepening, 0.1 s, hand-written scoring | 0.710 (0.666 to 0.752) | 334 / 42 / 124 | 6.13 |
| Alpha-beta depth 5, hand-written scoring | 0.632 (0.592 to 0.670) | 294 / 44 / 162 | 5.00 |
| Iterative deepening, 0.1 s, network | 0.577 (0.541 to 0.613) | 269 / 39 / 192 | 5.35 |
| Minimax depth 4, hand-written scoring | 0.557 (0.514 to 0.599) | 253 / 51 / 196 | 4.00 |
| Alpha-beta depth 5, network | 0.522 (0.483 to 0.560) | 244 / 34 / 222 | 5.00 |
| Random | 0.002 (0.000 to 0.006) | 1 / 0 / 499 | |

Head to head, the hand-written scoring against the network
([results/tournament_pairings.csv](results/tournament_pairings.csv)):

- **Same depth** (alpha-beta, depth 5): 0.66 (0.585 to 0.735), from 62 wins, 8 draws and 30 losses.
- **Same time** (0.1 seconds a move): 0.605 (0.52 to 0.685), from 55 wins, 11 draws and 34 losses. With the same
  time, the hand-written scoring also searched deeper on average (6.13 against 5.35), because it is faster to compute.

Both intervals lie above 0.5, so in these games the hand-written scoring beat the network at the same depth and at
the same thinking time.

[results/lost_games.txt](results/lost_games.txt) looks at the network's losses in those two pairings. It was already
lost at its first move in only 1 of 62 and 1 of 55 games. In the five mistakes shown there, the network's own search
ranked the losing move best, while the same search with the hand-written scoring preferred a safe column.

To run the experiments again (the chart needs `pip install -r requirements-train.txt`):

```
python -m experiments.pruning
python -m experiments.plot_pruning
python -m experiments.tournament
python -m experiments.tournament_stats
python -m experiments.lost_games
```

`experiments.pruning` is slow because plain minimax at depth 8 takes about 50 seconds per position. If
`experiments.tournament` stops, run it again: games already in `results/tournament.csv` are skipped.

## Team

- [@UsmanAkram01](https://github.com/UsmanAkram01)
- [@OmerSubzwari](https://github.com/OmerSubzwari)

## Licence

[MIT](LICENSE)

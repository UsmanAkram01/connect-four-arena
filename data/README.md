# Data

## UCI Connect-4

- **Source:** J. Tromp, "Connect-4," UCI Machine Learning Repository, 1995. https://doi.org/10.24432/C59P43
- **Licence:** CC BY 4.0
- **Get it:** `python -m src.dataset` downloads the zip and saves `data/raw/connect-4.data` (about 6 MB, not stored in
  git).

Every row is one position after 8 moves (4 pieces each), so `x` is always the player to move. The first 42 values are
the squares `a1..a6, b1..b6, ... g1..g6`, where the letter is the column and row 1 is the bottom. Each is `x`, `o` or
`b` (blank). The last value is the result for `x` with perfect play from both sides: `win`, `loss` or `draw`.

| Result | Rows |
|---|---|
| win | 44,473 |
| loss | 16,635 |
| draw | 6,449 |
| total | 67,557 |

No row appears twice, and no row's left-right mirror image is in the file.

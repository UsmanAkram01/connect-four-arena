"""Train the evaluation network and compare it with the baselines (PLAN steps 3.4-3.7).

Needs requirements-train.txt and the data:  python -m src.dataset  and  python -m experiments.selfplay
Run from the project folder:  .venv\\Scripts\\python -m experiments.train_network   (about 20-40 minutes on a CPU)

1. Baselines on the UCI data: always "win", and logistic regression.
2. Three network sizes, compared on the UCI validation set (seed 0).
3. The chosen size trained with 3 seeds as Net A (UCI only) and Net B (UCI + self-play), tested once.
4. Net A and B compared by game stage on the self-play test games.
5. The net with the better self-play validation score is saved to models/network.npz (and .keras) for the search.

The main score is macro-F1: the F1 of each class (loss, draw, win), averaged, so the rare draws count as much as wins.
"""

import csv
import time
from pathlib import Path

import keras
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from experiments.selfplay import OUTPUT as SELFPLAY_FILE
from experiments.selfplay import split_by_game
from src.board import Board
from src.dataset import add_mirrors, encode_many, load, split
from src.network import MODEL_FILE, Network

RESULTS = Path("results")
SIZES = ((64,), (128, 64), (256, 128))  # hidden layer widths to compare
SEEDS = (0, 1, 2)
EPOCHS = 60  # most; early stopping usually ends sooner
STAGES = ((0, 6), (7, 13), (14, 20), (21, 27), (28, 34), (35, 41))  # moves already played


def macro_f1(y, predicted):
    return f1_score(y, predicted, average="macro")


def prepare(boards, labels, mirrors=False):
    if mirrors:
        boards, labels = add_mirrors(boards, labels)
    return encode_many(boards), np.asarray(labels)


def build(hidden, seed):
    keras.utils.set_random_seed(seed)
    layers = [keras.Input((84,))] + [keras.layers.Dense(width, activation="relu") for width in hidden]
    model = keras.Sequential(layers + [keras.layers.Dense(3, activation="softmax")])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model


def train(hidden, seed, x, y, x_val, y_val):
    """Class weights make every class count equally; training stops when the validation loss stops improving."""
    counts = np.bincount(y, minlength=3)
    class_weight = {c: len(y) / (3 * counts[c]) for c in range(3)}
    model = build(hidden, seed)
    stop = keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
    start = time.perf_counter()
    history = model.fit(x, y, validation_data=(x_val, y_val), epochs=EPOCHS, batch_size=512,
                        class_weight=class_weight, callbacks=[stop], verbose=0)
    return model, len(history.history["loss"]), time.perf_counter() - start


def predict(model, x):
    return model.predict(x, batch_size=4096, verbose=0).argmax(axis=1)


def to_numpy(model):
    return Network([layer.get_weights() for layer in model.layers])


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", RESULTS / name)


def main():
    RESULTS.mkdir(exist_ok=True)
    MODEL_FILE.parent.mkdir(exist_ok=True)

    # UCI: split first, then mirror the training part only (the file has no mirror pairs, so nothing leaks).
    boards, labels = load()
    tr, va, te = split(labels, seed=0)
    x_tr, y_tr = prepare([boards[i] for i in tr], labels[tr], mirrors=True)
    x_va, y_va = prepare([boards[i] for i in va], labels[va])
    x_te, y_te = prepare([boards[i] for i in te], labels[te])

    # Self-play: split by game; repeated positions are already removed from validation and test.
    sp = dict(np.load(SELFPLAY_FILE))
    sp_parts = split_by_game(sp, seed=0)
    sp_boards = [Board(int(m), int(t)) for m, t in zip(sp["mine"], sp["theirs"])]
    sx_tr, sy_tr = prepare([sp_boards[i] for i in sp_parts[0]], sp["label"][sp_parts[0]], mirrors=True)
    sx_va, sy_va = prepare([sp_boards[i] for i in sp_parts[1]], sp["label"][sp_parts[1]])
    sx_te, sy_te = prepare([sp_boards[i] for i in sp_parts[2]], sp["label"][sp_parts[2]])
    sp_test_moves = sp["moves"][sp_parts[2]]
    print(f"UCI train/val/test {len(y_tr)}/{len(y_va)}/{len(y_te)} (train with mirrors); "
          f"self-play {len(sy_tr)}/{len(sy_va)}/{len(sy_te)}")

    # 1. Baselines.
    logistic = LogisticRegression(max_iter=2000).fit(x_tr, y_tr)
    baselines = {"always win": lambda x: np.full(len(x), 2), "logistic regression": logistic.predict}
    rows = []
    for name, guess in baselines.items():
        for part, x, y in (("validation", x_va, y_va), ("test", x_te, y_te)):
            p = guess(x)
            rows.append({"model": name, "data": f"UCI {part}", "macro_f1": round(macro_f1(y, p), 4),
                         "accuracy": round(accuracy_score(y, p), 4)})
    write_csv("network_baselines.csv", rows)

    # 2. Sizes, judged on the UCI validation set only.
    rows = []
    for hidden in SIZES:
        model, epochs, seconds = train(hidden, 0, x_tr, y_tr, x_va, y_va)
        rows.append({"hidden_layers": "-".join(map(str, hidden)), "parameters": model.count_params(),
                     "epochs": epochs, "seconds": round(seconds, 1),
                     "val_macro_f1": round(macro_f1(y_va, predict(model, x_va)), 4)})
        print(rows[-1])
    write_csv("network_sizes.csv", rows)
    best = max(zip(SIZES, rows), key=lambda pair: pair[1]["val_macro_f1"])[0]

    # 3 and 4. Net A and Net B with three seeds; the test sets are used here only.
    x_ab, y_ab = np.concatenate([x_tr, sx_tr]), np.concatenate([y_tr, sy_tr])
    xv_ab, yv_ab = np.concatenate([x_va, sx_va]), np.concatenate([y_va, sy_va])
    seed_rows, stage_rows, saved = [], [], {}
    for net, (x, y, xv, yv) in {"A": (x_tr, y_tr, x_va, y_va), "B": (x_ab, y_ab, xv_ab, yv_ab)}.items():
        for seed in SEEDS:
            model, epochs, seconds = train(best, seed, x, y, xv, yv)
            p_te, p_ste = predict(model, x_te), predict(model, sx_te)
            seed_rows.append({
                "net": net, "seed": seed, "epochs": epochs, "seconds": round(seconds, 1),
                "uci_val_macro_f1": round(macro_f1(y_va, predict(model, x_va)), 4),
                "selfplay_val_macro_f1": round(macro_f1(sy_va, predict(model, sx_va)), 4),
                "uci_test_macro_f1": round(macro_f1(y_te, p_te), 4),
                "uci_test_accuracy": round(accuracy_score(y_te, p_te), 4),
                "selfplay_test_macro_f1": round(macro_f1(sy_te, p_ste), 4),
                "selfplay_test_accuracy": round(accuracy_score(sy_te, p_ste), 4),
            })
            print(seed_rows[-1])
            for low, high in STAGES:
                inside = (sp_test_moves >= low) & (sp_test_moves <= high)
                stage_rows.append({"net": net, "seed": seed, "moves": f"{low}-{high}", "positions": int(inside.sum()),
                                   "macro_f1": round(macro_f1(sy_te[inside], p_ste[inside]), 4)})
            if seed == 0:
                saved[net] = model
    write_csv("network_seeds.csv", seed_rows)
    write_csv("network_by_stage.csv", stage_rows)

    # 5. Pick the net for the search. The search asks about positions from the whole game, so the self-play
    #    validation set (all stages) decides; the test sets never do.
    def val_score(net):
        return np.mean([r["selfplay_val_macro_f1"] for r in seed_rows if r["net"] == net])

    chosen = max(saved, key=val_score)
    for net, model in saved.items():
        to_numpy(model).save(MODEL_FILE.with_name(f"net_{net.lower()}.npz"))
    to_numpy(saved[chosen]).save(MODEL_FILE)
    saved[chosen].save(MODEL_FILE.with_suffix(".keras"))
    write_csv("network_choice.csv", [{"chosen": f"Net {chosen}", "hidden_layers": "-".join(map(str, best)),
                                      "net_a_selfplay_val_macro_f1": round(val_score("A"), 4),
                                      "net_b_selfplay_val_macro_f1": round(val_score("B"), 4)}])
    print(f"chosen: Net {chosen} (hidden {best}), saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()

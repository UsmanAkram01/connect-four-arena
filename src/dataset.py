"""The UCI Connect-4 positions: download, read, turn into network inputs, and split.

Run  python -m src.dataset  once to download the file into data/raw/.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from src.board import COLUMNS, HEIGHT, ROWS, Board

URL = "https://archive.ics.uci.edu/static/public/26/connect+4.zip"
RAW_FILE = Path(__file__).parent.parent / "data" / "raw" / "connect-4.data"
LABELS = ("loss", "draw", "win")  # class 0, 1, 2; the result for x, who is always the player to move

# Square i of the 42 inputs is column i // 6, row i % 6 (row 0 at the bottom), the same order as the UCI file.
SQUARE_BITS = [column * HEIGHT + row for column in range(COLUMNS) for row in range(ROWS)]


def unlzw(data):
    """Unpack a file made by the old Unix `compress` tool (.Z), which Python's standard library can't open.

    The file is a stream of codes. Codes 0-255 are single bytes; every later code stands for an earlier string plus
    one byte. Codes start 9 bits wide and grow by one bit whenever the table fills up.
    """
    if data[:2] != b"\x1f\x9d":
        raise ValueError("not a .Z file")
    max_bits = data[2] & 0x1F
    block_mode = data[2] & 0x80  # code 256 means "start a fresh table"
    stream = int.from_bytes(data[3:], "little")  # codes are packed from the lowest bit up
    total_bits = (len(data) - 3) * 8

    first_free = 257 if block_mode else 256
    table = [bytes([i]) for i in range(256)] + [b""]
    bits, position, group_start = 9, 0, 0
    free = first_free
    previous = None
    out = bytearray()

    def skip_to_group_end():
        # compress writes codes in groups of 8 and pads the last group when the width changes.
        group = bits * 8
        return group_start + -(-(position - group_start) // group) * group

    while True:
        if free > (1 << bits) - 1 and bits < max_bits:
            position = skip_to_group_end()
            bits += 1
            group_start = position
        if position + bits > total_bits:
            break
        code = stream >> position & (1 << bits) - 1
        position += bits

        if block_mode and code == 256:
            position = skip_to_group_end()
            bits, group_start, free, previous = 9, position, first_free, None
            del table[257:]
            continue
        if previous is None:
            entry = table[code]
        elif code < free:
            entry = table[code]
            if free < 1 << max_bits:
                table.append(previous + entry[:1])
                free += 1
        else:  # the code being defined right now: previous string plus its own first byte
            entry = previous + previous[:1]
            table.append(entry)
            free += 1
        out += entry
        previous = entry
    return bytes(out)


def download(dest=RAW_FILE):
    """Fetch the zip from UCI and save the unpacked positions as plain text."""
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    text = unlzw(archive.read("connect-4.data.Z"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(text)
    return dest


def parse_line(line):
    """One UCI row -> (Board, class number). x is always to move, so x's pieces are `mine`."""
    *cells, result = line.strip().split(",")
    mine = theirs = 0
    for bit, cell in zip(SQUARE_BITS, cells):
        if cell == "x":
            mine |= 1 << bit
        elif cell == "o":
            theirs |= 1 << bit
    return Board(mine, theirs), LABELS.index(result)


def load(path=RAW_FILE):
    """All positions as a list of Boards and an array of class numbers."""
    rows = [parse_line(line) for line in Path(path).read_text().splitlines() if line]
    boards = [board for board, _ in rows]
    return boards, np.array([label for _, label in rows], dtype=np.int64)


def encode(board):
    """84 numbers: 42 squares of the player to move, then 42 of the opponent. 1 = piece there."""
    inputs = np.zeros(84, dtype=np.float32)
    for i, bit in enumerate(SQUARE_BITS):
        if board.mine >> bit & 1:
            inputs[i] = 1
        elif board.theirs >> bit & 1:
            inputs[42 + i] = 1
    return inputs


def encode_many(boards):
    return np.stack([encode(board) for board in boards]) if boards else np.zeros((0, 84), dtype=np.float32)


def split(labels, seed=0, fractions=(0.70, 0.15, 0.15)):
    """Train, validation and test index arrays. Each class is split in the same proportions (stratified)."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == label))
        n_train = round(fractions[0] * len(members))
        n_val = round(fractions[1] * len(members))
        parts[0].append(members[:n_train])
        parts[1].append(members[n_train : n_train + n_val])
        parts[2].append(members[n_train + n_val :])
    return tuple(rng.permutation(np.concatenate(part)) for part in parts)


def add_mirrors(boards, labels):
    """Training boards plus their left-right mirror images (same result). Symmetric boards aren't added twice."""
    mirrored = [(board.mirror(), label) for board, label in zip(boards, labels) if board.mirror() != board]
    return list(boards) + [b for b, _ in mirrored], np.concatenate([labels, [label for _, label in mirrored]])


if __name__ == "__main__":
    print("saved", download())

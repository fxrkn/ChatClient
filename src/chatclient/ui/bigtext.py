"""Short texts in big block letters, as large as the screen allows.

One bitmap font (5x7 dots, capitals) drawn in two sizes: every dot a block of two columns,
or two rows of dots in one line of half blocks. Accents are left out. A text the font or
the screen can't show stays as it is.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator
from itertools import combinations

HEIGHT = 7
FONT: dict[str, str] = {
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".#### #.... #.... #.... #.... #.... .####",
    "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".#### #.... #.... #..## #...# #...# .####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": "### .#. .#. .#. .#. .#. ###",
    "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#",
    "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# ##..# ##..# #.#.# #..## #..## #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.",
    "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# ##.## #...#",
    "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..",
    "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    " ": "... ... ... ... ... ... ...",
    "!": "# # # # # . #",
    "?": ".###. #...# ....# ...#. ..#.. ..... ..#..",
    ".": ". . . . . . #",
    ",": ".. .. .. .. .. .# #.",
    "'": "# # . . . . .",
    "-": "... ... ... ### ... ... ...",
}


def big_text(text: str, columns: int, rows: int) -> list[str]:
    """``text`` as lines of equal width: large if it fits, on as few lines as
    possible, else small; just ``[text]`` when nothing fits."""
    plain = unicodedata.normalize("NFD", text)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).upper()
    if not plain.strip() or any(c not in FONT for c in plain):
        return [text]
    for draw in (_large, _small):
        for parts in _splits(plain.split()):
            blocks = [draw(_dots(p)) for p in parts]
            width = max(len(b[0]) for b in blocks)
            lines: list[str] = []
            for b in blocks:
                lines += ([""] if lines else []) + b
            if width <= columns and len(lines) <= rows:
                return [line.center(width) for line in lines]
    return [text]


def _splits(words: list[str]) -> Iterator[list[str]]:
    """The words on one line, on two, ...: each time the most even way to break them."""
    n = len(words)
    for breaks in range(n):
        ways = [
            [" ".join(words[a:b]) for a, b in zip((0, *cut), (*cut, n), strict=True)]
            for cut in combinations(range(1, n), breaks)
        ]
        yield min(ways, key=lambda lines: max(map(len, lines)))


def _dots(text: str) -> list[str]:
    glyphs = [FONT[c].split() for c in text]
    return [".".join(g[y] for g in glyphs) for y in range(HEIGHT)]


def _large(dots: list[str]) -> list[str]:
    return ["".join("██" if d == "#" else "  " for d in row) for row in dots]


def _small(dots: list[str]) -> list[str]:
    blank = "." * len(dots[0])
    pairs = zip(dots[::2], [*dots[1::2], blank], strict=True)
    look = {"##": "█", "#.": "▀", ".#": "▄", "..": " "}
    return ["".join(look[a + b] for a, b in zip(up, down, strict=True)) for up, down in pairs]

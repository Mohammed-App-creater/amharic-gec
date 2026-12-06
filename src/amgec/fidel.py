"""Fidel (Ethiopic script) helpers.

Each regular consonant row in the Unicode Ethiopic block (U+1200–U+137F) is
8 code points wide: base + order, where order is
  0 ä (1st), 1 u (2nd), 2 i (3rd), 3 a (4th), 4 e (5th), 5 ə (6th), 6 o (7th),
  7 labialized wa (exists for most rows, not all).
"""
from __future__ import annotations

import unicodedata

ETHIOPIC_START, ETHIOPIC_END = 0x1200, 0x137F
SUPPLEMENT_START, SUPPLEMENT_END = 0x1380, 0x139F
EXTENDED_START, EXTENDED_END = 0x2D80, 0x2DDF

# Ethiopic punctuation
WORDSPACE = "፡"      # ፡
FULL_STOP = "።"      # ።
COMMA = "፣"          # ፣
SEMICOLON = "፤"      # ፤
COLON = "፥"          # ፥
PREFACE_COLON = "፦"  # ፦
QUESTION = "፧"       # ፧
PARAGRAPH = "፨"      # ፨
SENTENCE_END = {FULL_STOP, QUESTION, "?", "!"}

# Ethiopic digits ፩–፼
ETHIOPIC_DIGITS = {chr(c) for c in range(0x1369, 0x137D)}


def is_ethiopic(ch: str) -> bool:
    c = ord(ch)
    return (ETHIOPIC_START <= c <= ETHIOPIC_END
            or SUPPLEMENT_START <= c <= SUPPLEMENT_END
            or EXTENDED_START <= c <= EXTENDED_END)


def is_fidel_letter(ch: str) -> bool:
    """A syllable letter (not punctuation or digit)."""
    c = ord(ch)
    return ETHIOPIC_START <= c <= 0x135A and unicodedata.category(ch) == "Lo"


def _exists(cp: int) -> bool:
    try:
        return unicodedata.name(chr(cp)).startswith("ETHIOPIC")
    except ValueError:
        return False


def split(ch: str) -> tuple[int, int] | None:
    """Return (row_base, order) for a regular-row letter, else None."""
    if not is_fidel_letter(ch):
        return None
    cp = ord(ch)
    if cp > 0x1357:  # irregular tail of the block
        return None
    base = cp - (cp % 8)
    return base, cp % 8


def compose(base: int, order: int) -> str | None:
    cp = base + order
    return chr(cp) if 0 <= order <= 7 and _exists(cp) else None


# ---------------------------------------------------------------------------
# Homophones
# ---------------------------------------------------------------------------
# Rows that are pronounced the same in modern Amharic. The FIRST row in each
# group is the canonical one used by `collapse_homophones`.
HOMOPHONE_ROWS: list[list[int]] = [
    [0x1200, 0x1210, 0x1280],  # ሀ ሐ ኀ   (h)
    [0x1230, 0x1220],          # ሰ ሠ     (s)
    [0x12A0, 0x12D0],          # አ ዐ     (ʔ)
    [0x1338, 0x1340],          # ጸ ፀ     (ts')
]
# For the h and ʔ rows, 1st order (ä) and 4th order (a) also sound the same:
# ሀ=ሃ, ሐ=ሓ, ኀ=ኃ, አ=ኣ, ዐ=ዓ.
A_SOUND_ROWS = {0x1200, 0x1210, 0x1280, 0x12A0, 0x12D0}

_ROW_GROUP: dict[int, list[int]] = {}
for _grp in HOMOPHONE_ROWS:
    for _row in _grp:
        _ROW_GROUP[_row] = _grp


def homophone_alternatives(ch: str) -> list[str]:
    """All letters that sound like `ch` (excluding `ch` itself)."""
    s = split(ch)
    if s is None:
        return []
    base, order = s
    grp = _ROW_GROUP.get(base)
    if grp is None:
        return []
    orders = [order]
    if base in A_SOUND_ROWS and order in (0, 3):
        orders = [0, 3]
    out = []
    for row in grp:
        for o in orders:
            alt = compose(row, o)
            if alt and alt != ch:
                out.append(alt)
    return out


def collapse_homophones(text: str) -> str:
    """Map every homophone letter to its canonical row (ሐ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ).

    Use ONLY for lookup keys / detection, never for training targets —
    otherwise the model has nothing to learn about homophone spelling.
    """
    out = []
    for ch in text:
        s = split(ch)
        if s and s[0] in _ROW_GROUP:
            canon = compose(_ROW_GROUP[s[0]][0], s[1])
            out.append(canon or ch)
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Keyboard layout (common SERA-style phonetic layout, e.g. Keyman / Google
# Input Tools): a Latin key selects the consonant row, vowel keys select the
# order. We use it to simulate "hit the neighbouring key" typos.
# ---------------------------------------------------------------------------
KEY_TO_ROW: dict[str, int] = {
    "h": 0x1200, "l": 0x1208, "H": 0x1210, "m": 0x1218, "r": 0x1228,
    "s": 0x1230, "x": 0x1238, "q": 0x1240, "b": 0x1260, "v": 0x1268,
    "t": 0x1270, "c": 0x1278, "n": 0x1290, "N": 0x1298, "k": 0x12A8,
    "w": 0x12C8, "z": 0x12D8, "Z": 0x12E0, "y": 0x12E8, "d": 0x12F0,
    "j": 0x1300, "g": 0x1308, "T": 0x1320, "C": 0x1328, "P": 0x1330,
    "S": 0x1338, "f": 0x1348, "p": 0x1350,
}
ROW_TO_KEY = {v: k for k, v in KEY_TO_ROW.items()}

_QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {ch: (r, c) for r, row in enumerate(_QWERTY) for c, ch in enumerate(row)}


def _neighbour_keys(key: str) -> list[str]:
    low = key.lower()
    if low not in _POS:
        return []
    r, c = _POS[low]
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            rr, cc = r + dr, c + dc
            if 0 <= rr < 3 and 0 <= cc < len(_QWERTY[rr]):
                out.append(_QWERTY[rr][cc])
    return out


def keyboard_neighbours(ch: str) -> list[str]:
    """Letters produced by hitting a neighbouring consonant key (same vowel)."""
    s = split(ch)
    if s is None or s[0] not in ROW_TO_KEY:
        return []
    base, order = s
    out = []
    for nk in _neighbour_keys(ROW_TO_KEY[base]):
        for k in (nk, nk.upper()):
            row = KEY_TO_ROW.get(k)
            if row is not None:
                alt = compose(row, order)
                if alt and alt != ch:
                    out.append(alt)
    return out


# Vowel-order confusions that are realistic (1st↔6th is by far the most common:
# ሰ/ስ, በ/ብ ...). Weighted pairs.
ORDER_CONFUSIONS: dict[int, list[int]] = {
    0: [5, 3],     # ä  -> ə, a
    5: [0, 1, 2],  # ə  -> ä, u, i
    3: [0],        # a  -> ä
    1: [5, 6],     # u  -> ə, o
    2: [4, 5],     # i  -> e, ə
    4: [2],        # e  -> i
    6: [1],        # o  -> u
}


def vowel_alternatives(ch: str) -> list[str]:
    s = split(ch)
    if s is None:
        return []
    base, order = s
    out = []
    for o in ORDER_CONFUSIONS.get(order, []):
        alt = compose(base, o)
        if alt and alt != ch:
            out.append(alt)
    return out

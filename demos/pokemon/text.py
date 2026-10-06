"""Korean Pokémon Gold text: decode the game's 16-bit character codes, and its ROM name tables.

A Hangul syllable, jamo or full-width symbol is two bytes (high byte 0x01-0x0B), everything
else is one byte in the Gen 2 charset: 0x50 ends a string, 0x7F is a space, 0xF6-0xFF are
the digits. `charset_kr.json` maps each 16-bit code to its character; see its "source" note
for how it was built from the ROM's font. Codes not yet identified decode as "?".
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINATOR = 0x50

# ROM tables (file offsets), found by searching for encoded names and checked by index:
# 이상해씨 (#1) at SPECIES + 0, 치코리타 (#152) at SPECIES + 151 * 10.
SPECIES_NAMES = 0x1B0C4A
SPECIES_NAME_LENGTH = 10
MOVE_NAMES = 0x1B164A  # 251 strings, 막치기 (#1) first; 105 is "HP 회복"
SINGLE_BYTE = {0x7F: " ", 0xE3: "-", 0xE6: "?", 0xE7: "!", 0xE8: ".", 0xF4: ",", 0xEF: "♂", 0xF5: "♀",
               **{0x80 + i: chr(ord("A") + i) for i in range(26)},
               **{0xA0 + i: chr(ord("a") + i) for i in range(26)},
               **{0xF6 + i: str(i) for i in range(10)}}


@lru_cache(maxsize=1)
def codes() -> dict[int, str]:
    table = json.loads((HERE / "charset_kr.json").read_text())["codes"]
    return {int(k, 16): v for k, v in table.items()}


def decode(data: bytes | list[int], stop: bool = True) -> str:
    """Decode one string; stops at 0x50 unless `stop` is False."""
    table, out, i = codes(), [], 0
    data = bytes(data)
    while i < len(data):
        b = data[i]
        if b == TERMINATOR and stop:
            break
        if 0x01 <= b <= 0x0B and i + 1 < len(data):
            out.append(table.get(b << 8 | data[i + 1], "?"))
            i += 2
            continue
        out.append(SINGLE_BYTE.get(b, "" if b == 0 else f"<{b:02X}>"))
        i += 1
    return "".join(out)


def encode(text: str) -> bytes:
    reverse = {v: k for k, v in codes().items() if len(v) == 1}
    out = bytearray()
    for ch in text:
        code = reverse[ch]
        out += bytes([code >> 8, code & 0xFF])
    return bytes(out)


def species_name(rom: bytes, species: int) -> str:
    """Species 1-251 -> its Korean name from the ROM table."""
    start = SPECIES_NAMES + (species - 1) * SPECIES_NAME_LENGTH
    return decode(rom[start:start + SPECIES_NAME_LENGTH])


def string_list(rom: bytes, start: int, count: int) -> tuple[list[str], int]:
    """`count` 0x50-terminated strings from `start`; returns them and the end offset."""
    out, i = [], start
    for _ in range(count):
        end = rom.index(TERMINATOR, i)
        # a 0x50 can only end a string at an even distance inside 2-byte text, so skip a 0x50
        # that is the low byte of a code (never happens with this charset: 0x50 is a blank low byte)
        out.append(decode(rom[i:end]))
        i = end + 1
    return out, i

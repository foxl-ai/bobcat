"""What is on the Game Boy screen: text box, menus and the Korean text in them.

The screen buffer wTilemap (C3A0, 20 x 18 tile IDs, same address as the US game) says where
frames and cursors are. Korean text is drawn as 8 x 16 glyphs (two stacked tiles) copied
from the ROM font, so each glyph cell of the rendered frame is matched bit for bit against
the font (`glyph_index`); no guessing, and a cell that matches nothing is not text.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from demos.pokemon.text import codes

TILEMAP = 0xC3A0
FRAME_TL, FRAME_T, FRAME_TR, FRAME_V, FRAME_BL, FRAME_BR = 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E
PROMPT_ARROW = 0xEE  # ▼ at the bottom right: the game waits for A
CURSOR = 0xED  # ▶ in a menu
FONT_BASE = 0x1E0000
# single-byte characters (digits, Latin letters, punctuation) are 8 x 8 tiles in the lower half
# of a dialog line, from the 1bpp font at FONT_1BPP (code 0x80 first, 8 bytes each; found by the
# glyphs of "1" and "2" at 0xF86AD and 0xF86B5, captured from the switch room's text). Read in
# the dialog box only: menus and lists keep dropping them (quantities and levels in a list row)
FONT_1BPP = 0xF82F5
# Hangul glyph tiles are allocated dynamically and can take the IDs of ▶ and ▼, so a cursor or
# arrow is only believed when its pixels match too (captured from the name menu and the 1F dialog)
CURSOR_BITS = bytes.fromhex("6070787c78706000")
ARROW_BITS = bytes.fromhex("00fefe7c38100000")
# wTilemap can lag the frame on screen (a battle menu drawn while wTilemap still holds an empty
# box), so the UI is read from the pixels: each 8 x 8 cell is matched against these tiles,
# captured from the dialog box on the 1F state.
UI_TILES = {bytes.fromhex("0000000f10272f2c"): FRAME_TL, bytes.fromhex("000000ff00ffff00"): FRAME_T,
            bytes.fromhex("000000e010c8e868"): FRAME_TR, bytes.fromhex("2828282828282828"): FRAME_V,
            bytes.fromhex("28282827301f0f00"): FRAME_BL, bytes.fromhex("282828c818f0e000"): FRAME_BR,
            CURSOR_BITS: CURSOR, ARROW_BITS: PROMPT_ARROW, bytes(8): 0x7F}


_FRAME: dict = {"key": None}


def _analysis(emu) -> dict:
    """Per-frame screen analysis, computed once per emulated frame: the ink (dark) and
    not-white masks packed to one byte per 8-pixel tile row, and the UI tilemap."""
    key = (id(emu), emu.frames)
    if _FRAME["key"] == key:
        return _FRAME
    screen = emu.pb.screen.ndarray[:, :, :3].astype(np.int16).sum(axis=2)
    ink_bits = np.packbits(screen < 200, axis=1)  # 144 x 20
    nw_bits = np.packbits(screen < 600, axis=1)  # not-white rather than dark: the bag's ▶ is red
    cells = nw_bits.reshape(18, 8, 20).transpose(0, 2, 1)  # 18 x 20 x 8
    tm = np.zeros((18, 20), dtype=np.uint8)
    for r in range(18):
        for c in range(20):
            tm[r, c] = UI_TILES.get(cells[r, c].tobytes(), 0)
    _FRAME.update(key=key, ink=ink_bits, tilemap=tm)
    return _FRAME


def tilemap(emu) -> np.ndarray:
    """The UI as seen on screen: frame, cursor and arrow tiles found by their pixels; any other
    cell is 0x00 (a glyph, a sprite or the map)."""
    return _analysis(emu)["tilemap"]


def wram_tilemap(emu) -> np.ndarray:
    return np.array(emu.bytes(TILEMAP, 20 * 18), dtype=np.uint8).reshape(18, 20)


@lru_cache(maxsize=1)
def glyph_index(rom_path: str) -> dict[bytes, str]:
    rom = Path(rom_path).read_bytes()
    index: dict[bytes, str] = {}
    for code, ch in codes().items():
        bits = rom[FONT_BASE + code * 16: FONT_BASE + code * 16 + 16]
        if any(bits) and ch != "?":
            index.setdefault(bits, ch)
    return index


@lru_cache(maxsize=1)
def single_byte_index(rom_path: str) -> dict[bytes, str]:
    from demos.pokemon.text import SINGLE_BYTE

    rom = Path(rom_path).read_bytes()
    index = dict(glyph_index(rom_path))
    for code, ch in SINGLE_BYTE.items():
        glyph = rom[FONT_1BPP + (code - 0x80) * 8: FONT_1BPP + (code - 0x80) * 8 + 8] if code >= 0x80 else b""
        if any(glyph):
            index.setdefault(bytes(8) + glyph, ch)
    return index


def ink(screen: np.ndarray) -> np.ndarray:
    return screen.sum(axis=2) < 200


def cell_bits(mask: np.ndarray, col: int, row: int) -> bytes:
    """The 8 x 16 cell whose top-left tile is (col, row), one byte per pixel row."""
    y0, x0 = row * 8, col * 8
    block = mask[y0:y0 + 16, x0:x0 + 8]
    weights = 1 << np.arange(7, -1, -1)
    return bytes((block * weights).sum(axis=1).astype(np.uint8).tolist())


def tile_bits(mask: np.ndarray, col: int, row: int) -> bytes:
    block = mask[row * 8:row * 8 + 8, col * 8:col * 8 + 8]
    return bytes((block * (1 << np.arange(7, -1, -1))).sum(axis=1).astype(np.uint8).tolist())


def cursor_cells(emu, rows=range(18), cols=range(20)) -> set[tuple[int, int]]:
    tm = tilemap(emu)
    return {(c, r) for r in rows for c in cols if tm[r, c] == CURSOR}


def read_line(emu, row: int, col0: int = 1, col1: int = 19, single: bool = False) -> str:
    """Text of one 16-pixel line starting at tile row `row` (glyphs, spaces, unknowns dropped);
    `single` also reads digits and Latin letters (dialog)."""
    index = single_byte_index(str(emu.path)) if single else glyph_index(str(emu.path))
    packed = _analysis(emu)["ink"]
    out = []
    for col in range(col0, col1):
        bits = packed[row * 8: row * 8 + 16, col].tobytes()
        if not any(bits):
            out.append(" ")
            continue
        out.append(index.get(bits, "·"))
    return "".join(out).strip()


def text_box(emu) -> dict | None:
    """The bottom dialog box (rows 12-17) if open: its two lines and whether it waits for A."""
    tm = tilemap(emu)
    if not (tm[12, 0] == FRAME_TL and tm[12, 19] == FRAME_TR and tm[17, 0] == FRAME_BL):
        return None
    waiting = bool(tm[17, 18] == PROMPT_ARROW)
    return {"lines": [read_line(emu, 13, single=True), read_line(emu, 15, single=True)], "waiting": waiting}


def caller_box(emu) -> str | None:
    """The name in the box the Pokégear draws at the top of the screen during a phone call
    ("☎ 공박사"), or None when there is no such box."""
    tm = tilemap(emu)
    if not (tm[0, 0] == FRAME_TL and tm[0, 19] == FRAME_TR):
        return None
    name = read_line(emu, 1).strip(" ·")
    return name or None


def menus(emu) -> list[dict]:
    """Framed boxes other than the dialog box that hold a ▶ cursor: their options and choice."""
    tm = tilemap(emu)
    cursors = cursor_cells(emu)
    found = []
    for r in range(18):
        for c in range(20):
            if tm[r, c] != FRAME_TL:
                continue
            c2 = next((x for x in range(c + 1, 20) if tm[r, x] == FRAME_TR), None)
            r2 = next((y for y in range(r + 1, 18) if tm[y, c] == FRAME_BL), None)
            if c2 is None or r2 is None:
                continue
            # a glyph line is two tile rows; the ▶ sits in the first column on the line's top row
            # the ▶ may sit in any column (a two-column menu remembers the last entry)
            inside = {(x, y) for (x, y) in cursors if r < y < r2 and c < x < c2}
            rows, y = [], r + 1
            while y < r2 - 1:
                segs = _segments(emu, y, c + 1, c2, inside)
                if segs:
                    rows.append((y, segs))
                    y += 2
                else:
                    y += 1
            # a grid menu (two columns, e.g. the academy's blackboard) has rows whose runs of
            # text start at the same columns; otherwise each line is one option
            wide = [tuple(s for s, _ in segs) for _, segs in rows if len(segs) > 1]
            columns = list(wide[0]) if len(wide) >= 2 and len(set(wide)) == 1 else None
            options, cells, starts, selected = [], [], [], None
            for i, (y, segs) in enumerate(rows):
                parts = segs if columns else [(segs[0][0], "   ".join(t for _, t in segs))]
                for start, text in parts:
                    col = min(range(len(columns)), key=lambda k: abs(columns[k] - start)) if columns else 0
                    options.append(text)
                    cells.append((col, i))
                    starts.append((start, y))
            for x, y in inside:  # the ▶ is just left of its option, on the line's top or bottom row
                hit = [k for k, (start, oy) in enumerate(starts)
                       if y in (oy, oy + 1) and (not columns or start - 3 <= x < start)]
                if hit:
                    selected = hit[0]
            if selected is not None and options:
                found.append({"box": (c, r, c2, r2), "options": options, "selected": selected,
                              "cells": cells})
    return found


def _segments(emu, row: int, col0: int, col1: int, skip: set) -> list[tuple[int, str]]:
    """Runs of text on one glyph line with the column each starts at; two or more blank cells
    (or a ▶ cell) end a run. Unknown cells (·) are dropped from the text."""
    index = glyph_index(str(emu.path))
    packed = _analysis(emu)["ink"]
    runs, text, start, blank = [], [], None, 0
    for col in range(col0, col1):
        bits = packed[row * 8: row * 8 + 16, col].tobytes()
        cursor = (col, row) in skip or (col, row + 1) in skip
        ch = " " if cursor or not any(bits) else index.get(bits, "·")
        if ch == " ":
            blank += 1
            if (blank >= 2 or cursor) and text:
                runs.append((start, "".join(text)))
                text, start = [], None
            elif text:
                text.append(" ")
            continue
        blank = 0
        if start is None:
            start = col
        text.append(ch)
    if text:
        runs.append((start, "".join(text)))
    out = []
    for start, t in runs:
        t = t.replace("·", "").strip()
        if t:
            out.append((start, t))
    return out


def list_menu(emu, framed: list[dict] | None = None) -> dict | None:
    """A list without a frame (a shop's goods, a PC box) that shows a ▶: the text lines in the
    cursor's column, two tile rows apart, and which one the cursor is on."""
    framed = framed if framed is not None else menus(emu)
    inside = {(c, r) for m in framed for c in range(m["box"][0], m["box"][2] + 1)
              for r in range(m["box"][1], m["box"][3] + 1)}
    cells = sorted(cursor_cells(emu) - inside)
    if not cells:
        return None
    col, row = cells[0]
    # a glyph line is two tile rows; the ▶ is on its top or bottom row: take whichever starts text
    start = next((r for r in (row - 1, row) if r >= 0
                  and read_line(emu, r, col + 1, 20).replace("·", "").strip()), row)
    def line_at(r):
        return read_line(emu, r, col + 1, 20).replace("·", "").strip() if 0 <= r < 17 else ""
    # the list is the run of lines around the cursor; a gap ends it (the description box below)
    rows = [start]
    r = start - 2
    while line_at(r):
        rows.insert(0, r)
        r -= 2
    r = start + 2
    while line_at(r) and r < 12:
        rows.append(r)
        r += 2
    options = [line_at(r) for r in rows]
    if not any(options):
        return None
    selected = rows.index(start)
    return {"box": None, "options": options, "selected": selected, "cursor": (col, row)}

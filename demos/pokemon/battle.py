"""Battles: what both sides have, and carrying out a chosen action through the battle menus.

Facts come from RAM (the active battle structs) and from ROM tables whose bytes are the same
as the US game's (so they were found by searching for known US entries): move data, base
stats and the type chart. Which action to take is never decided here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from demos.pokemon import ram
from demos.pokemon.screen import menus, tilemap
from demos.pokemon.text import MOVE_NAMES, species_name, string_list

BATTLE_MODE = 0xD116 + 0xBD  # 0 none, 1 wild, 2 trainer
BATTLE_MON = 0xCB0C  # WRAM bank 0, same as US
ENEMY_MON = 0xD0EF + 0xBD
# battle_struct offsets (pret): species, item, moves, DVs, PP, happiness, level, status, HP...
B_SPECIES, B_ITEM, B_MOVES, B_PP, B_LEVEL, B_STATUS = 0x00, 0x01, 0x02, 0x08, 0x0D, 0x0E
B_HP, B_MAXHP, B_STATS, B_TYPES = 0x10, 0x12, 0x14, 0x1E

MOVES_TABLE = 0x4172E  # 7 bytes per move: id, effect, power, type, accuracy, pp, effect chance
BASE_STATS = 0x51BDF  # 32 bytes per species
TYPE_MATCHUPS = 0x34D01  # (attacker, defender, x10) triples; 0xFE splits, 0xFF ends
TYPE_NAMES = {0x00: "노말", 0x01: "격투", 0x02: "비행", 0x03: "독", 0x04: "땅", 0x05: "바위",
              0x06: "새", 0x07: "벌레", 0x08: "고스트", 0x09: "강철", 0x13: "???", 0x14: "화염",
              0x15: "물", 0x16: "풀", 0x17: "전기", 0x18: "에스퍼", 0x19: "얼음", 0x1A: "드래곤",
              0x1B: "악"}
STATUS_NAMES = {0: "", 1: "잠듦", 2: "잠듦", 3: "잠듦", 4: "잠듦", 5: "잠듦", 6: "잠듦", 7: "잠듦",
                8: "독", 16: "화상", 32: "얼음", 64: "마비"}


@lru_cache(maxsize=1)
def rom_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


@lru_cache(maxsize=1)
def move_names(path: str) -> list[str]:
    return string_list(rom_bytes(path), MOVE_NAMES, 251)[0]


def move_info(rom: bytes, move: int) -> dict:
    b = rom[MOVES_TABLE + (move - 1) * 7: MOVES_TABLE + move * 7]
    return {"id": b[0], "effect": b[1], "power": b[2], "type": b[3],
            "accuracy": round(b[4] * 100 / 255), "max_pp": b[5]}


def effectiveness(rom: bytes, attack_type: int, defend_types: tuple[int, int]) -> float:
    factor = 1.0
    i = TYPE_MATCHUPS
    targets = set(defend_types)
    while rom[i] != 0xFF:
        if rom[i] == 0xFE:
            i += 1
            continue
        a, d, x = rom[i], rom[i + 1], rom[i + 2]
        if a == attack_type and d in targets:
            factor *= x / 10
        i += 3
    return factor


def status_name(value: int) -> str:
    if value & 0x07:
        return "잠듦"
    return STATUS_NAMES.get(value & 0xF8, "")


def _side(emu, base: int, bank: int | None) -> dict:
    read = (lambda a: emu.byte(a, bank)) if bank else (lambda a: emu.byte(a))
    be = lambda a: read(a) << 8 | read(a + 1)  # noqa: E731
    moves = [read(base + B_MOVES + k) for k in range(4)]
    pp = [read(base + B_PP + k) & 0x3F for k in range(4)]
    return {"species": read(base + B_SPECIES), "level": read(base + B_LEVEL),
            "status": read(base + B_STATUS), "hp": be(base + B_HP), "max_hp": be(base + B_MAXHP),
            "types": (read(base + B_TYPES), read(base + B_TYPES + 1)),
            "moves": [(m, p) for m, p in zip(moves, pp) if m],
            "stats": [be(base + B_STATS + 2 * k) for k in range(5)]}


def read_battle(emu) -> dict | None:
    mode = ram.read(emu, BATTLE_MODE)
    if mode == 0:
        return None
    rom = rom_bytes(str(emu.path))
    names = move_names(str(emu.path))
    me, foe = _side(emu, BATTLE_MON, None), _side(emu, ENEMY_MON, 1)
    for side in (me, foe):
        side["name"] = species_name(rom, side["species"])
        side["type_names"] = sorted({TYPE_NAMES.get(t, "?") for t in side["types"]})
    me["move_facts"] = []
    for move, pp in me["moves"]:
        info = move_info(rom, move)
        me["move_facts"].append({"move": move, "name": names[move - 1], "pp": pp,
                                 "max_pp": info["max_pp"], "power": info["power"],
                                 "type": TYPE_NAMES.get(info["type"], "?"),
                                 "accuracy": info["accuracy"],
                                 "vs_foe": effectiveness(rom, info["type"], foe["types"])})
    return {"mode": "wild" if mode == 1 else "trainer", "me": me, "foe": foe}


# ----------------------------------------------------------------------------- menus
MAIN_MENU_BOX = (8, 12, 19, 17)
MAIN_CURSOR = {"fight": (9, 14), "pack": (14, 14), "pokemon": (9, 16), "run": (14, 16)}
FIGHT_BOX = (0, 8, 9, 17)


def screen_state(emu) -> str:
    """'main' (싸우다/가방/포켓몬/도망치다), 'fight' (move list), or 'other'."""
    for m in menus(emu):
        if m["box"] == MAIN_MENU_BOX and m["options"] and m["options"][0].startswith("싸우다"):
            return "main"
        if m["box"] == FIGHT_BOX:
            return "fight"
    return "other"


def _cursor_at(emu) -> tuple[int, int] | None:
    from demos.pokemon.screen import cursor_cells

    cells = cursor_cells(emu, rows=range(12, 18), cols=range(8, 20))
    for name, (c, r) in MAIN_CURSOR.items():
        if (c, r) in cells:
            return (c, r)
    return None


def choose_main(emu, action: str) -> bool:
    target = MAIN_CURSOR[action]
    for _ in range(6):
        here = _cursor_at(emu)
        if here == target:  # A until the main menu's ▶ is gone (it drops a press after it is drawn)
            for _ in range(4):
                emu.step(8)
                emu.press("a")
                emu.step(20)
                if _cursor_at(emu) != target:
                    return True
            return False
        if here is None:
            return False
        if here[0] != target[0]:
            emu.press("right" if target[0] > here[0] else "left", hold=4, after=10)
        else:
            emu.press("down" if target[1] > here[1] else "up", hold=4, after=10)
    return False


def choose_move(emu, slot: int) -> bool:
    """In the move list, move the cursor to `slot` (0-3) and confirm."""
    for _ in range(8):
        fight = [m for m in menus(emu) if m["box"] == FIGHT_BOX]
        if not fight:
            return False
        here = fight[0]["selected"]
        if here == slot:  # A until the move list closes: the list drops a press for a few frames after
            for _ in range(4):  # it is drawn (final889 chose Metronome 20,000 times against Morty's
                emu.step(8)  # Haunter, each A dropped, the turn never played)
                emu.press("a")
                emu.step(20)
                if not [m for m in menus(emu) if m["box"] == FIGHT_BOX and m["selected"] == slot]:
                    return True
            return False
        emu.press("down" if slot > here else "up", hold=4, after=10)
    return False


# ----------------------------------------------------------------------------- bag
def _bag_rows(emu) -> list[str]:
    from demos.pokemon.screen import read_line

    return [read_line(emu, r, 9, 20).replace("·", "").strip() for r in range(2, 12, 2)]


def _bag_cursor_row(emu) -> int | None:
    from demos.pokemon.screen import cursor_cells

    cells = cursor_cells(emu, rows=range(3, 13), cols=range(8, 9))
    for i, r in enumerate(range(3, 13, 2)):
        if (8, r) in cells:
            return i
    return None


def pick_bag_item(emu, name: str) -> bool:
    """With the bag open, find `name` in any pocket, put the cursor on it and press A. A pocket
    shows five lines and remembers its cursor, so each pocket is walked down to its end and
    then up to its top before the next one. The bag drops a press now and then, so an end is
    two presses in a row that change nothing."""
    def state():
        """The rows and the ▶, once they hold still for 8 frames: a pocket draws row by row, and
        a row read half drawn sent the cursor past its item (k16e's Master Ball, refused twice)."""
        now = tuple(_bag_rows(emu)), _bag_cursor_row(emu)
        for _ in range(12):
            emu.step(8)
            again = tuple(_bag_rows(emu)), _bag_cursor_row(emu)
            if again == now:
                return now
            now = again
        return now

    def drawn(previous=None):
        for _ in range(40):  # up to 80 frames for the pocket to be drawn (or redrawn)
            now = state()
            if any(now[0]) and now[1] is not None and now != previous:
                return now
            emu.step(2)
        return state()

    def press_a_on(direction_order, tries=30):
        """Within the pocket on screen: to the row that starts with `name`, then A."""
        for direction in direction_order:
            still = 0
            for _ in range(tries):
                rows, here = state()
                if here is not None and rows[here].startswith(name):
                    emu.press("a")
                    emu.step(30)
                    return True
                target = next((i for i, r in enumerate(rows) if r.startswith(name)), None)
                before = (rows, here)
                emu.press(("up" if target < here else "down") if target is not None and here is not None
                          else direction, hold=6, after=20)
                still = still + 1 if state() == before else 0
                if still >= 3:
                    break  # the end of this pocket in this direction
        return False

    drawn()
    if name.endswith("볼"):  # a ball: straight to the ball pocket, known by its rows (every one a
        # ball), not walking the others (a full items pocket took all the tries at Ho-Oh)
        for _ in range(6):
            rows, _here = state()
            named = [r for r in rows if r]
            if any(r.endswith("볼") for r in named) and all(r.endswith("볼") or r == "그만두다" for r in named):
                # (a ball in it: an empty items pocket is 그만두다 alone, and op7n11-op7n20, nothing in
                # theirs, threw no ball in 76 tries and never caught the Slowpoke for Surf)
                return press_a_on(("up", "down"))
            emu.press("right", hold=8, after=40)
            drawn((rows, _here))
        return False
    for _ in range(4):  # pockets
        for direction in ("down", "up"):
            still = 0
            for _ in range(80):
                rows, here = state()
                if here is not None and rows[here].startswith(name):
                    emu.press("a")
                    emu.step(30)
                    return True
                target = next((i for i, r in enumerate(rows) if r.startswith(name)), None)
                before = (rows, here)
                if target is not None and here is not None:
                    emu.press("up" if target < here else "down", hold=6, after=20)
                    continue
                emu.press(direction, hold=6, after=20)
                still = still + 1 if state() == before else 0
                if still >= 2:
                    break  # the end of this pocket in this direction
        pocket = state()
        for _ in range(4):  # the next pocket; a press can be dropped, so until the list changes
            emu.press("right", hold=8, after=40)
            if drawn(pocket) != pocket:
                break
    return False


def pick_hm(emu, hm: int, name: str) -> bool:
    """With the bag open: go to the TM/HM pocket (where `name` shows), then to the top of the
    list and down to HM `hm` by its place in the list (TMs held, then HMs held, in order, as
    the TM/HM counts in RAM say), and press A. The pocket's ▶ blinks, so it is not read."""
    from demos.pokemon import ram

    def rows_now(previous=None):
        for _ in range(50):  # the bag draws a pocket over ~80 frames
            rows = tuple(_bag_rows(emu))
            if any(rows) and rows != previous:
                return rows
            emu.step(2)
        return tuple(_bag_rows(emu))

    rows = rows_now()
    for _ in range(5):  # find the pocket that lists it
        if any(r.startswith(name) for r in rows):
            break
        for _ in range(4):
            emu.press("right", hold=8, after=20)
            new = rows_now(rows)
            if new != rows:
                rows = new
                break
    else:
        return False
    held_tms = sum(1 for i in range(50) if ram.read(emu, ram.TMS_HMS + i))
    index = held_tms + sum(1 for k in range(1, hm) if ram.read(emu, ram.TMS_HMS + 49 + k))
    for _ in range(held_tms + 8):
        emu.press("up", hold=6, after=10)
    for _ in range(index):
        emu.press("down", hold=6, after=14)
    emu.step(10)
    emu.press("a", hold=6, after=30)
    return True


def pick_party_slot(emu, slot: int) -> None:
    """On the party screen: wait for its ▶ (column 0, row 1 + 2 * slot per Pokémon), put it on
    party slot `slot`, press A."""
    from demos.pokemon.screen import cursor_cells

    rows = []
    for _ in range(60):
        rows = sorted(r for c, r in cursor_cells(emu, cols=range(0, 1)))
        if rows:
            break
        emu.step(2)
    for _ in range(20):  # the ▶ blinks: a row is read afresh after each press, never assumed
        if not rows:
            break
        if rows[0] == 1 + 2 * slot:
            emu.step(8)  # and read once more before the A (a stale row sent final113's HM to a Rattata)
            again = sorted(r for c, r in cursor_cells(emu, cols=range(0, 1)))
            if not again or again[0] == rows[0]:
                break
            rows = again
            continue
        emu.press("down" if rows[0] < 1 + 2 * slot else "up", hold=6, after=16)
        for _ in range(10):
            fresh = sorted(r for c, r in cursor_cells(emu, cols=range(0, 1)))
            if fresh:
                rows = fresh
                break
            emu.step(2)
    for _ in range(3):  # the screen takes input a few frames after it is drawn: A until it goes
        emu.step(12)
        emu.press("a", hold=6, after=20)
        emu.step(20)
        if not cursor_cells(emu, cols=range(0, 1)):
            break


def use_item(emu, name: str, target_slot: int | None) -> bool:
    """Bag -> item -> 사용하다 -> (target Pokémon). Balls are thrown with no target."""
    if not choose_main(emu, "pack"):
        return False
    emu.step(30)
    if not pick_bag_item(emu, name):
        emu.press("b")
        emu.press("b")
        return False
    for _ in range(40):  # the 사용하다 / 그만두다 submenu is drawn a few frames later
        sub = [m for m in menus(emu) if m["options"][:1] == ["사용하다"]]
        if sub:
            emu.step(8)
            if sub[0]["selected"] != 0:
                emu.press("up", hold=6, after=20)
            emu.press("a", hold=6, after=20)
            break
        emu.step(2)
    if target_slot is not None:
        pick_party_slot(emu, target_slot)
    return True

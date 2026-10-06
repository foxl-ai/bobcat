"""Work-RAM addresses of Korean Pokémon Gold, found by experiment.

The Korean build keeps the US game's variables in the same order, but the Hangul text
buffers move them: each block of variables sits a constant distance from its address in
pret's US `pokegold.sym`. Every address below was confirmed on the Korean ROM, with the
check named next to it. All D000-DFFF addresses are in WRAM bank 1.

| US block (pokegold.sym)           | shift | confirmed by                                        |
|-----------------------------------|------:|-----------------------------------------------------|
| C3A0 wTilemap, C700 map blocks    |     0 | dialog frame tiles; block border of the 1F map      |
| D081-D19C map header, script flags| +0xBD | 2F is 4x3 blocks, 1F 5x4; wScriptRunning 0 -> 0xFF  |
| D1FD wObjectStructs               | +0xB5 | player MAP_X/MAP_Y move with every step             |
| D573 wMoney                       | +0xB3 | 3000 at the start                                   |
| DA00 wMapGroup .. wXCoord         | +0xFD | 24/7 bedroom, 24/6 after the stairs                 |
"""

from __future__ import annotations

BANK = 1

# map and position (US DA00-DA03 + 0xFD)
MAP_GROUP, MAP_NUMBER, Y_COORD, X_COORD = 0xDAFD, 0xDAFE, 0xDAFF, 0xDB00

# map header block (US + 0xBD)
MAP_TILESET = 0xD082 + 0xBD
MAP_HEIGHT, MAP_WIDTH = 0xD087 + 0xBD, 0xD088 + 0xBD
MAP_SCRIPTS_BANK = 0xD08C + 0xBD
MAP_EVENTS_POINTER = 0xD08F + 0xBD  # little endian, in MAP_SCRIPTS_BANK
CONNECTIONS = {"north": 0xD092 + 0xBD, "south": 0xD09E + 0xBD,  # group, number; 12 bytes each
               "west": 0xD0AA + 0xBD, "east": 0xD0B6 + 0xBD}
TILESET_COLLISION_BANK = 0xD0C8 + 0xBD
TILESET_COLLISION_POINTER = 0xD0C9 + 0xBD
SCRIPT_FLAGS, SCRIPT_MODE, SCRIPT_RUNNING = 0xD15B + 0xBD, 0xD15E + 0xBD, 0xD15F + 0xBD

# objects (US D1FD + 0xB5): struct 0 is the player, 0x28 bytes each, 13 structs
OBJECT_STRUCTS = 0xD1FD + 0xB5
OBJECT_STRUCT_LENGTH = 0x28
OBJECT_COUNT = 13
OBJ_SPRITE, OBJ_MAP_OBJECT_INDEX, OBJ_FACING = 0x00, 0x01, 0x0D
OBJ_MAP_X, OBJ_MAP_Y = 0x10, 0x11  # map coordinates + 4

# player data (US + 0xB3)
MONEY = 0xD573 + 0xB3  # 3 bytes, big endian

# WRAM bank 0 (same as US)
TILEMAP = 0xC3A0
OVERWORLD_MAP_BLOCKS = 0xC700  # (width + 6) x (height + 6) blocks, 3-block border
MAP_BORDER = 3


def read(emu, address: int) -> int:
    return emu.byte(address, BANK if address >= 0xD000 else None)


def read16(emu, address: int) -> int:
    return read(emu, address) | read(emu, address + 1) << 8


def position(emu) -> dict:
    return {"map": (read(emu, MAP_GROUP), read(emu, MAP_NUMBER)),
            "x": read(emu, X_COORD), "y": read(emu, Y_COORD)}


def script_running(emu) -> bool:
    return read(emu, SCRIPT_RUNNING) != 0


def money(emu) -> int:
    b = [read(emu, MONEY + i) for i in range(3)]
    return b[0] << 16 | b[1] << 8 | b[2]

# party (US DA22 + 0xFD): count, species list (6 + 0xFF), then six 48-byte structs
PARTY_COUNT = 0xDA22 + 0xFD
PARTY_MON1 = 0xDA2A + 0xFD
PARTY_MON_LENGTH = 0x30
# party_struct offsets (pret constants/pokemon_data_constants.asm)
MON_SPECIES, MON_ITEM, MON_MOVES, MON_EXP, MON_PP = 0x00, 0x01, 0x02, 0x08, 0x17
MON_LEVEL, MON_STATUS, MON_HP, MON_MAXHP = 0x1F, 0x20, 0x22, 0x24
MON_STATS = 0x26  # attack, defense, speed, special attack, special defense (2 bytes each)


def be16(emu, address: int) -> int:
    return read(emu, address) << 8 | read(emu, address + 1)


EGG = 0xFD


def party(emu) -> list[dict]:
    out = []
    for i in range(min(read(emu, PARTY_COUNT), 6)):
        base = PARTY_MON1 + i * PARTY_MON_LENGTH
        moves = [read(emu, base + MON_MOVES + k) for k in range(4)]
        raw = [read(emu, base + MON_PP + k) for k in range(4)]
        pp = [x & 0x3F for x in raw]
        out.append({"species": read(emu, base + MON_SPECIES), "item": read(emu, base + MON_ITEM),
                    "level": read(emu, base + MON_LEVEL), "status": read(emu, base + MON_STATUS),
                    "hp": be16(emu, base + MON_HP), "max_hp": be16(emu, base + MON_MAXHP),
                    "moves": [m for m in moves if m], "pp": [p for m, p in zip(moves, pp) if m],
                    "pp_ups": [x >> 6 for m, x in zip(moves, raw) if m],
                    "stats": [be16(emu, base + MON_STATS + 2 * k) for k in range(5)],
                    "egg": read(emu, PARTY_COUNT + 1 + i) == EGG})  # the species list says EGG
    return out

# bag pockets (US + 0xB3): count, (item, quantity) pairs, 0xFF
NUM_ITEMS = 0xD5B7 + 0xB3
NUM_KEY_ITEMS = 0xD5E1 + 0xB3  # count, item ids, 0xFF
NUM_BALLS = 0xD5FC + 0xB3
JOHTO_BADGES = 0xD57C + 0xB3
TMS_HMS = 0xD57E + 0xB3  # 57 counts: TM01-TM50, then HM01-HM07
HM_MOVES = {1: 15, 2: 19, 3: 57, 4: 70, 5: 148, 6: 250, 7: 127}  # cut, fly, surf, strength, flash, whirlpool, waterfall
PLAYER_STATE = 0xD682 + 0xB3  # wPlayerState (0 walking, 1 bike, 4 surfing); 4 seen on water 2026-09-29
KANTO_BADGES = 0xD57D + 0xB3
# wPokegearFlags, then wRadioTuningKnob (US D67C, D67D: after the PC items, two bytes before
# wRegisteredItem; the same + 0xB3 as wPlayerState three bytes on)
POKEGEAR_FLAGS = 0xD67C + 0xB3
RADIO_KNOB = 0xD67D + 0xB3
POKEGEAR_CARDS = {0: "지도", 1: "라디오", 2: "전화", 3: "확장"}  # bit: card


def pokegear_cards(emu) -> set[str]:
    """The Pokégear's cards (the radio needs the Radio Card; Kanto's stations the EXPN Card)."""
    flags = read(emu, POKEGEAR_FLAGS)
    if not flags & 0x80:  # no Pokégear yet
        return set()
    return {name for bit, name in POKEGEAR_CARDS.items() if flags >> bit & 1}


def pocket(emu, address: int) -> list[tuple[int, int]]:
    count = read(emu, address)
    out = []
    for i in range(min(count, 50)):
        item, qty = read(emu, address + 1 + 2 * i), read(emu, address + 2 + 2 * i)
        if item in (0, 0xFF):
            break
        out.append((item, qty))
    return out


def badges(emu) -> int:
    return bin(read(emu, JOHTO_BADGES)).count("1") + bin(read(emu, KANTO_BADGES)).count("1")

# map objects (US wMap1Object D455 + 0xC5): 16 bytes each, 15 entries; object struct id
# (0xFF = not loaded), sprite, y + 4, x + 4, movement, ..., event flag (0xFFFF = always there)
MAP_OBJECTS = 0xD455 + 0xC5
MAP_OBJECT_LENGTH = 16
MAP_OBJECT_COUNT = 15
EVENT_FLAGS = 0xD7B7 + 0x93  # wEventFlags: the lab ball flags 1600-1602, Ilex Forest's ten Farfetch'd flags (one clear) and Route 30's scene flag 1812 all fit


def map_objects(emu) -> list[dict]:
    out = []
    for i in range(MAP_OBJECT_COUNT):
        b = MAP_OBJECTS + i * MAP_OBJECT_LENGTH
        sprite = read(emu, b + 1)
        if sprite == 0:
            continue
        flag = read(emu, b + 12) | read(emu, b + 13) << 8
        out.append({"index": i + 1, "struct": read(emu, b), "sprite": sprite,
                    "y": read(emu, b + 2) - 4, "x": read(emu, b + 3) - 4, "flag": flag})
    return out


def event_flag(emu, flag: int) -> bool:
    return bool(read(emu, EVENT_FLAGS + flag // 8) >> (flag % 8) & 1)


def hms(emu) -> list[int]:
    """The HM numbers (1-7) in the bag."""
    return [k for k in range(1, 8) if read(emu, TMS_HMS + 49 + k)]


def key_items(emu) -> list[int]:
    """The key items pocket: a count, then item ids (no quantities)."""
    count = read(emu, NUM_KEY_ITEMS)
    out = []
    for i in range(min(count, 25)):
        item = read(emu, NUM_KEY_ITEMS + 1 + i)
        if item in (0, 0xFF):
            break
        out.append(item)
    return out

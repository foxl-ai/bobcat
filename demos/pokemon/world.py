"""The current map as the game itself holds it: walkable tiles, warps, signs, people, exits.

Everything comes from RAM and from the ROM data the RAM points at: the map's block buffer
(C700), the tileset's collision table, the map's event list (warps, coordinate triggers, signs,
people) and its connections. Nothing about any particular map is written here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from demos.pokemon import ram

# collision codes (pret constants/collision_constants.asm)
FLOOR_CODES = {0x00, 0x01, 0x03, 0x04, 0x10, 0x14, 0x18, 0x1C, 0x1E, 0x1F, 0x23, 0x2B, 0x60,
               0x68} | set(range(0x38, 0x3C)) | set(range(0x40, 0x58))
GRASS_CODES = {0x14, 0x18, 0x10, 0x1C}
WATER_CODES = {0x21, 0x29}
WARP_CODES = set(range(0x70, 0x80))
CARPET_DIRECTION = {0x70: "down", 0x76: "left", 0x78: "up", 0x7E: "right"}
# a ledge tile is stood on; pressing one of its directions jumps two tiles (pret's jump check
# reads wPlayerStandingTile). Corner ledges accept both of their directions.
LEDGE_DIRECTIONS = {0xA0: {"right"}, 0xA1: {"left"}, 0xA2: {"up"}, 0xA3: {"down"},
                    0xA4: {"down", "right"}, 0xA5: {"down", "left"}, 0xA6: {"up", "right"},
                    0xA7: {"up", "left"}}
# a wall on one side of an otherwise walkable tile: movement across that side is blocked
SIDE_WALL = {0xB0: "right", 0xB1: "left", 0xB2: "up", 0xB3: "down"}
CUT_TREE = 0x12
ICE = 0x23  # the player slides on ice until the next tile is blocked or is not ice
WATERFALL = 0x33
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


@dataclass
class Warp:
    x: int
    y: int
    to: tuple[int, int]
    warp_id: int
    carpet: str | None = None  # step off in this direction to use it


@dataclass
class Person:
    index: int  # object struct slot
    sprite: int
    x: int
    y: int
    map_object: int
    certain: bool = True  # on screen, or always present; an off-screen event object may be gone

    @property
    def tiles(self) -> set[tuple[int, int]]:
        """The tiles it stands on: one, or two by two for a big one (Vermilion's sleeping Snorlax
        at (34,8) fills (34-35, 8-9); pokegold engine/overworld/npc_movement.asm)."""
        if self.sprite in big_sprites():
            return {(self.x + dx, self.y + dy) for dx in (0, 1) for dy in (0, 1)}
        return {(self.x, self.y)}


@lru_cache(maxsize=1)
def big_sprites() -> frozenset[int]:
    from demos.pokemon.labels import english

    return frozenset(int(k, 16) for k, v in english()["sprites"].items() if v.startswith("SPRITE_BIG_"))


@dataclass
class MapView:
    map: tuple[int, int]
    width: int  # in walking tiles
    height: int
    collision: list[list[int]]
    warps: list[Warp]
    signs: list[tuple[int, int, int]]  # x, y, type
    coord_events: list[tuple[int, int]]
    people: list[Person]
    connections: dict[str, tuple[int, int]]
    player: tuple[int, int] = (0, 0)
    blocked_by_people: set = field(default_factory=set)

    def code(self, x: int, y: int) -> int | None:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.collision[y][x]
        return None


def _rom_reader(emu, bank: int):
    def rom(address: int) -> int:
        return emu.pb.memory[bank, address] if address >= 0x4000 else emu.pb.memory[address]
    return rom


def _with_changed_blocks(emu, bh: int, bw: int, blocks) -> list:
    """The ROM's blocks with those the game changed in its block buffer (C700, three blocks of
    border on each side): a tree cut down, a rock smashed, the shutters the Goldenrod switches
    open (a dozen blocks). In battle the buffer holds other data and differs everywhere, so
    then, or when most of the map differs, the ROM's blocks stand."""
    from demos.pokemon.battle import BATTLE_MODE

    if ram.read(emu, BATTLE_MODE):
        return blocks
    stride = bw + 6
    live = [[emu.byte(0xC700 + (y + 3) * stride + x + 3) for x in range(bw)] for y in range(bh)]
    changed = [(x, y) for y in range(bh) for x in range(bw) if live[y][x] != blocks[y][x]]
    if not changed or len(changed) > max(6, bh * bw // 8):
        return blocks
    out = [list(row) for row in blocks]
    for x, y in changed:
        out[y][x] = live[y][x]
    return out


def read_map(emu) -> MapView:
    r = lambda a: ram.read(emu, a)  # noqa: E731
    from demos.pokemon.maps import map_blocks

    group, number = r(ram.MAP_GROUP), r(ram.MAP_NUMBER)
    bh, bw, blocks = map_blocks(str(emu.path), group, number)
    blocks = _with_changed_blocks(emu, bh, bw, blocks)
    cbank = r(ram.TILESET_COLLISION_BANK)
    caddr = ram.read16(emu, ram.TILESET_COLLISION_POINTER)
    collision = []
    for y in range(bh * 2):
        row = []
        for x in range(bw * 2):
            block = blocks[y // 2][x // 2]
            row.append(emu.pb.memory[cbank, caddr + block * 4 + (y % 2) * 2 + (x % 2)])
        collision.append(row)

    rom = _rom_reader(emu, r(ram.MAP_SCRIPTS_BANK))
    p = ram.read16(emu, ram.MAP_EVENTS_POINTER) + 2  # two filler bytes
    warps = []
    count = rom(p)
    p += 1
    for _ in range(count):
        y, x, warp_id, g, m = (rom(p + k) for k in range(5))
        code = collision[y][x] if y < len(collision) and x < len(collision[0]) else None
        warps.append(Warp(x, y, (g, m), warp_id, CARPET_DIRECTION.get(code)))
        p += 5
    count = rom(p)
    p += 1
    coord_events = [(rom(p + 8 * i + 2), rom(p + 8 * i + 1)) for i in range(count)]
    p += 8 * count
    count = rom(p)
    p += 1
    signs = [(rom(p + 5 * i + 1), rom(p + 5 * i), rom(p + 5 * i + 2)) for i in range(count)]

    # people on screen have an object struct with their live position; the game loads only
    # those, so everyone else comes from the map's object list (where they start), unless
    # their event flag hides them
    people, loaded = [], set()
    for i in range(1, ram.OBJECT_COUNT):
        base = ram.OBJECT_STRUCTS + i * ram.OBJECT_STRUCT_LENGTH
        sprite = r(base + ram.OBJ_SPRITE)
        if sprite == 0:
            continue
        index = r(base + ram.OBJ_MAP_OBJECT_INDEX)
        loaded.add(index)
        people.append(Person(i, sprite, r(base + ram.OBJ_MAP_X) - 4, r(base + ram.OBJ_MAP_Y) - 4, index))
    for obj in ram.map_objects(emu):
        if obj["index"] in loaded or obj["struct"] != 0xFF:
            continue
        # an off-screen object whose event flag is set is not there (the flag array at D84A was
        # confirmed on 2026-09-29: of Ilex Forest's ten Farfetch'd spots exactly one flag is clear)
        if obj["flag"] != 0xFFFF and obj["flag"] < 2048 and ram.event_flag(emu, obj["flag"]):
            continue
        people.append(Person(100 + obj["index"], obj["sprite"], obj["x"], obj["y"], obj["index"]))
    connections = {}
    for side, address in ram.CONNECTIONS.items():
        g, m = r(address), r(address + 1)
        if g not in (0, 0xFF):
            connections[side] = (g, m)
    view = MapView((group, number), bw * 2, bh * 2, collision, warps, signs, coord_events,
                   people, connections, (r(ram.X_COORD), r(ram.Y_COORD)))
    # only people surely there block the way; off-screen event objects are still offered to talk to
    view.blocked_by_people = {t for p in people if p.certain for t in p.tiles}
    return view


PIT_CODES = {0x60, 0x68}


def active_warps(view: MapView) -> set[tuple[int, int]]:
    """Warp tiles that take the player away when stepped on: doors, stairs, mats and pits. A
    warp on plain floor is only a landing spot (where a fall in the Ecruteak gym puts you)."""
    return {(w.x, w.y) for w in view.warps
            if view.code(w.x, w.y) in WARP_CODES or view.code(w.x, w.y) in PIT_CODES
            or view.code(w.x, w.y) in CARPET_DIRECTION}


def can_step(view: MapView, x: int, y: int, direction: str) -> tuple[int, int] | None:
    """Where one press of `direction` from (x, y) ends, or None if it cannot move."""
    dx, dy = DIRECTIONS[direction]
    here = view.code(x, y)
    if here in SIDE_WALL and SIDE_WALL[here] == direction:
        return None
    if here in LEDGE_DIRECTIONS and direction in LEDGE_DIRECTIONS[here]:
        landing = (x + 2 * dx, y + 2 * dy)
        code = view.code(*landing)
        if code is None or landing in view.blocked_by_people or not _walkable(code):
            return None
        return landing
    nx, ny = x + dx, y + dy
    target = view.code(nx, ny)
    if target is None or (nx, ny) in view.blocked_by_people:
        return None
    if target in SIDE_WALL and SIDE_WALL[target] == OPPOSITE[direction]:
        return None
    if target == WATERFALL and direction == "down" and here in WATER_CODES | {WATERFALL}:
        while view.code(nx, ny) == WATERFALL:  # surfing down a waterfall: the current carries the
            ny += 1  # player to the water at its foot (going up needs Waterfall, examined)
        return (nx, ny) if view.code(nx, ny) in WATER_CODES else None
    if target in WATER_CODES:  # only from water: a player on water is surfing (Surf starts by
        return (nx, ny) if here in WATER_CODES else None  # examining the water); land ends it
    if not _walkable(target):
        return None
    while view.code(nx, ny) == ICE:  # sliding: the next tile in the same direction, if open
        code = view.code(nx + dx, ny + dy)
        if (code is None or not _walkable(code) or (nx + dx, ny + dy) in view.blocked_by_people
                or (code in SIDE_WALL and SIDE_WALL[code] == OPPOSITE[direction])
                or (view.code(nx, ny) in SIDE_WALL and SIDE_WALL[view.code(nx, ny)] == direction)):
            break
        nx, ny = nx + dx, ny + dy
    return (nx, ny)


def _walkable(code: int) -> bool:
    return (code in FLOOR_CODES or code in WARP_CODES or code in SIDE_WALL
            or code in LEDGE_DIRECTIONS)

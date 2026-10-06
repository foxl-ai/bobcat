"""Every map's header, Korean place name and exits, read from the ROM.

Found on the Korean ROM from the WRAM copy of the current map's header (its first five
bytes occur once in the ROM): group 24's headers start at 0x94CB2, nine bytes per map, and
MapGroupPointers (26 little-endian pointers, bank 0x25) at 0x940ED. The header's location
byte indexes the landmark table at 0x92272 (x, y, name pointer; names in bank 0x24).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from demos.pokemon.text import decode

MAP_GROUP_POINTERS = 0x940ED
GROUPS = 26
HEADER_BANK = 0x25
LANDMARKS = 0x92272
LANDMARK_BANK = 0x24
LANDMARK_COUNT = 95


def _offset(bank: int, address: int) -> int:
    return bank * 0x4000 + address - 0x4000 if address >= 0x4000 else address


@lru_cache(maxsize=4)
def rom_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


def header(rom: bytes, group: int, number: int) -> dict:
    p = rom[MAP_GROUP_POINTERS + 2 * (group - 1)] | rom[MAP_GROUP_POINTERS + 2 * (group - 1) + 1] << 8
    h = _offset(HEADER_BANK, p) + 9 * (number - 1)
    b = rom[h:h + 9]
    return {"bank": b[0], "tileset": b[1], "environment": b[2], "attributes": b[3] | b[4] << 8,
            "location": b[5], "music": b[6]}


@lru_cache(maxsize=1)
def landmark_names(path: str) -> list[str]:
    rom = rom_bytes(path)
    out = []
    for k in range(LANDMARK_COUNT):
        e = LANDMARKS + 4 * k
        p = rom[e + 2] | rom[e + 3] << 8
        s = _offset(LANDMARK_BANK, p)
        out.append(decode(rom[s:s + 32]))
    return out


def place_name(path: str, group: int, number: int) -> str:
    rom = rom_bytes(path)
    location = header(rom, group, number)["location"]
    names = landmark_names(path)
    return names[location] if location < len(names) else f"({group},{number})"


def map_events(path: str, group: int, number: int) -> dict:
    """Warps and connections of any map, from its attributes in ROM (no emulator needed)."""
    rom = rom_bytes(path)
    h = header(rom, group, number)
    a = _offset(h["bank"], h["attributes"])
    # map_attributes: border, height, width, blocks bank + pointer, scripts bank + pointer,
    # events pointer, connection flags, then 12 bytes per connection (same order as WRAM D086)
    attr = rom[a:a + 12]
    height, width = attr[1], attr[2]
    scripts_bank = attr[6]
    events = attr[9] | attr[10] << 8
    flags = attr[11]
    connections, offsets = {}, {}
    c = a + 12
    for bit, side in ((3, "north"), (2, "south"), (1, "west"), (0, "east")):
        if flags >> bit & 1:
            connections[side] = (rom[c], rom[c + 1])
            # where the player lands: north/south keep x shifted by the x offset and set y,
            # west/east keep y shifted by the y offset and set x (signed bytes)
            offsets[side] = tuple(v - 256 if v > 127 else v for v in (rom[c + 8], rom[c + 9]))
            c += 12
    e = _offset(scripts_bank, events) + 2
    warps = []
    for i in range(rom[e]):
        y, x, warp_id, g, m = rom[e + 1 + 5 * i: e + 6 + 5 * i]
        warps.append({"x": x, "y": y, "warp": warp_id, "to": (g, m)})
    return {"width": width * 2, "height": height * 2, "warps": warps, "connections": connections,
            "offsets": offsets}


@lru_cache(maxsize=512)
def map_blocks(path: str, group: int, number: int) -> tuple[int, int, tuple[bytes, ...]]:
    """(height, width, rows of block IDs) from the map's attributes in ROM. The WRAM block
    buffer (C700) is shared with battle data and is not reliable around battles."""
    rom = rom_bytes(path)
    h = header(rom, group, number)
    a = _offset(h["bank"], h["attributes"])
    height, width = rom[a + 1], rom[a + 2]
    b = _offset(rom[a + 3], rom[a + 4] | rom[a + 5] << 8)
    return height, width, tuple(rom[b + y * width: b + (y + 1) * width] for y in range(height))


@lru_cache(maxsize=1)
def world_graph(path: str) -> dict:
    """Every map and where its warps and edges lead (the geography the Pokégear map shows)."""
    import json

    maps = json.loads((Path(__file__).resolve().parent / "names_en.json").read_text())["maps"]
    graph = {}
    for key in maps:
        g, n = map(int, key.split(","))
        try:
            ev = map_events(path, g, n)
        except (IndexError, ValueError):
            continue
        graph[(g, n)] = {tuple(w["to"]) for w in ev["warps"]} | set(ev["connections"].values())
    return graph


def distances_to(path: str, targets: set, closed: frozenset = frozenset()) -> dict:
    """Map -> number of map changes to reach any target map (BFS on the reversed graph),
    without the links in `closed` (a -> b pairs the player found it cannot walk to)."""
    from collections import deque

    graph = world_graph(path)
    reverse: dict = {}
    for a, outs in graph.items():
        for b in outs:
            if (a, b) not in closed:
                reverse.setdefault(b, set()).add(a)
    dist = {t: 0 for t in targets}
    queue = deque(targets)
    while queue:
        here = queue.popleft()
        for prev in reverse.get(here, ()):
            if prev not in dist:
                dist[prev] = dist[here] + 1
                queue.append(prev)
    return dist


# the tileset table's ROM offset, found once from the WRAM copy of the current tileset (its 15
# bytes occur once in the ROM): each map's collision data comes from its tileset's entry
TILESET_TABLE: dict[str, int] = {}
TILESET_STRUCT = 0xD0C2 + 0xBD  # wTilesetBank .. wTilesetPalettes, 15 bytes
TILESET_ENTRY = 15


def find_tileset_table(emu) -> None:
    path = str(emu.path)
    if path in TILESET_TABLE:
        return
    from demos.pokemon import ram

    rom = rom_bytes(path)
    live = bytes(emu.byte(TILESET_STRUCT + i) for i in range(TILESET_ENTRY))
    at = rom.find(live)
    if at < 0 or rom.count(live) != 1:
        return  # not found: exits keep the map-level distances
    TILESET_TABLE[path] = at - TILESET_ENTRY * emu.byte(ram.MAP_TILESET)


@lru_cache(maxsize=1024)
def map_collision(path: str, group: int, number: int) -> tuple[tuple[int, ...], ...]:
    """The collision code of every walking tile of a map, from the ROM (as the map starts)."""
    rom = rom_bytes(path)
    entry = TILESET_TABLE[path] + TILESET_ENTRY * header(rom, group, number)["tileset"]
    bank, address = rom[entry + 6], rom[entry + 7] | rom[entry + 8] << 8
    bh, bw, blocks = map_blocks(path, group, number)
    return tuple(tuple(rom[_offset(bank, address + blocks[y // 2][x // 2] * 4 + (y % 2) * 2 + (x % 2))]
                       for x in range(bw * 2)) for y in range(bh * 2))


@lru_cache(maxsize=8)
def region_graph(path: str, abilities: frozenset = frozenset()) -> tuple[dict, dict]:
    """The Pokégear map at the level of areas: a map cut in two by walls or water (Route 43's
    halves, Route 42 either side of Mt. Mortar) is two areas. Returns (area of each walking tile
    per map, links area -> areas by warps and edges). `abilities` are the field moves the
    player has the HM for ("surf", "cut", "whirlpool", "waterfall"): with them water, trees,
    whirlpools and waterfalls join areas. People and boulders are not in the ROM's map."""
    from demos.pokemon.world import DIRECTIONS, OPPOSITE, SIDE_WALL, WATER_CODES, MapView, _walkable, can_step

    # the moves the game allows, one way where the game is one way (ledges): an area is a
    # set of tiles each reachable from every other (a strongly connected part); a ledge or a
    # slide from one area to another is a one-way link inside the map
    swap = {0x23: 0x00}  # ice as floor: a slide can be steered along the way (the Ice Path)
    if "cut" in abilities:
        swap[0x12] = 0x00
    if "whirlpool" in abilities:
        swap[0x24] = 0x29
    if "waterfall" in abilities:
        swap[0x33] = 0x29
    surf = "surf" in abilities
    area: dict = {}
    doors: dict = {}  # map -> door, stairs and pit tiles
    inner: dict = {}  # (map, area) -> areas of the same map it leads to one way
    for m in world_graph(path):
        try:
            grid = [[swap.get(c, c) for c in row] for row in map_collision(path, *m)]
        except (IndexError, KeyError):
            continue
        h, w = len(grid), len(grid[0]) if grid else 0
        view = MapView(m, w, h, grid, [], [], [], [], {})
        nodes = [(x, y) for y in range(h) for x in range(w)
                 if _walkable(grid[y][x]) or (surf and grid[y][x] in WATER_CODES)]
        index = {n: i for i, n in enumerate(nodes)}
        from demos.pokemon.world import CARPET_DIRECTION, PIT_CODES, WARP_CODES

        # a door, stairs or a pit takes the player away when stepped on: a way in, not a way past
        # (Route 27's two Tohjo Falls doors are not a walk between the land on either side). Its
        # tile is only walked off (arriving there); walking into it is the warp's link below
        sinks = {(wp["x"], wp["y"]) for wp in map_events(path, *m)["warps"]
                 if 0 <= wp["y"] < h and 0 <= wp["x"] < w
                 and ((grid[wp["y"]][wp["x"]] in WARP_CODES and grid[wp["y"]][wp["x"]] not in CARPET_DIRECTION)
                      or grid[wp["y"]][wp["x"]] in PIT_CODES)}

        doors[m] = sinks

        def moves(n):
            out = set()
            # a door or a cave mouth is left the way the game walks the player out of it, down (the
            # Ice Path's mouth on Route 44 has floor above it, on the cliff top, that is no way on)
            ways = {"down": DIRECTIONS["down"]} if n in sinks and grid[n[1]][n[0]] in (0x71, 0x7B) else DIRECTIONS
            for d, (dx, dy) in ways.items():
                t = can_step(view, n[0], n[1], d)
                if t is None and surf:  # getting on and off the water (Surf is started on purpose)
                    t2 = (n[0] + dx, n[1] + dy)
                    c = view.code(*t2)
                    here_c = grid[n[1]][n[0]]
                    walled = SIDE_WALL.get(here_c) == d or SIDE_WALL.get(c) == OPPOSITE[d]  # a fence or cliff edge
                    if c is not None and not walled and (c in WATER_CODES or (here_c in WATER_CODES and _walkable(c))):
                        t = t2
                if t is not None and t in index and t not in sinks:
                    out.add(index[t])
            return out

        succ = [moves(n) for n in nodes]
        # Tarjan's strongly connected components, iterative
        comp = [-1] * len(nodes)
        low, num, onstack, stack, counter, count = [0] * len(nodes), [-1] * len(nodes), [False] * len(nodes), [], 0, 0
        for root in range(len(nodes)):
            if num[root] >= 0:
                continue
            work = [(root, iter(succ[root]))]
            num[root] = low[root] = counter
            counter += 1
            stack.append(root)
            onstack[root] = True
            while work:
                v, it = work[-1]
                advanced = False
                for u in it:
                    if num[u] < 0:
                        num[u] = low[u] = counter
                        counter += 1
                        stack.append(u)
                        onstack[u] = True
                        work.append((u, iter(succ[u])))
                        advanced = True
                        break
                    if onstack[u]:
                        low[v] = min(low[v], num[u])
                if advanced:
                    continue
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == num[v]:
                    while True:
                        u = stack.pop()
                        onstack[u] = False
                        comp[u] = count
                        if u == v:
                            break
                    count += 1
        label = [[-1] * w for _ in range(h)]
        for (x, y), i in index.items():
            label[y][x] = comp[i]
        area[m] = label
        for i, outs in enumerate(succ):
            for u in outs:
                if comp[u] != comp[i]:
                    inner.setdefault((m, comp[i]), set()).add((m, comp[u]))

    def areas_at(m, x, y) -> set:
        """The area of a tile, or of the open tiles next to it (a door in a wall)."""
        label = area.get(m)
        if label is None or not (0 <= y < len(label) and 0 <= x < len(label[0])):
            return set()
        if label[y][x] >= 0:
            return {label[y][x]}
        return {label[ny][nx] for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                if 0 <= ny < len(label) and 0 <= nx < len(label[0]) and label[ny][nx] >= 0}

    links: dict = {}
    for m, label in area.items():
        ev = map_events(path, *m)
        grid = map_collision(path, *m)
        for wp in ev["warps"]:
            to = tuple(wp["to"])
            if to not in area or grid[wp["y"]][wp["x"]] == 0:
                continue  # a warp on plain floor is where a fall lands, not an exit
            try:
                land = map_events(path, *to)["warps"][wp["warp"] - 1]
            except IndexError:
                continue
            x, y = wp["x"], wp["y"]
            sources = areas_at(m, x, y)
            if (x, y) in doors.get(m, ()):  # walked into from the tiles beside it
                sources = sources | {label[ny][nx] for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                                     if 0 <= ny < len(label) and 0 <= nx < len(label[0]) and label[ny][nx] >= 0
                                     and (nx, ny) not in doors[m]}
            for a in sources:
                for b in areas_at(to, land["x"], land["y"]):
                    links.setdefault((m, a), set()).add((to, b))
        for side, to in ev["connections"].items():
            if to not in area:
                continue
            yoff, xoff = ev["offsets"][side]
            h, w = len(label), len(label[0])
            edge = {"north": [(x, 0) for x in range(w)], "south": [(x, h - 1) for x in range(w)],
                    "west": [(0, y) for y in range(h)], "east": [(w - 1, y) for y in range(h)]}[side]
            for x, y in edge:
                if label[y][x] < 0:
                    continue
                lx, ly = (x + xoff, yoff) if side in ("north", "south") else (xoff, y + yoff)
                there = area[to]  # the landing tile itself must be open (no door-like neighbours)
                if 0 <= ly < len(there) and 0 <= lx < len(there[0]) and there[ly][lx] >= 0:
                    links.setdefault((m, label[y][x]), set()).add((to, there[ly][lx]))
    for a, outs in inner.items():
        links.setdefault(a, set()).update(outs)
    return area, links


def area_distances(path: str, targets: set, abilities: frozenset = frozenset(),
                   closed: frozenset = frozenset(), only: dict | None = None) -> dict:
    """Area -> number of map changes to reach any area of a target map (for the maps in `only`,
    just those areas), without the map links in `closed` (a -> b pairs the player found it
    cannot walk to)."""
    from collections import deque

    area, links = region_graph(path, abilities)
    reverse: dict = {}
    for a, outs in links.items():
        for b in outs:
            if (a[0], b[0]) not in closed:
                reverse.setdefault(b, set()).add(a)
    only = only or {}
    start = [(m, i) for m in targets if m in area for i in {v for row in area[m] for v in row if v >= 0}
             if m not in only or i in only[m]]
    dist = dict.fromkeys(start, 0)
    queue = deque(start)
    while queue:  # 0-1 BFS: a ledge inside a map costs nothing, a map change one
        here = queue.popleft()
        for prev in reverse.get(here, ()):
            cost = dist[here] + (0 if prev[0] == here[0] else 1)
            if cost < dist.get(prev, 1 << 30):
                dist[prev] = cost
                (queue.appendleft if prev[0] == here[0] else queue.append)(prev)
    return dist

"""Walking: shortest paths on the current map, and executing them one step at a time.

A path is recomputed from RAM before every step, so people who move are avoided. Walking
stops as soon as the game takes over: a map change, a battle, a script (a trainer who sees
the player, a scripted scene), a text box. The caller decides what happens next.
"""

from __future__ import annotations

from collections import deque

from demos.pokemon import ram
from demos.pokemon.screen import text_box
from demos.pokemon.world import DIRECTIONS, MapView, can_step, read_map

STEP_FRAMES = 40  # enough for one 16-frame step, a turn, or a ledge hop


def shortest_path(view: MapView, goals: set[tuple[int, int]],
                  start: tuple[int, int] | None = None, through_warps: bool = False,
                  fallback: bool = True) -> list[str] | None:
    """Shortest walk to any goal. A warp tile that is not a goal is not walked over (stepping on
    a door or a hole on the way takes the player somewhere else); only if there is no other
    way is it allowed."""
    start = start or view.player
    if start in goals:
        return []
    from demos.pokemon.world import active_warps

    warps = set() if through_warps else active_warps(view) - set(goals)
    seen, queue = {start: None}, deque([start])
    while queue:
        here = queue.popleft()
        for direction in DIRECTIONS:
            nxt = can_step(view, *here, direction)
            if nxt is None or nxt in seen or nxt in warps:
                continue
            seen[nxt] = (here, direction)
            if nxt in goals:
                path, node = [], nxt
                while seen[node] is not None:
                    node, d = seen[node]
                    path.append(d)
                return path[::-1]
            queue.append(nxt)
    return None if through_warps or not fallback else shortest_path(view, goals, start, through_warps=True)


def reachable(view: MapView) -> set[tuple[int, int]]:
    """Tiles the player can walk to; a warp tile can be reached but is not walked through."""
    from demos.pokemon.world import active_warps

    warps = active_warps(view)
    seen, queue = {view.player}, deque([view.player])
    while queue:
        here = queue.popleft()
        if here in warps and here != view.player:
            continue
        for direction in DIRECTIONS:
            nxt = can_step(view, *here, direction)
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def interrupted(emu, start_map) -> str | None:
    if (ram.read(emu, ram.MAP_GROUP), ram.read(emu, ram.MAP_NUMBER)) != start_map:
        return "map"
    if ram.script_running(emu):
        return "script"
    if text_box(emu) is not None:
        return "text"
    return None


def step(emu, direction: str) -> tuple[int, int]:
    """Hold `direction` until the player's tile changes (or a turn/bump ends), then release."""
    before = (ram.read(emu, ram.X_COORD), ram.read(emu, ram.Y_COORD))
    emu.pb.button_press(direction)
    moved_at = None
    for f in range(STEP_FRAMES):
        emu.step(1)
        here = (ram.read(emu, ram.X_COORD), ram.read(emu, ram.Y_COORD))
        if here != before and moved_at is None:
            moved_at = f
            break
    emu.pb.button_release(direction)
    # let the move finish: a ledge hop changes the tile mid-jump and lands a tile further, a
    # slide on ice goes on, so wait until the position has been still for 12 frames
    here, still = (ram.read(emu, ram.X_COORD), ram.read(emu, ram.Y_COORD)), 0
    for _ in range(400):
        emu.step(1)
        now = (ram.read(emu, ram.X_COORD), ram.read(emu, ram.Y_COORD))
        still = still + 1 if now == here else 0
        here = now
        if still >= 12:
            break
    return here


def walk_to(emu, goals: set[tuple[int, int]], max_steps: int = 400, through_warps: bool = True) -> dict:
    """Walk towards any goal tile. Returns {"result": ...} with reached/unreachable/interrupted.
    Without `through_warps` a door or a ladder is never used on the way (talking to someone on
    this map must not leave it)."""
    view = read_map(emu)
    start_map = view.map
    stuck = 0
    # people are only in RAM while near the screen: someone seen standing in the way stays in
    # the way while off screen, until their tile is on screen again and free (Azalea gym: a
    # twin two rows off screen made the path flip between two ways at every step)
    remembered: set = set()
    been: dict = {}
    for n in range(max_steps):
        view = read_map(emu)
        if view.player in goals:
            return {"result": "reached", "steps": n}
        px, py = view.player
        on_screen = {(x, y) for x in range(px - 4, px + 6) for y in range(py - 4, py + 5)}
        remembered = (remembered - on_screen) | set(view.blocked_by_people)
        view.blocked_by_people = remembered - {view.player}
        been[view.player] = been.get(view.player, 0) + 1
        if been[view.player] > 4:  # back and forth over the same tiles: the way keeps changing
            return {"result": "blocked", "steps": n, "at": view.player, "tried": "loop"}
        path = shortest_path(view, goals, fallback=through_warps)
        if path is None:
            return {"result": "unreachable", "steps": n}
        before = view.player
        after = step(emu, path[0])
        why = interrupted(emu, start_map)
        if why:
            return {"result": "interrupted", "by": why, "steps": n + 1}
        stuck = stuck + 1 if after == before else 0
        if stuck >= 3:  # a person stood in the way three times, or a turn did not move us
            return {"result": "blocked", "steps": n + 1, "at": after, "tried": path[0]}
    return {"result": "too_far", "steps": max_steps}


def face(emu, direction: str) -> None:
    emu.pb.button_press(direction)
    emu.step(2)
    emu.pb.button_release(direction)
    emu.step(10)


def edge_tiles(view: MapView, side: str) -> set[tuple[int, int]]:
    """Walkable tiles on the map edge that a connection on `side` leaves from."""
    xs = range(view.width)
    ys = range(view.height)
    if side == "west":
        cells = {(0, y) for y in ys}
    elif side == "east":
        cells = {(view.width - 1, y) for y in ys}
    elif side == "north":
        cells = {(x, 0) for x in xs}
    else:
        cells = {(x, view.height - 1) for x in xs}
    from demos.pokemon.world import FLOOR_CODES, WARP_CODES, WATER_CODES

    codes = FLOOR_CODES | WATER_CODES if view.code(*view.player) in WATER_CODES else FLOOR_CODES  # surfing
    doors = {(w.x, w.y) for w in view.warps}
    # a "warp" tile with no warp on it walks like floor: Nugget Bridge is ladder tiles ($72) from
    # Cerulean City's north edge to Route 25, and its crossing was not offered
    return {c for c in cells if (view.code(*c) in codes or (view.code(*c) in WARP_CODES and c not in doors))
            and c not in view.blocked_by_people}


# edge tiles found not to cross (a connection covers only part of an edge): map -> tiles
NOT_CROSSINGS: dict = {}


def leave_by(emu, side: str, only: set | frozenset | None = None) -> dict:
    """Walk to the `side` edge and step off it into the connected map. A connection covers only
    part of the edge, so an edge tile that does not cross is remembered and the next is tried."""
    direction = {"west": "left", "east": "right", "north": "up", "south": "down"}[side]
    start = read_map(emu).map
    for _ in range(8):
        view = read_map(emu)
        tiles = edge_tiles(view, side) - NOT_CROSSINGS.get((start, side), set())
        if only:  # a part of the edge (the option for one part of the next map)
            tiles &= set(only)
        if not tiles:
            return {"result": "no_crossing"}
        r = walk_to(emu, tiles)
        if r["result"] != "reached":
            return r
        here = view_player = (ram.read(emu, ram.X_COORD), ram.read(emu, ram.Y_COORD))
        step(emu, direction)
        emu.step(30)
        now = (ram.read(emu, ram.MAP_GROUP), ram.read(emu, ram.MAP_NUMBER))
        if now != start:
            return {"result": "changed", "map": now}
        if interrupted(emu, start):
            return {"result": "interrupted"}
        NOT_CROSSINGS.setdefault((start, side), set()).add(view_player)
    return {"result": "stayed"}

"""Bobcat presses the buttons: one Choice among the eight Game Boy buttons per step.

The harness only turns the screen into text and presses what Bobcat picks. The state is what
a player sees: the place name, a 10 x 9 grid of the visible tiles around the player (walls,
paths, grass, water, doors, people, ledges), the dialog and menu on screen with the cursor,
and in battle the two Pokémon's names, levels and HP. No routes, no macros, no advice beyond
the fixed guide. One press per question; the harness then waits until the screen settles.

    POKEMON_ROM=... BOBCAT_URL=... python -m demos.pokemon.buttons --start bedroom.state \
        --steps 3000 --out artifacts/demos/pokemon/buttons1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from demos.pokemon import battle as B
from demos.pokemon import ram
from demos.pokemon.emu import Emu
from demos.pokemon.labels import place_label, species_en
from demos.pokemon.screen import menus, text_box
from demos.pokemon.world import (CARPET_DIRECTION, GRASS_CODES, LEDGE_DIRECTIONS, WARP_CODES,
                                 WATER_CODES, read_map, _walkable)

HERE = Path(__file__).resolve().parent
API_USD_PER_MTOK = 0.042
BUTTONS = {"위": ("up", "위로 한 칸 걷거나 메뉴 커서를 위로"),
           "아래": ("down", "아래로 한 칸 걷거나 메뉴 커서를 아래로"),
           "왼쪽": ("left", "왼쪽으로 한 칸 걷거나 커서를 왼쪽으로"),
           "오른쪽": ("right", "오른쪽으로 한 칸 걷거나 커서를 오른쪽으로"),
           "A": ("a", "확인, 대화 넘기기, 앞에 있는 사람이나 물건에 말 걸기"),
           "B": ("b", "취소, 메뉴 닫기"), "START": ("start", "메뉴 열기"), "SELECT": ("select", "등록한 도구")}
LEGEND = "나=@ 벽=# 길=. 풀숲=, 물=~ 출입구=D 사람=P 물건=o 턱=v 표지판=S 카운터=C"


def grid(emu) -> str:
    """The visible 10 x 9 walking tiles; the player is drawn at column 4, row 4."""
    view = read_map(emu)
    px, py = view.player
    from demos.pokemon.agent import OBJECT_LABELS
    from demos.pokemon.labels import person_label

    people = {(p.x, p.y) for p in view.people if person_label(p.sprite) not in OBJECT_LABELS}
    things = {(p.x, p.y) for p in view.people if person_label(p.sprite) in OBJECT_LABELS}
    warps = {(w.x, w.y) for w in view.warps}
    signs = {(x, y) for x, y, _ in view.signs}
    rows = []
    for y in range(py - 4, py + 5):
        row = []
        for x in range(px - 4, px + 6):
            code = view.code(x, y)
            if (x, y) == (px, py):
                row.append("@")
            elif (x, y) in people:
                row.append("P")
            elif (x, y) in things:
                row.append("o")
            elif (x, y) in warps or code in WARP_CODES or code in CARPET_DIRECTION:
                row.append("D")
            elif code is None:
                row.append(" ")
            elif code in (0x90, 0x98):
                row.append("C")
            elif (x, y) in signs:
                row.append("S")
            elif code in LEDGE_DIRECTIONS:
                row.append("v")
            elif code in GRASS_CODES:
                row.append(",")
            elif code in WATER_CODES:
                row.append("~")
            elif _walkable(code):
                row.append(".")
            else:
                row.append("#")
        rows.append("".join(row))
    return "\n".join(rows)


def visible_things(emu) -> str:
    """What is on screen, as offsets from the player (what the eye gives a human player)."""
    from demos.pokemon.agent import OBJECT_LABELS
    from demos.pokemon.labels import person_label

    view = read_map(emu)
    px, py = view.player
    def where(x, y):
        dx, dy = x - px, y - py
        parts = []
        if dy:
            parts.append(f"{'위' if dy < 0 else '아래'}로 {abs(dy)}칸")
        if dx:
            parts.append(f"{'왼쪽' if dx < 0 else '오른쪽'}으로 {abs(dx)}칸")
        return " ".join(parts) or "바로 여기"
    on_screen = lambda x, y: abs(x - px) <= 4 and abs(y - py) <= 4  # noqa: E731
    items = []
    for w in view.warps:
        if on_screen(w.x, w.y):
            items.append(f"출입구 {where(w.x, w.y)}")
    for p in view.people:
        if on_screen(p.x, p.y):
            label = person_label(p.sprite)
            items.append(f"{'물건' if label in OBJECT_LABELS else '사람'}({label}) {where(p.x, p.y)}")
    return "; ".join(items)


def screen_state(emu, rom: bytes, guide: str, recent: list[str], sight: bool = False) -> str:
    pos = ram.position(emu)
    lines = [f"[안내]\n{guide}", f"[장소] {place_label(str(emu.path), *pos['map'])}"]
    b = B.read_battle(emu)
    if b is not None:
        me, foe = b["me"], b["foe"]
        lines.append(f"[전투] 내 포켓몬 {me['name']}({species_en(me['species'])}) Lv{me['level']} "
                     f"HP {me['hp']}/{me['max_hp']} / 상대 {foe['name']}({species_en(foe['species'])}) "
                     f"Lv{foe['level']} HP {round(100 * foe['hp'] / max(1, foe['max_hp']))}%")
    else:
        lines.append(f"[화면] {LEGEND}\n{grid(emu)}")
        if sight:
            seen = visible_things(emu)
            if seen:
                lines.append(f"[보이는 것] {seen}")
        party = ram.party(emu)
        if party:
            lines.append("[포켓몬] " + ", ".join(
                f"Lv{m['level']} HP {m['hp']}/{m['max_hp']}" for m in party))
    box = text_box(emu)
    if box and any(box["lines"]):
        lines.append("[대화] " + " / ".join(x for x in box["lines"] if x)
                     + (" ▼" if box["waiting"] else ""))
    seen = set()
    for m in menus(emu):
        if tuple(m["options"]) in seen:
            continue
        seen.add(tuple(m["options"]))
        opts = [("▶" if i == m["selected"] else "  ") + o for i, o in enumerate(m["options"])]
        lines.append("[메뉴] " + " | ".join(opts))
    if recent:
        lines.append("[최근 누른 버튼] " + " ".join(recent[-12:]))
    return "\n".join(lines)


def press(emu, button: str) -> None:
    """One press: directions are held long enough for one step, then the screen settles."""
    hold = 16 if button in ("up", "down", "left", "right") else 6
    emu.press(button, hold=hold, after=8)
    last, still = emu.screen_sig(), 0
    for _ in range(40):  # up to 80 frames for the screen to stop changing
        emu.step(2)
        sig = emu.screen_sig()
        still = still + 1 if sig == last else 0
        last = sig
        if still >= 4:
            break


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--model", default="bobcat-flash-1.1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sight", action="store_true", help="also list what is on screen as offsets")
    args = parser.parse_args(argv)
    from demos.pokemon.policy import BobcatPolicy

    policy = BobcatPolicy(model=args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    emu = Emu()
    emu.load_file(args.start)
    emu.step(2)
    rom = emu.path.read_bytes()
    guide = (HERE / "guide.ko.txt").read_text().strip()
    recent: list[str] = []
    tokens = failed = 0
    visited = set()
    started = time.perf_counter()
    log = (args.out / "steps.jsonl").open("w")
    for n in range(1, args.steps + 1):
        state = screen_state(emu, rom, guide, recent, sight=args.sight)
        label, p, used, status = policy.choose(
            state, "다음에 누를 버튼 하나를 고른다. 안내를 따라 이야기를 진행한다.",
            {k: v[1] for k, v in BUTTONS.items()})
        tokens += used
        failed += status != 200
        press(emu, BUTTONS[label][0])
        recent.append(label)
        pos = ram.position(emu)
        visited.add(pos["map"])
        log.write(json.dumps({"n": n, "button": label, "p": p, "tokens": used, "status": status,
                              "map": pos["map"], "x": pos["x"], "y": pos["y"]}, ensure_ascii=False) + "\n")
        if n % 100 == 0:
            log.flush()
            party = [(m["level"], m["hp"]) for m in ram.party(emu)]
            print(f"[{time.perf_counter() - started:7.1f}s] step {n} {place_label(str(emu.path), *pos['map'])} "
                  f"({pos['x']},{pos['y']}) party {party} maps {len(visited)} tokens {tokens} "
                  f"${tokens * API_USD_PER_MTOK / 1e6:.4f}", flush=True)
        if n % 500 == 0:
            emu.save_file(args.out / f"s{n:06d}.state")
    emu.save_file(args.out / "end.state")
    summary = {"steps": args.steps, "tokens": tokens, "api_usd": tokens * API_USD_PER_MTOK / 1e6,
               "failed": failed, "maps_visited": sorted(visited), "position": ram.position(emu),
               "party": ram.party(emu), "seconds": time.perf_counter() - started, "model": args.model}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("steps", "tokens", "api_usd", "failed", "position")}, default=str))
    emu.close()


if __name__ == "__main__":
    main()

"""Power-on to the player's bedroom with a fixed input script (the run's start state).

    POKEMON_ROM=... python -m demos.pokemon.intro --out artifacts/demos/pokemon/bedroom.state

The script is fixed before any run and is not a decision: the clock setting keeps the
game's defaults, the player takes the preset name 골드 from the name menu, and the
professor's speech is read with A. Then the game's own options menu is set as a player in a
hurry sets it (`--options`, the default): text speed fast, battle animations off ("빠르게
보다"), battle style set ("승자 계속 타입", no "change Pokémon?" after each foe). Before the
first Hall of Fame, c561 spent 20 of its 30 game hours in battles at 21 seconds a turn. The name menu is checked by its screen signature, so a
drift in the script stops here instead of naming the player something else.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from demos.pokemon.emu import Emu

NAME_MENU_SIG = "11b9c4010189a4c5"  # 이름 후보: ▶스스로 결정하다 / 골드 / 수호 / 인철 / 강산
BOOT_FRAMES = 400
TO_NAME_MENU = 110  # alternating A / START presses from power-on to the name menu
AFTER_NAME = 70  # A presses from the chosen name to the bedroom


def to_bedroom(emu: Emu, shots: list | None = None) -> None:
    emu.step(BOOT_FRAMES)
    for i in range(TO_NAME_MENU):
        emu.press("a" if i % 2 == 0 else "start")
    emu.step(4)
    if emu.screen_sig() != NAME_MENU_SIG:
        raise SystemExit(f"not at the name menu (screen {emu.screen_sig()}); the script drifted")
    emu.press("down")  # 스스로 결정하다 -> 골드
    emu.press("a")
    for i in range(AFTER_NAME):
        emu.press("a")
        if shots is not None and i % 10 == 9:
            shots.append(emu.image())


OPTIONS_ROW = 8  # 가방 / 골드 / 레포트 / 설정 / 닫다 at rows 2, 4, 6, 8, 10 of the START menu
OPTIONS_WANTED = {1: "빠르게", 3: "빠르게 보다", 5: "승자 계속 타입"}  # text speed, animations, battle style


def set_options(emu: Emu) -> None:
    """START, 설정, then: text speed one step left (보통 -> 빠르게), down, animations one right
    (천천히 보다 -> 빠르게 보다), down, battle style one right (교체 -> 승자 계속); each read
    back from the screen, so a drift stops here."""
    from demos.pokemon import screen as S

    def line(row: int) -> str:
        return S.read_line(emu, row, 0, 20).replace("·", " ").strip()

    emu.step(30)
    emu.press("start")
    emu.step(60)
    for _ in range(6):
        if any(r == OPTIONS_ROW for _, r in S.cursor_cells(emu)):
            break
        emu.press("down")
        emu.step(12)
    else:
        raise SystemExit("the START menu's 설정 was not found; the script drifted")
    emu.press("a")
    emu.step(90)
    for key, row in (("left", 1), ("down", None), ("right", 3), ("down", None), ("right", 5)):
        emu.press(key)
        emu.step(12)
    for row, wanted in OPTIONS_WANTED.items():
        if not line(row).endswith(wanted):
            raise SystemExit(f"option row {row} reads {line(row)!r}, not {wanted!r}; the script drifted")
    for _ in range(3):  # out of the options (kept) and the START menu
        emu.press("b")
        emu.step(20)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, help="write a contact sheet of the speech")
    parser.add_argument("--default-options", action="store_true",
                        help="keep the game's default options (slow text, animations; the runs before 2026-10-03)")
    args = parser.parse_args(argv)
    emu = Emu()
    shots: list = []
    to_bedroom(emu, shots if args.sheet else None)
    if not args.default_options:
        set_options(emu)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    emu.save_file(args.out)
    if args.sheet:
        from PIL import Image

        sheet = Image.new("RGB", (160 * len(shots), 144))
        for i, shot in enumerate(shots):
            sheet.paste(shot, (160 * i, 0))
        sheet.resize((320 * len(shots), 288), Image.NEAREST).save(args.sheet)
    print(f"bedroom state after {emu.frames} frames -> {args.out}")
    emu.close()


if __name__ == "__main__":
    main()

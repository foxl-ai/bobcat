"""Game-flow control that is not a decision: reading dialog through, and waiting for control.

`advance` reads each dialog page once it is complete (▼ shown), presses A, and stops at any
menu with a cursor (a yes/no box, a shop, a choice) so the caller can ask Bobcat. Every page
it reads is kept in `transcript`, which the decision state can quote.
"""

from __future__ import annotations

from demos.pokemon import ram
from demos.pokemon.screen import caller_box, cursor_cells, menus, text_box

PAGE_WAIT = 400  # frames to wait for a page to finish printing


def _wait_page(emu) -> bool:
    """Let the current page finish printing: until ▼, a menu, the box closes, or the screen
    stops changing (a page that waits for A without ▼). True if the page is complete."""
    last, still = None, 0
    for _ in range(PAGE_WAIT):
        box = text_box(emu)
        if box is None or box["waiting"] or menus(emu):
            return True
        sig = emu.screen_sig()
        still = still + 1 if sig == last else 0
        last = sig
        if still >= 15:  # 30 frames without a change
            return True
        emu.step(2)
    return False


def advance(emu, transcript: list[str] | None = None, max_pages: int = 80) -> dict:
    """Read dialog until the player has control again or a menu needs an answer."""
    pages: list[str] = []
    idle = 0
    caller = None  # the name the Pokégear shows at the top during a phone call
    for n in range(max_pages * 4):
        complete = _wait_page(emu)
        box = text_box(emu)
        open_menus = menus(emu)
        if open_menus:
            return {"stop": "menu", "menus": open_menus, "pages": pages,
                    "text": box["lines"] if box else [], "caller": caller}
        # a page is read when ▼ shows, or when it stopped changing (some pages wait for A
        # without ▼, e.g. "브케인의 체력이 회복되었다" on the party screen in battle)
        if cursor_cells(emu):
            # a ▶ anywhere is a choice (a menu still being drawn, or an unframed list such as a
            # shop's goods): never press A on it; the caller decides
            return {"stop": "cursor", "pages": pages, "caller": caller}
        if box is not None and (box["waiting"] or complete or ram.script_running(emu)):
            page = " ".join(line for line in box["lines"] if line)
            if page and (not pages or pages[-1] != page):
                caller = caller_box(emu) or caller
                pages.append(page)
                if transcript is not None:
                    transcript.append(page)
            emu.press("a", hold=6, after=6)
            idle = 0
            continue
        if box is None and not ram.script_running(emu):
            idle += 1
            emu.step(10)
            if idle >= 3:
                return {"stop": "free", "pages": pages, "caller": caller}
            continue
        # a script is running without a waiting page: a cutscene, a fade, or a picture that
        # waits for a button (the starter's portrait). A screen still for 60 frames waits for A.
        idle = 0
        sig = emu.screen_sig()
        for _ in range(3):  # (in steps of 20: an HP bar or a fade that ends early goes on at once;
            emu.step(20)  # c561 spent 950 frames a battle turn, 15 of its 30 game hours to the Hall of Fame)
            if emu.screen_sig() != sig or text_box(emu) is not None or not ram.script_running(emu):
                break
        if emu.screen_sig() == sig and text_box(emu) is None and ram.script_running(emu):
            emu.press("a", hold=6, after=30)
            if emu.screen_sig() == sig:  # A did nothing: a full-screen view (town map, PC) closes with B
                emu.press("b", hold=6, after=30)
    return {"stop": "stuck", "pages": pages, "caller": caller}

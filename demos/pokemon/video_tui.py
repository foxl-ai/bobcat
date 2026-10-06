"""The demo video as a terminal dashboard: the game in a box, the panels Bobcat read beside it,
and a running log of its choices, all in a pixel font.

Each recorded frame (one per game second, `run.py --record`) is drawn with the latest row of
the decision log before it. The panels are the row's own facts (place and tile, money,
badges, party, the guide's step, the battle) and the request it was: the options Bobcat
rated highest with their probabilities. The log on the right lists Bobcat's answers (◆) and
what the harness did in between (·): exits it took walking on to a destination Bobcat chose,
and the game's own dialog. Nothing is drawn that the log does not hold.

    python -m demos.pokemon.video_tui --run out/final... --font-dir fonts/ --out pokemon.mp4 \
        [--every 1] [--fps 30] [--from-decision A --to-decision B] [--from-frame F --to-frame G] [--slice K/N] \
        [--lang en [--rom game.gbc]]

`--lang en` draws the dashboard in English for viewers who do not read Korean (en.py): titles,
labels, places, names and Bobcat's options. The request stays as sent, in Korean, under an
English note, and the game's dialog in the log stays Korean, marked as the game's. `--rom` (or
POKEMON_ROM) gives the ROM's own Korean names of items, species and moves beside their English.

The fonts are Galmuri11 and Galmuri9 (SIL Open Font License 1.1), not in this repository.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from demos.pokemon import en as english

W, H = 1920, 1080
GB_FPS = 59.7275
BG, BORDER, DIM, TEXT = (11, 13, 16), (58, 63, 75), (120, 126, 140), (226, 230, 236)
RED, YELLOW, GREEN, BLUE, PURPLE, PINK = (255, 107, 107), (245, 197, 66), (96, 214, 120), (110, 168, 255), \
    (170, 130, 255), (255, 130, 190)
KIND = {"overworld": ("어디로 가서 무엇을 할까", "where to go, what to do"), "battle": ("싸움", "battle turn"),
        "step": ("공략집 단계를 끝냈나", "is the guide step done?"), "yes_no": ("예 / 아니오", "yes or no"),
        "menu": ("메뉴", "menu"), "list": ("목록", "list"), "teach": ("누구에게 가르칠까", "who learns it"),
        "party": ("누구를 내보낼까", "who goes out"), "learn": ("어떤 기술을 잊을까", "which move to forget"),
        "shop": ("무엇을 살까", "what to buy"), "catch": ("잡을까", "catch it?"), "deposit": ("누구를 맡길까", "who goes to the PC"),
        "toss": ("무엇을 버릴까", "what to throw away"), "learn_move": ("기술을 배울까", "learn the move?"),
        "teach_now": ("지금 가르칠까", "teach the HM now?"), "lead": ("누가 먼저 나갈까", "who goes first"),
        "journey": ("걸어간다", "walking on"), "ball": ("어떤 볼을 던질까", "which ball")}
CHIP = {"overworld": GREEN, "battle": RED, "yes_no": YELLOW, "step": PURPLE, "catch": PINK, "lead": BLUE}
LANG = "ko"  # --lang: "en" draws the dashboard in English; "ko" as it always was


def L(ko: str, en: str) -> str:
    """The Korean or the English of a fixed label, by --lang."""
    return en if LANG == "en" else ko


def tr(text):
    """An option or a name from a row in the dashboard's language (Korean: as logged)."""
    return english.to_english(text) if LANG == "en" else text


class Fonts:
    def __init__(self, folder: Path):
        ImageDraw.ImageDraw.fontmode = "1"  # pixel edges, no smoothing
        self.big = ImageFont.truetype(str(folder / "Galmuri11.ttf"), 24)
        self.text = ImageFont.truetype(str(folder / "Galmuri11.ttf"), 24)
        self.small = ImageFont.truetype(str(folder / "Galmuri9.ttf"), 20)
        self.bold = ImageFont.truetype(str(folder / ("Galmuri11-Bold.ttf" if (folder / "Galmuri11-Bold.ttf").exists()
                                                     else "Galmuri11.ttf")), 24)


def fit(draw, text: str, font, width: int) -> str:
    """The text cut to `width`, with an ellipsis when cut."""
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split(" "):
        candidate = f"{line} {word}" if line else word
        if draw.textlength(candidate, font=font) <= width:
            line = candidate
            continue
        if line:
            lines.append(line)
        line = ""
        for ch in word:
            if draw.textlength(line + ch, font=font) > width:
                lines.append(line)
                line = ch
            else:
                line += ch
    if line:
        lines.append(line)
    return lines


def box(draw, x0, y0, x1, y1, title: str, fonts: Fonts, color=YELLOW, english: str = "") -> None:
    """A terminal panel: a border with its title set into the top line."""
    draw.rectangle([x0, y0, x1, y1], outline=BORDER, width=2)
    if title:
        w = draw.textlength(title, font=fonts.bold)
        draw.rectangle([x0 + 12, y0 - 14, x0 + 24 + w + (draw.textlength(english, font=fonts.small) + 10 if english else 0),
                        y0 + 12], fill=BG)
        draw.text((x0 + 18, y0 - 13), title, font=fonts.bold, fill=color)
        if english:
            draw.text((x0 + 28 + w, y0 - 9), english, font=fonts.small, fill=DIM)


def bar(draw, x, y, width, height, share: float, color, back=(32, 36, 44)) -> None:
    draw.rectangle([x, y, x + width, y + height], fill=back)
    if share > 0:
        draw.rectangle([x, y, x + max(2, int(width * min(1.0, share))), y + height], fill=color)


def top_options(row: dict) -> list[tuple[str, list[tuple[str, float]]]]:
    """The questions of a row and their options by probability: [(question, [(option, p)])]."""
    probs = row.get("probs")
    if not probs:
        if row.get("p") is not None:
            return [("", [(row.get("chosen", ""), float(row["p"]))])]
        return []
    if all(isinstance(v, (int, float)) for v in probs.values()):
        return [("", sorted(probs.items(), key=lambda kv: -kv[1]))]
    out = []
    for q, v in probs.items():
        if isinstance(v, dict) and "noul" in v:
            out.append((q, [("그렇다", float(v["noul"]))]))
        elif isinstance(v, dict):
            out.append((q, sorted(v.items(), key=lambda kv: -kv[1])))
    return out


QUESTION = {"where": "어디로", "action": "무엇을", "done": "끝냈나", "teach": "가르칠까", "catch": "잡을까"}
QUESTION_EN = {"where": "where to", "action": "what to do", "done": "done?", "teach": "teach it?", "catch": "catch it?"}


def panels(row: dict | None, rows: list[dict], fonts: Fonts, frame: int, totals: dict) -> Image.Image:
    """Everything but the game screen: drawn once per log row (the clock by the minute)."""
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    facts = (row or {}).get("facts") or {}
    # the game box, its title the place and tile, its foot the guide's step
    gx0, gy0, gx1, gy1 = 24, 48, 24 + 808, 48 + 752  # the screen goes in at (28, 64), 800 x 720
    place = facts.get("place", "")
    if LANG == "en":  # the map's own name when the row has the map, else the label part by part
        place = (english.map_name(*row["map"][:2]) if row and len(row.get("map") or []) >= 2 else "") \
            or english.place(place)
    xy = facts.get("xy")
    box(draw, gx0, gy0, gx1, gy1, f"{place} · ({xy[0]}, {xy[1]})" if xy else place or L("게임 시작", "new game"),
        fonts, RED)
    step = facts.get("step")
    goal = f"{L('목표', 'Goal')}: {step[2]}" if step else L("목표: 새 게임", "Goal: new game")
    draw.rectangle([gx0 + 12, gy1 - 12, gx1 - 12, gy1 + 14], fill=BG)
    draw.text((gx0 + 18, gy1 - 11), fit(draw, goal, fonts.small, gx1 - gx0 - 40), font=fonts.small, fill=YELLOW)

    # what Bobcat read for this answer: the panels of its request, as sent
    state = (row or {}).get("state") or ""
    box(draw, gx0, gy1 + 30, gx1, H - 24, L("Bobcat이 읽은 상태", "What Bobcat read"), fonts, PURPLE,
        L("the request, as sent", ""))
    yy = gy1 + 52
    if LANG == "en" and state:  # the request is shown as Bobcat read it: in Korean
        draw.text((gx0 + 18, yy), "Bobcat's request, as sent (Korean)", font=fonts.small, fill=TEXT)
        yy += 22
    rows_left = (H - 24 - yy - 8) // 22
    for line in [x for x in state.splitlines() if x.strip()][:rows_left]:
        title = line.startswith("━━")
        draw.text((gx0 + 18, yy), fit(draw, line, fonts.small, gx1 - gx0 - 36), font=fonts.small,
                  fill=YELLOW if title else DIM)
        yy += 22
    if not state and row and row.get("kind") == "journey":
        draw.text((gx0 + 18, yy), L("묻지 않고 걸어간다: Bobcat이 고른 곳으로 가는 출구",
                                    "walking on, not asked: an exit on the way to where Bobcat chose"),
                  font=fonts.small, fill=DIM)

    # middle column
    mx0, mx1 = 852, 1292
    y = 48
    seconds = int(frame / GB_FPS)
    badges = facts.get("badges", 0)
    box(draw, mx0, y, mx1, y + 132, L("트레이너", "Trainer"), fonts, YELLOW, L("Trainer", ""))
    draw.text((mx0 + 18, y + 22), L("골드", "Gold"), font=fonts.text, fill=TEXT)
    draw.text((mx0 + 90, y + 22), f"₩{facts.get('money', 0):,}", font=fonts.text, fill=YELLOW)
    draw.text((mx0 + 18, y + 56), L("배지", "Badges"), font=fonts.small, fill=DIM)
    for i in range(16):  # Johto's eight, then Kanto's
        cx = mx0 + 80 + i * 21 + (8 if i >= 8 else 0)
        if i < badges:
            draw.ellipse([cx, y + 60, cx + 16, y + 76], fill=YELLOW if i < 8 else PINK)
        else:
            draw.ellipse([cx, y + 60, cx + 16, y + 76], outline=YELLOW if i < 8 else PINK, width=2)
    clock = f"{seconds // 3600}:{seconds % 3600 // 60:02d}"
    draw.text((mx0 + 18, y + 92), L(f"가 본 곳 {facts.get('maps', 0)}곳 · 게임 시간 {clock}",
                                    f"{facts.get('maps', 0)} places visited · game time {clock}"),
              font=fonts.small, fill=DIM)
    y += 156
    # the guide's step and where Bobcat is going
    box(draw, mx0, y, mx1, y + 206, L("지금 할 일", "Goal") + (L(f" · {step[1]}단계", f" · step {step[1]}") if step else ""),
        fonts, YELLOW, L("Goal", "the guide, in Korean" if step else ""))
    yy = y + 20
    for line in wrap(draw, (step[2] if step else L("새 게임을 시작한다", "start a new game")).split(". ", 1)[-1],
                     fonts.small, mx1 - mx0 - 36)[:6]:
        draw.text((mx0 + 18, yy), line, font=fonts.small, fill=TEXT)
        yy += 24
    dest = facts.get("dest")
    if dest:
        draw.text((mx0 + 18, y + 174), L("가려는 곳", "going to"), font=fonts.small, fill=DIM)
        going = dest.removesuffix("에 간다") if LANG != "en" else english.to_english(dest).removeprefix("go to ")
        draw.text((mx0 + 110, y + 174), fit(draw, going, fonts.small, mx1 - mx0 - 130),
                  font=fonts.small, fill=RED)
    y += 230
    # the party, or the battle and the party
    battle = facts.get("battle")
    party = facts.get("party") or []
    height = 46 + 30 * max(1, len(party)) + (34 if battle else 0)
    box(draw, mx0, y, mx1, y + height, L("싸움" if battle else "파티", "Battle" if battle else "Party"), fonts,
        RED if battle else YELLOW, L("Battle" if battle else "Party", ""))
    yy = y + 22
    if battle:
        who = L("야생", "wild") if battle.get("mode") == "wild" else L("트레이너", "trainer")
        foe = battle["foe"] if LANG != "en" else battle.get("foe_en") or english.name(battle.get("foe") or "")
        draw.text((mx0 + 18, yy), fit(draw, f"vs {foe} Lv{battle['lv']} {who}", fonts.text, 266),
                  font=fonts.text, fill=RED)
        bar(draw, mx0 + 290, yy + 6, 90, 12, battle["hp_pct"] / 100, GREEN if battle["hp_pct"] > 50 else
            YELLOW if battle["hp_pct"] > 20 else RED)
        draw.text((mx0 + 388, yy), f"{battle['hp_pct']}%", font=fonts.small, fill=DIM)
        yy += 34
    if not party:
        draw.text((mx0 + 18, yy), L("아직 포켓몬이 없다", "no Pokémon yet"), font=fonts.small, fill=DIM)
    for name, name_en, level, hp, max_hp in party[:6]:
        draw.text((mx0 + 18, yy), fit(draw, L(name, name_en or name), fonts.small, 120), font=fonts.small, fill=TEXT)
        draw.text((mx0 + 146, yy), f"Lv{level}", font=fonts.small, fill=DIM)
        share = hp / max(1, max_hp)
        bar(draw, mx0 + 212, yy + 6, 110, 12, share, GREEN if share > 0.5 else YELLOW if share > 0.2 else RED)
        draw.text((mx0 + 332, yy), f"{hp}/{max_hp}", font=fonts.small, fill=DIM)
        yy += 30
    y += height + 24
    # the request: what was asked and how Bobcat rated the options
    kind = (row or {}).get("kind", "")
    ko, en = KIND.get(kind, (kind, ""))
    box(draw, mx0, y, mx1, H - 24, "Bobcat", fonts, PURPLE, L(en, "its top options"))
    yy = y + 20
    model = (row or {}).get("model") or ""
    ms = (row or {}).get("ms") or 0
    if model:
        draw.text((mx0 + 18, yy), fit(draw, f"{model}  {ms:.0f} ms", fonts.small, 400), font=fonts.small, fill=PURPLE)
        yy += 26
    if row:
        draw.text((mx0 + 18, yy), L(ko, en or kind), font=fonts.small, fill=TEXT)
        yy += 30
    chosen = (row or {}).get("chosen")
    room = (H - 24 - yy - 12) // 26
    # buttons, option, bar: English is wider than Korean, so its option column takes from the other two
    kw, ox, ow, bx, bw = (96, 136, 136, 278, 90) if LANG != "en" else (80, 120, 170, 296, 72)
    for q, options in top_options(row or {}):
        if room <= 0:
            break
        if q:
            draw.text((mx0 + 18, yy), L(QUESTION.get(q, q), QUESTION_EN.get(q, q)), font=fonts.small, fill=DIM)
            yy += 24
            room -= 1
        for option, p in options[:max(1, min(5, room - 1))]:
            mark = ">" if option == chosen or (q == "where" and option == (row or {}).get("where")) else " "
            draw.text((mx0 + 18, yy), mark, font=fonts.small, fill=GREEN)
            keys = ((row or {}).get("planned") or {}).get(option) if not q or q == "action" else None
            at = ((row or {}).get("coords") or {}).get(option) if not q or q == "action" else None
            if at:  # where on the map the option is: its tile, in place of the buttons (2026-10-03)
                keys = f"({at[0]},{at[1]})"
            if keys:  # the buttons in a column of their own, short ("A ▸ 기술 2번째 A" -> "A ▸2 A")
                short = re.sub(r"기술 (\d)번째", r"\1", keys).replace("번째 포켓몬", "").replace("가방에서 고른다", "가방")
                if LANG == "en":
                    short = english.keys(short)
                draw.text((mx0 + 34, yy), fit(draw, short, fonts.small, kw), font=fonts.small, fill=YELLOW if mark == ">" else DIM)
            draw.text((mx0 + ox, yy), fit(draw, tr(option), fonts.small, ow), font=fonts.small,
                      fill=TEXT if mark == ">" else DIM)
            bar(draw, mx0 + bx, yy + 6, bw, 12, p, GREEN if mark == ">" else (70, 76, 90))
            draw.text((mx0 + 374, yy), f"{100 * p:3.0f}%", font=fonts.small, fill=TEXT if mark == ">" else DIM)
            yy += 26
            room -= 1
    # the log
    lx0, lx1 = 1316, W - 24
    box(draw, lx0, 48, lx1, H - 24, L("Bobcat의 선택", "Bobcat's choices"), fonts, PURPLE, L("Bobcat's choices", ""))
    head = L(f"판단 {totals['n']:,}번 · 입력 토큰 {totals['tokens'] / 1e6:.1f}M · 걸은 출구 {totals['walked']:,}",
             f"{totals['n']:,} decisions · {totals['tokens'] / 1e6:.1f}M input tokens · {totals['walked']:,} exits walked")
    draw.text((lx0 + 18, 70), fit(draw, head, fonts.small, lx1 - lx0 - 36), font=fonts.small, fill=DIM)
    yy = 102
    width = lx1 - lx0 - 36
    chip_w = 150 if LANG != "en" else 116  # (English: more room for the line)
    for line in log_lines(rows, (H - 24 - 102 - 10) // 24):
        t, mark, chip, color, share, text = line
        x = lx0 + 18
        draw.text((x, yy), t, font=fonts.small, fill=DIM)
        x += 84
        draw.text((x, yy), mark, font=fonts.small, fill=PURPLE if mark == "◆" else DIM)
        x += 20
        if chip:
            draw.text((x, yy), fit(draw, chip, fonts.small, chip_w), font=fonts.small, fill=color)
            x += chip_w + 6
            bar(draw, x, yy + 6, 50, 10, share, PURPLE)
            draw.text((x + 56, yy), f"{100 * share:3.0f}%", font=fonts.small, fill=TEXT)
            x += 116
        draw.text((x, yy), fit(draw, text, fonts.small, lx0 + 18 + width - x), font=fonts.small,
                  fill=TEXT if mark == "◆" else DIM)
        yy += 24
    return img


def log_lines(rows: list[dict], n: int) -> list[tuple]:
    """The last `n` lines of the log, newest first: each Bobcat answer, the dialog read before it,
    and the exits the harness took on the way to a destination."""
    out: list[tuple] = []
    for row in reversed(rows):
        t = row.get("_clock", "")
        if row.get("kind") == "journey":
            keys = row.get("_pressed") or ""
            out.append((t, "·", "", DIM, 0.0, L(f"{keys}  걸어간다: {row.get('chosen', '')}",
                                                 f"{keys}  walking on: {tr(row.get('chosen', ''))}").strip()))
        else:
            ko = KIND.get(row.get("kind", ""), (row.get("kind", ""),))[0]
            p = row.get("p")
            if p is None and isinstance(row.get("probs"), dict):
                where = (row["probs"].get("where") or {}) if isinstance(row["probs"].get("where"), dict) else {}
                p = where.get(row.get("where") or "", None)
            runner = ""
            options = top_options(row)
            if options:
                ranked = options[-1][1]
                second = [(o, q) for o, q in ranked if o != row.get("chosen")]
                if second:
                    runner = L(f" (다음: {second[0][0][:10]} {100 * second[0][1]:.0f}%)",
                               f" (next: {tr(second[0][0])[:16]} {100 * second[0][1]:.0f}%)")
            keys = row.get("_pressed") or (row.get("planned") or {}).get(row.get("chosen"), "") or "A"
            if LANG == "en":
                keys = english.keys(keys)
            out.append((t, "◆", keys, CHIP.get(row.get("kind", ""), BLUE), float(p or 0.0),
                        f"{tr(row.get('chosen', ''))}{runner}"))
        for page in reversed(row.get("pages") or []):  # the game's own dialog, never translated
            out.append(("", "·", "", DIM, 0.0, L(page, f"game: {page}")))
        if len(out) >= n:
            break
    return out[:n]


def segment_cuts(runs: list[Path]) -> list[int]:
    """For a run continued from saves (run dirs in order), the frame each part ends at: where
    the next part's CONTINUES.txt says it picked up (the old part may have recorded on a while)."""
    import re as _re

    cuts = []
    for nxt in runs[1:]:
        text = (nxt / "CONTINUES.txt").read_text() if (nxt / "CONTINUES.txt").exists() else ""
        m = _re.search(r"frame (\d+)", text)
        cuts.append(int(m.group(1)) if m else 1 << 60)
    return cuts + [1 << 60]


def load_rows(paths, cuts=None) -> list[dict]:
    """The rows of one run, or of the parts of a continued run (each part's rows up to its cut).
    The clock is game time (frames), so the parts line up."""
    paths = [paths] if isinstance(paths, Path) else list(paths)
    cuts = cuts or [1 << 60] * len(paths)
    rows = []
    for path, cut in zip(paths, cuts, strict=True):
        part = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows += [r for r in part if (r.get("frames") or 0) <= cut]
    n = tokens = walked = 0
    for r in rows:
        if r.get("kind") == "journey":
            walked += 1
        else:
            n += 1
        tokens += r.get("tokens") or 0
        r["_n"], r["_tokens"], r["_walked"] = n, tokens, walked
        s = int((r.get("frames") or 0) / GB_FPS)
        r["_clock"] = f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    for here, after in zip(rows, rows[1:], strict=False):  # the buttons that carried an answer out are
        here["_pressed"] = after.get("keys_before") or ""  # logged with the next row
    return [r for r in rows if r.get("frames") is not None]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="a run dir; repeat for the parts of a run continued from saves, in order")
    parser.add_argument("--font-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--from-decision", type=int, default=0)
    parser.add_argument("--to-decision", type=int, default=0)
    parser.add_argument("--from-frame", type=int, default=0, help="a clip: game frames from here (a highlight)")
    parser.add_argument("--to-frame", type=int, default=0)
    parser.add_argument("--slice", default="", help="K/N: only the K-th (1-based) of N equal parts of the frames, "
                        "to render a long video in parallel and join the parts with ffmpeg's concat")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--crf", type=int, default=22)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--still", type=Path, help="write the first frame as a PNG and stop")
    parser.add_argument("--lang", choices=("ko", "en"), default="ko",
                        help="the dashboard's language: ko (as logged) or en (English labels, places, names and "
                        "options; the request and the game's dialog stay Korean)")
    parser.add_argument("--rom", default=os.environ.get("POKEMON_ROM", ""),
                        help="--lang en: the Korean ROM, for its own names of items, species and moves")
    args = parser.parse_args(argv)
    global LANG
    LANG = args.lang
    fonts = Fonts(args.font_dir)
    cuts = segment_cuts(args.run)
    rows = load_rows([r / "decisions.jsonl" for r in args.run], cuts)
    if LANG == "en":
        english.learn_rows(rows)
        if args.rom:
            english.load_rom(args.rom)
    keys = [r["frames"] for r in rows]
    frames, start = [], 0
    for run, cut in zip(args.run, cuts, strict=True):  # each part's frames from where the last left off
        part = [f for f in run.glob("frames/*.png") if start < int(f.stem) <= cut]
        frames += sorted(part, key=lambda p: int(p.stem))
        start = int(frames[-1].stem) if frames else start
    by_n = {r["_n"]: r["frames"] for r in rows if r.get("kind") != "journey"}
    if args.from_decision:
        frames = [f for f in frames if int(f.stem) >= by_n.get(args.from_decision, 0)]
    if args.to_decision:
        frames = [f for f in frames if int(f.stem) <= by_n.get(args.to_decision, 1 << 60)]
    if args.from_frame:
        frames = [f for f in frames if int(f.stem) >= args.from_frame]
    if args.to_frame:
        frames = [f for f in frames if int(f.stem) <= args.to_frame]
    frames = frames[::args.every]
    if args.slice:
        k, n = (int(x) for x in args.slice.split("/"))
        size = -(-len(frames) // n)
        frames = frames[(k - 1) * size:k * size]
    if args.limit:
        frames = frames[:args.limit]
    ffmpeg = None
    if not args.still:
        ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-preset", args.preset, "-crf", str(args.crf),
                                   "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    cache: dict = {}
    for path in frames:
        frame = int(path.stem)
        i = bisect.bisect_right(keys, frame) - 1
        row = rows[i] if i >= 0 else None
        key = (i, frame // int(GB_FPS * 60))
        if key not in cache:
            cache.clear()
            totals = {"n": row["_n"] if row else 0, "tokens": row["_tokens"] if row else 0,
                      "walked": row["_walked"] if row else 0}
            cache[key] = panels(row, rows[:i + 1], fonts, frame, totals)
        canvas = cache[key].copy()
        screen = Image.open(path).convert("RGB").resize((800, 720), Image.NEAREST)
        canvas.paste(screen, (28, 64))
        if args.still:
            canvas.save(args.still)
            return
        ffmpeg.stdin.write(canvas.tobytes())
    if ffmpeg:
        ffmpeg.stdin.close()
        ffmpeg.wait()


if __name__ == "__main__":
    main()

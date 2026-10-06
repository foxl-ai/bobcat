"""The demo video: the recorded game screen with Bobcat's decision beside it.

Every recorded frame (one per game second, `run.py --record`) is shown with the latest
decision logged before it: what was asked, the options Bobcat rated highest with their
probabilities, what was done, and the running decision and input-token counts. Nothing is added that
the log does not hold.

    python -m demos.pokemon.video --run artifacts/demos/pokemon/final14-... --font NotoSansKR.ttf \
        --out pokemon.mp4 [--every 2] [--fps 30] [--from-decision A --to-decision B] [--chapters ch.txt]

A game continued from a saved game at a later commit is given as several runs in order, each
as `DIR:N` when only its first N decisions belong to the game (the next part started from
its save at decision N).
"""

from __future__ import annotations

import argparse
import bisect
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
KIND = {"overworld": "어디로 가서 무엇을 할까", "battle": "싸움: 무엇을 할까", "step": "공략집의 이 단계를 끝냈나",
        "yes_no": "예 / 아니오", "menu": "메뉴", "list": "목록", "teach": "누구에게 가르칠까",
        "party": "누구를 내보낼까", "learn": "어떤 기술을 잊을까", "goal": "어디로 가라는 말인가",
        "shop": "무엇을 살까", "catch": "잡을까", "deposit": "누구를 PC에 맡길까", "toss": "무엇을 버릴까",
        "learn_move": "기술을 배울까", "teach_now": "지금 비전머신을 가르칠까"}
KIND_EN = {"overworld": "where to go, what to do", "battle": "battle turn", "step": "is this guide step done?",
           "yes_no": "yes or no", "menu": "menu", "list": "list", "teach": "who learns it", "party": "who to send out",
           "learn": "which move to forget", "goal": "where the game says to go", "shop": "what to buy",
           "catch": "catch it?", "deposit": "who goes to the PC", "toss": "what to throw away",
           "learn_move": "learn the move?", "teach_now": "teach the HM now?"}


GB_FPS = 59.7275  # frames per second of the Game Boy screen


# who picked the action carried out, when it was not simply Bobcat's top one (ledger.py counts these)
DECIDED = {
    "bobcat_destination": ("가려는 곳에 맞는 행동 중 Bobcat의 1위", "Bobcat's top action for where it chose to go"),
    "rule_repeated_action": ("고정 규칙: 50번 중 4번 한 행동은 쉰다", "loop rule: an action 4 times in 50 rests"),
    "rule_repeat_person_or_sign": ("고정 규칙: 같은 말만 하는 사람은 쉰다", "loop rule: someone repeating themselves"),
    "rule_blocked_exit": ("고정 규칙: 두 번 실패한 출구는 쉰다", "loop rule: an exit that failed twice"),
    "rule_all_set_aside_least_used": ("고정 규칙: 모두 쉬는 중, 가장 적게 쓴 것", "loop rule: all set aside, least used"),
    "rule_no_action_serves_destination": ("고정 규칙: 가려는 곳에 맞는 행동이 없음", "loop rule: nothing serves the destination"),
}


def load_decisions(path: Path, limit: int = 0) -> list[dict]:
    rows, tokens = [], 0
    for line in path.read_text().splitlines()[:limit or None]:
        d = json.loads(line)
        tokens += d.get("tokens") or 0
        d["cum_tokens"] = tokens
        d["n"] = len(rows) + 1
        rows.append(d)
    return [d for d in rows if d.get("frames") is not None]


def wrap(draw, text: str, font, width: int) -> list[str]:
    """Lines that fit `width`, broken at spaces (a word longer than a line is broken anywhere)."""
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
    return lines + ([line] if line else [])


def panel(d: dict | None, place: str, fonts, badges: int | None = None, frame: int = 0) -> Image.Image:
    big, mid, small = fonts
    img = Image.new("RGB", (W - 680, H), (18, 20, 24))
    draw = ImageDraw.Draw(img)
    x, y, width = 24, 24, W - 680 - 48
    draw.text((x, y), "Bobcat의 판단", font=big, fill=(255, 200, 80))
    draw.text((x + 250, y + 10), "Bobcat's decision", font=small, fill=(150, 130, 90))
    seconds = int(frame / GB_FPS)
    status = f"게임 시간 {seconds // 3600}:{seconds % 3600 // 60:02d}"
    if badges is not None:
        status = f"배지 {badges}/8  ·  " + status
    draw.text((x, y + 44), status, font=small, fill=(150, 160, 175))
    english = f"game time {seconds // 3600}:{seconds % 3600 // 60:02d}"
    if badges is not None:
        english = f"badges {badges}/8  ·  " + english
    draw.text((x, y + 72), english, font=small, fill=(110, 118, 130))
    y += 110
    if d is None:
        draw.text((x, y), "게임 시작", font=mid, fill=(220, 220, 220))
        return img
    draw.text((x, y), f"#{d['n']:,}  {KIND.get(d['kind'], d['kind'])}", font=mid, fill=(200, 210, 230))
    y += 34
    if d["kind"] in KIND_EN:
        draw.text((x, y), KIND_EN[d["kind"]], font=small, fill=(110, 118, 130))
        y += 30
    if place:
        draw.text((x, y), place, font=small, fill=(150, 160, 175))
        y += 30
    if d["kind"] == "overworld" and d.get("where"):
        for line in wrap(draw, f"가려는 곳: {d['where']}", small, width)[:2]:
            draw.text((x, y), line, font=small, fill=(160, 220, 160))
            y += 28
    y += 8
    top = d.get("top3") or []
    if top:
        for p, option in top[:3]:
            draw.rectangle([x, y + 4, x + int(width * p), y + 30], fill=(60, 90, 140))
            draw.text((x + 8, y + 2), f"{p:.2f}  {option}"[:40], font=small, fill=(240, 240, 240))
            y += 40
    elif d.get("p") is not None:
        draw.text((x, y), f"{d.get('chosen', '')}  (p={d['p']:.2f})", font=small, fill=(240, 240, 240))
        y += 40
    y += 6
    for line in wrap(draw, f"→ {d.get('chosen', '')}", mid, width)[:3]:
        draw.text((x, y), line, font=mid, fill=(255, 255, 255))
        y += 36
    note = DECIDED.get(d.get("decided") or "")
    if note:
        for line, color in zip(note, ((200, 140, 120), (140, 105, 95)), strict=True):
            draw.text((x, y + 4), line, font=small, fill=color)
            y += 28
    tokens = d["cum_tokens"]
    draw.text((x, H - 76), f"판단 {d['n']:,}번  ·  입력 토큰 {tokens:,}", font=small, fill=(180, 180, 180))
    draw.text((x, H - 48), f"decision {d['n']:,}  ·  {tokens:,} input tokens", font=small, fill=(110, 118, 130))
    return img


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, nargs="+",
                        help="run directories with frames/ and decisions.jsonl, as DIR or DIR:N; a run continued "
                             "from a saved game (--resume) follows the one it continued")
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1, help="use every Nth recorded frame")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0, help="stop after this many output frames")
    parser.add_argument("--rom", type=Path, default=None, help="for place names")
    parser.add_argument("--ledger", type=Path, help="ledger.json with badge_timeline, for the badge count")
    parser.add_argument("--title", nargs="*", default=[], help="lines of a title card shown first (3 s)")
    parser.add_argument("--from-decision", type=int, default=0, help="start at this decision's frame")
    parser.add_argument("--to-decision", type=int, default=0, help="end at this decision's frame")
    parser.add_argument("--crf", type=int, default=20, help="x264 quality (higher is smaller)")
    parser.add_argument("--preset", default="medium", help="x264 preset")
    parser.add_argument("--title-seconds", type=float, default=3.0)
    parser.add_argument("--chapters", type=Path, help="write YouTube chapters (badges, Elite Four, Hall of Fame) here")
    args = parser.parse_args(argv)
    timeline = json.loads(args.ledger.read_text()).get("badge_timeline", []) if args.ledger else None
    decisions, frames = [], []
    for spec in args.run:
        path, _, limit = spec.partition(":")
        run = Path(path)
        part = load_decisions(run / "decisions.jsonl", int(limit or 0))
        if decisions:  # numbering and token counts go on from the run it continued
            for d in part:
                d["n"] += decisions[-1]["n"]
                d["cum_tokens"] += decisions[-1]["cum_tokens"]
        decisions += part
        frames += sorted(run.glob("frames/*.png"))
    keys = [d["frames"] for d in decisions]
    by_n = {d["n"]: d["frames"] for d in decisions}
    frames = sorted(frames, key=lambda p: int(p.stem))
    if args.from_decision:
        frames = [f for f in frames if int(f.stem) >= by_n[args.from_decision]]
    if args.to_decision:
        frames = [f for f in frames if int(f.stem) <= by_n[args.to_decision]]
    frames = frames[::args.every]
    if args.limit:
        frames = frames[:args.limit]
    if args.chapters:
        stems = [int(f.stem) for f in frames]
        marks = [(0, "Start (new game)")]
        ledger = json.loads(args.ledger.read_text()) if args.ledger else {}
        for t in timeline or []:
            marks.append((t["by_decision"], f"Badge {t['badges']}"))
        for m in ledger.get("milestones", []):
            marks.append((m["by_decision"], m["name"]))
        lines = []
        for n, name in sorted(marks):
            at = (bisect.bisect_left(stems, by_n.get(n, 0)) + (round(args.title_seconds * args.fps) if args.title else 0)) // args.fps
            lines.append(f"{at // 3600}:{at % 3600 // 60:02d}:{at % 60:02d} {name}")
        args.chapters.write_text("\n".join(lines) + "\n")
    fonts = tuple(ImageFont.truetype(str(args.font), size) for size in (34, 26, 21))
    label = None
    if args.rom:
        from demos.pokemon.labels import place_label

        def label(m):
            return place_label(str(args.rom), *m)
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-preset", args.preset, "-crf", str(args.crf), "-movflags", "+faststart", str(args.out)],
                              stdin=subprocess.PIPE)
    if args.title:
        card = Image.new("RGB", (W, H), (18, 20, 24))
        draw = ImageDraw.Draw(card)
        y = 160
        for n, text in enumerate(args.title):
            font = fonts[0] if n == 0 else fonts[1]
            for line in wrap(draw, text, font, W - 160):
                draw.text((80, y), line, font=font, fill=(255, 200, 80) if n == 0 else (225, 225, 225))
                y += 50 if n == 0 else 40
            y += 18
        for _ in range(round(args.title_seconds * args.fps)):
            ffmpeg.stdin.write(card.tobytes())
    cache: dict = {}
    for path in frames:
        frame = int(path.stem)
        i = bisect.bisect_right(keys, frame) - 1
        d = decisions[i] if i >= 0 else None
        place = label(tuple(d["map"])) if (label and d and d.get("map")) else ""
        badges = None
        if timeline is not None:
            n = d["n"] if d else 0
            badges = max([t["badges"] for t in timeline if t["by_decision"] <= n] or [0])
        key = (i, place, badges, frame // 60 // 60)  # the clock moves by the minute
        if key not in cache:
            cache.clear()
            cache[key] = panel(d, place, fonts, badges, frame)
        canvas = Image.new("RGB", (W, H), (0, 0, 0))
        screen = Image.open(path).convert("RGB").resize((640, 576), Image.NEAREST)
        canvas.paste(screen, (20, (H - 576) // 2))
        canvas.paste(cache[key], (680, 0))
        ffmpeg.stdin.write(canvas.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()


if __name__ == "__main__":
    main()

"""The state as terminal panels: the text Bobcat reads is laid out the way the video shows it.

Every state the harness builds is a list of "[label] content" lines (agent.py). `panels`
turns them into titled panels, in a fixed order, with the facts written the way a status
screen shows them: badges as circles, HP as a bar beside the numbers, one line per party
member, one line per page of dialog. `render` gives the text sent to Bobcat; the video
(video_tui.py) draws the same panels in boxes, so what is on screen is what Bobcat read.
"""

from __future__ import annotations

import re

TRAINER = "골드"  # the game's preset name, chosen by the fixed intro script
RULE = "━━"
ORDER = ["here", "트레이너", "지금 할 일", "가려는 곳", "목표", "안 된 것", "전투", "파티", "가방", "받거나 이긴 것",
         "최근 대화", "전투 기록", "대화에서 들은 곳", "최근 행동", "질문", "메뉴", "목록", "안내"]


def badge_dots(n: int, total: int = 16) -> str:
    """Johto's eight and Kanto's eight (the run's goal is all sixteen)."""
    n = max(0, min(n, total))
    return "●" * n + "○" * (total - n) + f" {n}/{total}"


def hp_cells(hp: int, max_hp: int, width: int = 8) -> str:
    """The HP bar as cells: never empty while the Pokémon stands, empty when it has fainted."""
    if hp <= 0 or max_hp <= 0:
        return "░" * width
    filled = max(1, min(width, round(width * hp / max_hp)))
    return "█" * filled + "░" * (width - filled)


MON = re.compile(r"^(?P<name>.+?) Lv(?P<lv>\d+) HP (?P<hp>\d+)/(?P<max>\d+)(?P<rest>.*)$")


def mon_lines(text: str, index: int | None = None) -> list[str]:
    """One party member (agent.mon_line): name, level and the HP bar; its moves on a second line."""
    text = text.strip()
    moves = ""
    if " 기술: " in text:
        text, moves = text.split(" 기술: ", 1)
    m = MON.match(text)
    head = f"{index}. " if index is not None else ""
    if not m:
        return [head + text] + ([f"   기술 {moves}"] if moves else [])
    rest = m["rest"]
    rest = re.sub(r" \(HP 바 (빨간|노란)색\)", "", rest)  # the bar says it
    line = f"{head}{m['name']} Lv{m['lv']} HP {hp_cells(int(m['hp']), int(m['max']))} {m['hp']}/{m['max']}{rest}"
    out = [line]
    if moves:
        out.append("   기술 " + " · ".join(x.replace(" PP ", " ") for x in moves.split(", ")))
    return out


def split_list(content: str, sep: str = " / ") -> list[str]:
    return [x for x in (p.strip() for p in content.split(sep)) if x]


def panels(state: str, x: int | None = None, y: int | None = None) -> list[tuple[str, list[str]]]:
    """The "[label] content" lines of a state as (title, lines) panels, in ORDER. The first
    panel ("here") has the place and the player's tile as its title and no lines."""
    found: dict[str, list[str]] = {}
    titles: dict[str, str] = {}
    current = None

    def add(key: str, lines: list[str], title: str | None = None) -> None:
        nonlocal current
        found.setdefault(key, []).extend(lines)
        titles.setdefault(key, title or key)
        current = key

    for raw in state.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        m = re.match(r"^\[(?P<label>[^\]]+)\] ?(?P<content>.*)$", line)
        if not m:  # a line that goes on the panel above ("내 포켓몬: ..." under "[전투]")
            if current is not None:
                found[current].append(line)
            continue
        label, content = m["label"], m["content"]
        if label == "지금":
            parts = [p.strip() for p in content.split(", ")]
            place = parts[0]
            money = next((p for p in parts if p.startswith("돈 ")), None)
            badges = next((p for p in parts if p.startswith("배지 ")), None)
            where = place + (f" · ({x}, {y})" if x is not None and y is not None else "")
            add("here", [], where)
            facts = [TRAINER]
            if money:
                facts.append(money)
            if badges:
                n = int(re.sub(r"\D", "", badges) or 0)
                facts.append("배지 " + badge_dots(n))
            add("트레이너", [" · ".join(facts)])
        elif label == "내 포켓몬":
            members = split_list(content)
            lines: list[str] = []
            for i, member in enumerate(members, 1):
                lines += mon_lines(member, i)
            add("파티", lines or ["없음"])
        elif label.startswith("지금 할 일"):
            sub = label.split(":", 1)[1].strip() if ":" in label else ""
            add("지금 할 일", [content], "지금 할 일" + (f" · {sub}" if sub else ""))
        elif label in ("가방의 중요한 도구", "볼 포켓"):
            add("가방", [("중요한 도구: " if label.startswith("가방") else "볼: ") + content], "가방")
        elif label == "지금까지 받거나 주거나 이긴 것":
            add("받거나 이긴 것", split_list(content))
        elif label in ("최근 대화", "전투 기록"):
            add(label, ["· " + p for p in split_list(content)])
        elif label == "안 된 것":
            add(label, ["✗ " + p for p in split_list(content)])
        elif label == "최근 행동":
            add(label, split_list(content, " → "))
        elif label == "전투":
            add("전투", [content])
        elif label == "돈" and "트레이너" in found:
            continue  # already on the trainer's line
        elif label == "안내":
            add("안내", [content] if content else [])
        else:
            add(label, [content] if content else [])
    keys = sorted(found, key=lambda k: (ORDER.index(k) if k in ORDER else len(ORDER), list(found).index(k)))
    return [(titles[k], found[k]) for k in keys]


def render(blocks: list[tuple[str, list[str]]]) -> str:
    out = []
    for title, lines in blocks:
        out.append(f"{RULE} {title} {RULE}")
        out.extend(lines)
    return "\n".join(out)


def tui(state: str, x: int | None = None, y: int | None = None) -> str:
    return render(panels(state, x, y))


ARROW = {"up": "↑", "down": "↓", "left": "←", "right": "→", "a": "A", "b": "B", "start": "START", "select": "SELECT"}


def keys_text(buttons: list[str], limit: int = 12) -> str:
    """Buttons as a player would read them: runs counted ("→5 ↑3 A"), long sequences cut."""
    runs: list[list] = []
    for b in buttons:
        k = ARROW.get(b, b)
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1])
    parts = [k + (str(n) if n > 1 else "") for k, n in runs]
    return " ".join(parts[:limit]) + (" …" if len(parts) > limit else "")

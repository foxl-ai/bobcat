"""Bobcat plays Korean Pokémon Gold: every choice is one typed question to the model.

The loop reads the game, and whenever the player has a choice it builds a Korean state and a
list of concrete options, asks the policy, and carries the chosen option out:

  overworld  - leave by an exit (named by where it leads), talk to someone, read a sign,
               walk in tall grass to meet wild Pokémon
  battle     - one of the active Pokémon's moves, switching to another party member, a
               healing item, a Poké Ball, running from a wild Pokémon
  prompts    - a yes/no question in dialog (a Noul), other menus by their options

The state carries the fixed guide (written once before the run), the party with names in
Korean and English, the place, the last dialog pages and the last actions. It never carries
type charts, effectiveness numbers or a route: those are for the model to know or to read
from the game's own dialog. Fixed rules that are not decisions: the intro script, never
nicknaming, and default answers to setup questions before the first decision.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from demos.pokemon import battle as B
from demos.pokemon import ram
from demos.pokemon.control import advance
from demos.pokemon.screen import menus, read_line, text_box
from demos.pokemon.labels import move_en, person_label, place_label, species_en
from demos.pokemon.nav import DIRECTIONS, face, leave_by, reachable, step, walk_to
from demos.pokemon.text import species_name
from demos.pokemon.world import FLOOR_CODES, GRASS_CODES, big_sprites, read_map

# what the item does, as its in-game description says (no advice)
HEAL_ITEMS = {"상처약": "HP를 20 회복", "좋은 상처약": "HP를 50 회복", "고급 상처약": "HP를 200 회복",
              "풀 회복약": "HP를 모두 회복", "회복약": "HP와 상태를 모두 회복", "맛있는 물": "HP를 50 회복",
              "미네랄 사이다": "HP를 60 회복", "후르츠 밀크": "HP를 80 회복", "모모오 밀크": "HP를 100 회복",
              "나무열매": "HP를 10 회복"}
REVIVES = {"기력의 조각": "기절한 포켓몬을 HP 절반으로 되살린다", "기력의 덩어리": "기절한 포켓몬을 HP 전부로 되살린다"}


def hp_bar(hp: int, max_hp: int) -> str:
    """The HP bar colour the game shows (green, yellow under 1/2, red under 1/5)."""
    if hp == 0:
        return " (기절)"
    if hp * 5 < max_hp:
        return " (HP 바 빨간색)"
    if hp * 2 < max_hp:
        return " (HP 바 노란색)"
    return ""


API_USD_PER_MTOK = 0.042  # TypeSafe's published input price, used as the API-price yardstick
# steps whose end the game keeps in an event flag (index in pokegold's constants/event_flags.asm,
# which match this ROM's: Elm's lab balls 1600-1602): the words of the step, the flag
STEP_FLAGS = [(("담청등대 꼭대기(6층)에 올라가 규리와 이야기한다",), 55),  # EVENT_JASMINE_EXPLAINED_AMPHYS_SICKNESS
              # (final461 had the step judged done without it; the pharmacist then only sold medicine)
              (("황토마을 기념품 가게에서 목호를 만나면",), 738),  # EVENT_UNCOVERED_STAIRCASE_IN_MAHOGANY_MART
              # (e9's final920 had the step judged done by the Noul, never went down, and wandered 2,000)
              (("목호(망토를 두른 사람)를 찾아 말을 걸고",), 96),  # EVENT_DECIDED_TO_HELP_LANCE (c919b looked
              # for him at the lake 400 decisions, met and followed to Mahogany long before)
              (("잠만보", "디그다의 굴에 들어간다"), 1872),  # EVENT_FOUGHT_SNORLAX
              (("그린과 이야기해야",), 1909),  # EVENT_BLUE_IN_CINNABAR: set when he leaves Cinnabar
              (("오박사에게", "은빛 산으로 가는 길"), 1871),  # EVENT_OPENED_MT_SILVER
              # (the Master Ball, flag 124, is not required: only Ho-Oh after Red wants it)
              (("칠색조에게 말을 건다",), 791),  # EVENT_FOUGHT_HO_OH
              (("발전소 소장에게 기계부품을 준다",), 201),  # EVENT_RETURNED_MACHINE_PART
              (("지하 1층을 막던 선원이 비킨다",), 51),  # EVENT_FAST_SHIP_LAZY_SAILOR (op8n18's step turned on
              # another cabin's win and the B1F sailor still stood in the way, 480 decisions)
              (("손녀가 할아버지에게 돌아가고",), 50)]  # EVENT_FAST_SHIP_FOUND_GIRL
# an item a step hands over, and the flag the game sets when it is: the bag held it only between the
# pickup and the handing over, and no look at the step fell in between (op8n04w and op8n13w gave the
# Power Plant its part and stood at the step 300 decisions, the part never seen in the bag)
GIVEN_FLAGS = {"기계부품": 201}
BALL_NOTES = {"마스터볼": "반드시 잡힌다. 하나뿐이다", "하이퍼볼": "수퍼볼보다 잘 잡힌다",
              "수퍼볼": "몬스터볼보다 잘 잡힌다", "몬스터볼": "상대를 잡는다"}  # what the bag says of each
# what a menu line does, as the game's own help text or the manual says it (final544 had no balls
# and declined 사러 오다 for 40 minutes; the PC loops chose the item storage over and over)
MENU_NOTES = {"사러 오다": "점원에게서 물건(몬스터볼, 상처약 등)을 산다", "팔러 오다": "가방의 도구를 점원에게 판다",
              "아무것도 아닙니다": "아무것도 사거나 팔지 않고 끝낸다",
              "이수재의 컴퓨터": "포켓몬을 상자에 맡기거나 상자에서 데려온다", "골드의 컴퓨터": "가방의 도구를 맡기거나 맡긴 도구를 꺼낸다",
              "오박사의 컴퓨터": "포켓몬 도감 평가를 듣는다", "스위치를 끄다": "컴퓨터를 끄고 끝낸다",
              "도구를 꺼내다": "컴퓨터에 맡긴 도구를 가방으로 꺼낸다", "도구를 맡기다": "가방의 도구를 컴퓨터에 맡긴다",
              "도구를 버리다": "컴퓨터에 맡긴 도구를 버린다", "접속을 끊다": "도구 상자를 닫는다"}
PC_MENU_LINES = {"이수재의 컴퓨터", "골드의 컴퓨터", "오박사의 컴퓨터", "포켓몬을 맡기다", "포켓몬을 데려오다",
                 "박스를 바꾸다", "도구를 꺼내다", "도구를 맡기다", "메일박스", "접속을 끊다"}
RADIO_FLUTE = 78  # the tuning knob at 20.0 MHz: the Poké Flute in Kanto (pokegold engine/pokegear/pokegear.asm)
FLY = 19  # the move Fly; usable outside battle with the Storm Badge (Johto badge bit 4, Chuck's)
FLY_TOWNS = ("연두마을", "무궁시티", "도라지시티", "고동마을", "금빛시티", "인주시티", "담청시티", "진청시티",
             "황토마을", "검은먹시티", "석영고원", "태초마을", "상록시티", "회색시티", "블루시티", "갈색시티",
             "보라타운", "노랑시티", "무지개시티", "연분홍시티", "홍련섬")  # the fly map's places
KANTO_FLY = set(FLY_TOWNS[11:]) | {"석영고원"}  # the fly map lists only the region the player is in
JOHTO_FLY = set(FLY_TOWNS[:11])  # (and the Indigo Plateau in both; tested on c561d's Route 28 save)
LEVEL_STEP = r"레벨이 가장 높은 (하나|둘|셋|넷|다섯|여섯)[이가] (?:모두 )?레벨 (\d+) 이상"  # a training step: levels decide it
PARTY_STEP = r"파티의 포켓몬이 (넷|다섯|여섯) 마리 이상"  # a step to grow the party: its size decides it
MEDS_STEP = r"가방에 (.+?)[이가] 합쳐 (\d+)개 이상"  # a step to stock medicine: the bag's count decides it
COUNT_WORDS = {"하나": 1, "둘": 2, "셋": 3, "넷": 4, "다섯": 5, "여섯": 6}
STEP_LAPSE = 1200  # decisions on an optional step (a catch, stocking balls) before the guide goes on without it
CATCH_LAPSE = int(__import__("os").environ.get("POKEMON_CATCH_LAPSE", str(STEP_LAPSE)))  # a catch step's (not an
# HM learner's: those never lapse); round 3 arm r3catch300 (opt15 threw 34 balls at Mareep over 1,086 decisions)
QUICK_LAPSE = int(__import__("os").environ.get("POKEMON_BALL_LAPSE", "300"))  # a ball step's: e8's at Mahogany took 430-530 decisions with the Gyarados caught or no money
OVERRIDE_FROM = int(__import__("os").environ.get("POKEMON_OVERRIDE_FROM", "6"))  # the chapter from which Bobcat's top action at 0.5+ outranks its destination: it fixed the
# hideout and Clair (chapters 6-7); before it e8 (without) ran chapters 1-2 faster than e9 (with: Azalea's mart
# entered 100-180 times at 0.5+), so the early chapters keep e8's destination-first rule (chimera, 2026-10-04)
TRAIN_LAPSE = int(__import__("os").environ.get("POKEMON_TRAIN_LAPSE", "300"))  # a training step's: e8's Chuck training took a median 552 decisions (2.6 game hours), up to
# 5.75 h at 1,200; e9's at 300 left Chuck unbeaten in 3 of 10 games after 2,000 decisions (chimera, 2026-10-04)
# (the POKEMON_* environment settings are for the ablation arms of 2026-10-04; round 2 took 300: the arm at
# two-at-26/300 reached Chuck's badge in a median 3.2 game hours from the same saves, the chimera's 28/600 in 7.0)
DONE_AT = 0.8  # a walkthrough step counts as done at this Noul (misses 0.55-0.79, the 0.79 one at a chapter start, which no longer asks)
OBJECT_LABELS = {"몬스터볼", "포켓몬 도감", "종이", "깰 수 있는 바위", "밀 수 있는 바위", "나무열매 나무",
                 "이상한 나무", "트로피", "게임기", "인형", "큰 인형"}
# fixed service lines that repeat on every visit (Pokémon Center, shops, PC); not story
ROUTINE_PHRASES = ("포켓몬 센터입니다", "체력을 회복합니다", "맡아놓겠습니다", "기다리셨습니다",
                   "건강해졌습니다", "방문하시길", "어서 오세요", "어서오세요", "또 오세요",
                   "무엇을 도와", "PC에 접속", "을(를) 켰다")
SIDE_KR = {"north": "북쪽", "south": "남쪽", "west": "서쪽", "east": "동쪽"}
SIDE_WORD = {"up": "위", "down": "아래", "left": "왼", "right": "오른"}
DIR_OF = {"north": "up", "south": "down", "west": "left", "east": "right"}


CARRIED = "(앞 장에서 못 한 단계) "
# experiment (owner's idea, 2026-09-30): the state also says what the last two actions led to
OUTCOMES = bool(__import__("os").environ.get("POKEMON_OUTCOMES"))
ASCII_MAP = bool(__import__("os").environ.get("POKEMON_ASCII_MAP"))  # experiment: the map as characters
# a destination on another map is walked to without asking again (POKEMON_JOURNEY=1 turns it on; off
# since 2026-10-03, the owner: where to go is Bobcat's at every map, not the harness's)
JOURNEY = __import__("os").environ.get("POKEMON_JOURNEY", "0") != "0"
# the overworld's places to go are on the screen only (POKEMON_SCREEN=0: anywhere on the map). The
# owner, 2026-10-03: options may be given, but within the screen; walking further is Bobcat's choice
# of a tile at the screen's edge, one screen at a time
SCREEN = __import__("os").environ.get("POKEMON_SCREEN", "0") != "0"  # (off: screen-only test games
# scrb1-6 and scrc1-6 stood 560 decisions on Route 29; the owner chose the middle ground, 2026-10-03:
# the map's exits and doors are options with their tiles, and Bobcat chooses again at every map)
# who goes first is asked in a Pokémon Center when the lead is far above the rest (POKEMON_LEAD=0: off)
LEAD = __import__("os").environ.get("POKEMON_LEAD", "1") != "0"
LEAD_GAP = 8  # levels between the lead and the next strongest that make the question come up


def leader_step(text: str | None) -> bool:
    """Whether the guide's step is a gym leader's ("체육관 관장 ...", "... 체육관의 이향을 이긴다")."""
    import re

    return bool(text) and ("체육관 관장" in text or bool(re.search(r"체육관의 \S+[을를] 이긴다", text)))


def room_step(step) -> bool:
    """Whether the guide's current step needs room in a full party: it says to leave a Pokémon
    in the PC (맡겨), or to catch one (a full party cannot throw a ball; final83 stood at the
    Slowpoke step with six Pokémon and no way to make room)."""
    return bool(step) and ("맡겨" in step[2] or any(w in step[2] for w in ("잡는다", "잡아", "잡은 뒤")))


def ascii_map(view, options: dict, labeler) -> str:
    """Experiment (owner's idea, 2026-10-01): the part of the map around the player as a grid of
    characters, the exits and the things in the options lettered. Legend: @ me, # cannot walk,
    . floor, ~ water, g grass, t tree to cut, = ledge, P person or thing, A-Z an option's spot."""
    from demos.pokemon.world import GRASS_CODES as _G, LEDGE_DIRECTIONS as _L, WATER_CODES as _W, _walkable

    px, py = view.player
    x0, x1 = max(0, px - 10), min(view.width, px + 10)
    y0, y1 = max(0, py - 7), min(view.height, py + 8)
    grid = {}
    for y in range(y0, y1):
        for x in range(x0, x1):
            c = view.code(x, y)
            grid[(x, y)] = ("~" if c in _W else "g" if c in _G else "t" if c == 0x12 else "=" if c in _L
                            else "." if c is not None and _walkable(c) else "#")
    for q in view.people:
        if (q.x, q.y) in grid:
            grid[(q.x, q.y)] = "P"
    legend = []
    for i, (label, (kind, target, _)) in enumerate(list(options.items())[:26]):
        spot = None
        if kind == "warp" and hasattr(target, "x"):
            spot = (target.x, target.y)
        elif isinstance(target, tuple) and len(target) >= 2 and all(isinstance(v, int) for v in target[:2]):
            spot = (target[0], target[1])
        if spot in grid:
            letter = chr(ord("A") + len(legend))
            grid[spot] = letter
            legend.append(f"{letter}={label}")
    if (px, py) in grid:
        grid[(px, py)] = "@"
    rows = ["".join(grid[(x, y)] for x in range(x0, x1)) for y in range(y0, y1)]
    return ("[주변 지도] @=나 #=못 감 .=길 ~=물 g=풀숲 t=자를 나무 ==턱 P=사람·물건\n" + "\n".join(rows)
            + ("\n" + ", ".join(legend) if legend else ""))


@dataclass
class Decision:
    kind: str
    options: list[str]
    chosen: str
    probability: float | None
    tokens: int
    ms: float
    status: int = 200


@dataclass
class Memory:
    pages: list[str] = field(default_factory=list)  # story dialog outside battle, newest last
    battle_pages: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)  # overworld choices only
    battle_actions: list[str] = field(default_factory=list)
    heard: list[str] = field(default_factory=list)  # place names that came up in dialog, newest last
    grass: dict = field(default_factory=dict)  # map -> times the grass option was chosen
    visit_order: list = field(default_factory=list)  # maps in the order they were entered
    blocked: dict = field(default_factory=dict)  # (map, exit label) -> times it did not leave the map
    heard_where: dict = field(default_factory=dict)  # place -> (page index, page that named it, speaker)
    dest_blocked: dict = field(default_factory=dict)  # destination label -> times its way was blocked
    visits: dict = field(default_factory=dict)  # map -> times entered
    talked: dict = field(default_factory=dict)  # (map, person label) -> [times, first page]
    goal: list | None = None  # [place, speaker, quote]: where Bobcat read the last story asks to go

    def recent_pages(self, n: int = 10) -> list[str]:
        """The last story pages, without the fixed service phrases (Pokémon Center, shop) and
        exact repeats, which otherwise push an instruction out of view."""
        out: list[str] = []
        for page in reversed(self.pages):
            if any(phrase in page for phrase in ROUTINE_PHRASES) or page in out:
                continue
            out.append(page)
            if len(out) == n:
                break
        return out[::-1]


def walkthrough_sections(text: str) -> dict[int, str]:
    """The walkthrough's chapters by badge count ("[배지 N개]" headings)."""
    import re

    sections, current = {}, None
    for line in text.splitlines():
        m = re.match(r"\[배지 (\d+)개\]", line.strip())
        if m:
            current = int(m.group(1))
            sections[current] = ""
        elif current is not None and line.strip():
            sections[current] += line.strip() + "\n"
    return sections


class Agent:
    def __init__(self, emu, policy, guide: str, log_path: Path | None = None,
                 walkthrough: str | None = None):
        from demos.pokemon.policy import PanelPolicy

        self.emu, self.guide = emu, guide
        # every request is sent as panels and recorded with the decision (tui.py)
        self.policy = PanelPolicy(policy, lambda: (ram.position(emu)["x"], ram.position(emu)["y"]))
        # a strategy guide read like a player reads one: the chapter for the badges held
        self.walkthrough = walkthrough_sections(walkthrough) if walkthrough else {}
        self.rom_path = str(emu.path)
        self.rom = Path(self.rom_path).read_bytes()
        self.memory = Memory()
        self.decisions: list[Decision] = []
        self.log_path = log_path
        self.last_map = None
        self.intent = None  # (label, resumes left, map): an exit choice cut short by a wild battle
        self.continued = 0

    # ------------------------------------------------------------------ description
    def mon_line(self, m: dict, moves: bool = True) -> str:
        if m.get("egg"):
            return "알(아직 부화하지 않음)"
        name = species_name(self.rom, m["species"])
        line = f"{name}({species_en(m['species'])}) Lv{m['level']} HP {m['hp']}/{m['max_hp']}"
        line += hp_bar(m["hp"], m["max_hp"])
        if moves:  # with the PP left, as the party screen's summary shows it
            names = B.move_names(self.rom_path)
            line += " 기술: " + ", ".join(f"{names[x - 1]} PP {pp}/{top}" for x, pp, top in
                                         zip(m["moves"], m["pp"], self.max_pp(m)))
        return line

    def max_pp(self, m: dict) -> list[int]:
        """Each move's full PP: the move's own, and a fifth more for each PP Up used on it."""
        out = []
        for x, ups in zip(m["moves"], m.get("pp_ups") or [0] * len(m["moves"])):
            base = B.move_info(self.rom, x)["max_pp"]
            out.append(base + ups * max(1, base // 5))
        return out

    def party_full(self) -> bool:
        return all(m["egg"] or (m["hp"] == m["max_hp"] and m["pp"] == self.max_pp(m)) for m in ram.party(self.emu))

    def note_people(self, view) -> None:
        """Who can be seen on a map where a trainer was beaten, as of the latest look."""
        if any(tuple(m) == view.map for m, _ in self.memory.__dict__.get("wins", [])):
            self.memory.__dict__.setdefault("people_seen", {})[view.map] = [person_label(p.sprite) for p in view.people]

    def base_state(self) -> str:
        pos = ram.position(self.emu)
        party = ram.party(self.emu)
        lines = [f"[안내]\n{self.guide}",
                 f"[지금] {place_label(self.rom_path, *pos['map'])}, 돈 {ram.money(self.emu)}원, "
                 f"배지 {ram.badges(self.emu)}개",
                 "[내 포켓몬] " + (" / ".join(self.mon_line(m) for m in party) or "없음")]
        names = self.item_names()
        keys = [names[i - 1] for i in ram.key_items(self.emu) if 0 < i <= len(names)]
        hms = [f"비전머신{k:02d}" for k in ram.hms(self.emu)]
        if keys or hms:  # what the bag's key items and HM pockets show
            lines.append("[가방의 중요한 도구] " + ", ".join(keys + hms + self.card_names()))
        if self.radio_playing():
            lines.append("[포켓기어 라디오] 포켓몬 피리 방송(20.0)이 나오고 있다")
        balls = [f"{names[i - 1]} {q}개" for i, q in ram.pocket(self.emu, ram.NUM_BALLS) if 0 < i <= len(names)]
        lines.append("[볼 포켓] " + (", ".join(balls) or "비어 있음"))
        step = self.memory.__dict__.get("step")
        if self.walkthrough and step:
            lines.append(f"[지금 할 일: 공략집 {step[1] + 1}단계] {step[2]}")
            if self.memory.__dict__.get("events"):  # what the step's evidence already holds
                lines.append("[지금까지 받거나 주거나 이긴 것] " + " / ".join(self.memory.events[-6:]))
        view = read_map(self.emu)
        if any(person_label(q.sprite) in ("포켓몬", "밀 수 있는 바위") for q in view.people):  # a puzzle here
            where = " / ".join(f"{person_label(q.sprite)} ({q.x},{q.y})" for q in view.people)
            lines.append(f"[이곳의 위치] 나 {view.player} / {where} (x는 오른쪽, y는 아래쪽으로 커진다)")
        if self.memory.__dict__.get("failed"):
            lines.append(self.failure_line(self.memory.failed[-4:]))
        if self.memory.pages:
            lines.append("[최근 대화] " + " / ".join(self.memory.recent_pages(8)))
        if self.memory.heard:
            lines.append("[대화에서 들은 곳] " + ", ".join(reversed(self.memory.heard[-6:])))
        if self.memory.goal:
            place, who, quote = self.memory.goal
            lines.append(f"[목표] {place}" + (f" ({who}의 말: '{quote}')" if who else f" ('{quote}')"))
        if self.memory.actions:
            runs: list[list] = []  # the last actions, a repeated one written once with its count
            for act in self.memory.actions[-60:]:
                if runs and runs[-1][0] == act:
                    runs[-1][1] += 1
                else:
                    runs.append([act, 1])
            lines.append("[최근 행동] " + " → ".join(a + (f" ({n}번 연속)" if n > 1 else "") for a, n in runs[-6:]))
        if OUTCOMES and self.memory.__dict__.get("outcomes"):
            lines.append("[방금 한 행동과 그 결과] " + " / ".join(f"{a} → {r}" for a, r in self.memory.outcomes[-2:]))
        return "\n".join(lines)

    def edge_groups(self, view, side: str, can_reach: set) -> list[set]:
        """The reachable crossing tiles of an edge, grouped by the part (area) of the next map they
        land in; one group when the map is not split or the areas are not known."""
        from demos.pokemon.maps import TILESET_TABLE, map_events, region_graph
        from demos.pokemon.nav import NOT_CROSSINGS, edge_tiles

        tiles = (edge_tiles(view, side) - NOT_CROSSINGS.get((view.map, side), set())) & can_reach
        if not tiles or self.rom_path not in TILESET_TABLE:
            return [tiles] if tiles else []
        try:
            to = tuple(view.connections[side])
            label = region_graph(self.rom_path, self.abilities())[0].get(to)
            yoff, xoff = map_events(self.rom_path, *view.map)["offsets"][side]
        except Exception:  # noqa: BLE001 - one group when the next map's areas cannot be read
            return [tiles]
        if not label:
            return [tiles]
        groups: dict = {}
        for x, y in tiles:
            lx, ly = (x + xoff, yoff) if side in ("north", "south") else (xoff, y + yoff)
            area = label[ly][lx] if 0 <= ly < len(label) and 0 <= lx < len(label[0]) else -1
            groups.setdefault(area, set()).add((x, y))
        return [g for _, g in sorted(groups.items(), key=lambda kv: min(kv[1]))]

    def planned_keys(self, view, option: tuple) -> list[str] | None:
        """The buttons that carry out an overworld option from here, as walk_to will press them:
        the shortest walk, then a step out (an edge, a carpet) or a turn and A (a person, a sign,
        water or a tree). None when the walk is not one path (grass, exploring, menus)."""
        from demos.pokemon.nav import edge_tiles, shortest_path

        kind, target, _ = option
        try:
            if kind == "warp":
                path = shortest_path(view, {(target.x, target.y)})
                return None if path is None else path + ([target.carpet] if target.carpet else [])
            if kind == "edge":
                side, only = target if isinstance(target, tuple) else (target, None)
                path = shortest_path(view, set(only) if only else edge_tiles(view, side))
                out = {"west": "left", "east": "right", "north": "up", "south": "down"}[side]
                return None if path is None else path + [out]
            if kind == "fly":  # START, 포켓몬, the one with Fly, 공중날기, the town on the fly map, A
                return ["start", "a", "a", "a", "a"]
            if kind == "heal_item":  # START, 가방, the item, 사용하다, the Pokémon
                return ["start", "a", "a", "a", "a"]
            if kind == "radio":  # START, 포켓기어 (its row in the menu varies), RIGHT to the radio, the knob
                now = ram.read(self.emu, ram.RADIO_KNOB)
                turn = ["up"] * max(0, (target - now) // 2) + ["down"] * max(0, (now - target) // 2)
                return ["start", "a", "right", "right", "right"] + turn + ["b", "b"]
            if kind in ("talk", "sign"):
                if kind == "talk":
                    obj, side = target if isinstance(target, tuple) else (target, None)
                    person = next((q for q in view.people if q.map_object == obj), None)
                    if person is None:
                        return None
                    tx, ty = person.x, person.y
                    body = person.tiles
                else:
                    tx, ty = target[:2]
                    body = {(tx, ty)}
                    side = {1: "down", 2: "up", 3: "left", 4: "right"}.get(target[2] if len(target) > 2 else 0)
                goals = self.talk_spots(view, tx, ty, body) - {(w.x, w.y) for w in view.warps}
                if side:
                    dx, dy = DIRECTIONS[side]
                    goals = {(tx + dx, ty + dy)}
                path = shortest_path(view, goals)
                if path is None:
                    return None
                x, y = view.player
                for d in path:
                    x, y = x + DIRECTIONS[d][0], y + DIRECTIONS[d][1]
                turn = self.facing(x, y, body)
                return path + ([turn] if turn else []) + ["a"]
        except Exception:  # noqa: BLE001 - a plan is shown when it can be made, never required
            return None
        return None

    def with_keys(self, label: str, description: str) -> str:
        """An option as a player would press it: its buttons first, then what it does."""
        keys = (getattr(self, "_planned", None) or {}).get(label)
        return f"[{keys}] {description}" if keys else description

    def facts(self) -> dict:
        """What the video's panels show beside the request: place and tile, money, badges, the
        party, the guide's step, the destination being walked to, the battle."""
        pos = ram.position(self.emu)
        party = [[species_name(self.rom, m["species"]), species_en(m["species"]), m["level"], m["hp"], m["max_hp"]]
                 for m in ram.party(self.emu) if not m.get("egg")]
        step = self.memory.__dict__.get("step")
        where = getattr(self, "_where", None)
        out = {"place": place_label(self.rom_path, *pos["map"]), "xy": [pos["x"], pos["y"]],
               "money": ram.money(self.emu), "badges": ram.badges(self.emu), "party": party,
               "step": [step[0], step[1] + 1, step[2]] if step else None,
               "dest": where["dest"] if where else None, "maps": len(self.memory.visits)}
        b = B.read_battle(self.emu)
        if b is not None:
            foe = b["foe"]
            out["battle"] = {"mode": b["mode"], "foe": foe.get("name"), "foe_en": species_en(foe["species"]),
                             "lv": foe.get("level"), "hp_pct": round(100 * foe["hp"] / max(1, foe["max_hp"]))}
        return out

    def row_extra(self, asked: bool = True) -> dict:
        """Added to every decision row: the panels Bobcat read, its probabilities for every option
        (each question's, for a request with several), the facts above, and the dialog pages read
        since the last row (shown as the code's lines in the video's log)."""
        last = (getattr(self.policy, "last", {}) or {}) if asked else {}
        probs = last.get("probs")
        if probs is None and last.get("answers"):
            probs = {k: (a.get("probabilities") or ({"noul": a["noul"]} if "noul" in a else None))
                     for k, a in last["answers"].items()}
        pages, battle = len(self.memory.pages), len(self.memory.battle_pages)
        seen = self.__dict__.get("_pages_logged", (pages, battle))  # (a resumed game: from here on)
        new = self.memory.pages[min(seen[0], pages):] + self.memory.battle_pages[min(seen[1], battle):]
        self._pages_logged = (pages, battle)
        from demos.pokemon.tui import keys_text

        pressed = list(self.emu.keys)  # the buttons pressed since the last row: carrying out the
        self.emu.keys.clear()  # answer before it and reading the screens in between
        planned = getattr(self, "_planned", None) if asked else None
        coords = getattr(self, "_coords", None) if asked else None
        self._planned = self._coords = None
        return {"state": last.get("state"), "probs": probs, "model": last.get("model"),
                "facts": self.facts(), "pages": new[-12:], "keys_before": keys_text(pressed, 40),
                "planned": planned, "coords": {k: list(v) for k, v in (coords or {}).items()} or None}

    def guide_chapter(self) -> str:
        """The chapter for the badges held, after the steps carried over from the chapter before."""
        if not self.walkthrough:
            return ""
        step = self.memory.__dict__.get("step")
        badges = min(max(ram.badges(self.emu), step[0] if step else 0), 16)  # (never fewer: see ask_step)
        carried = self.memory.__dict__.get("carried", {}).get(badges, [])
        return "".join(line + "\n" for line in carried) + self.walkthrough.get(badges, "")

    def carry_over(self, old: tuple) -> list[str]:
        """The steps of the chapter just closed that a later chapter needs and that were not done:
        a badge won before them skipped them (final83 beat the fourth gym before the dance theater
        and never had Surf). A step that names an HM the bag does not hold is carried over, in
        order, before the new chapter's first step; the gym leader's own step is not."""
        import re

        carried = self.memory.__dict__.get("carried", {}).get(old[0], [])
        lines = carried + [x for x in self.walkthrough.get(old[0], "").splitlines() if x.strip()]
        held = set(ram.hms(self.emu))
        out = []
        for line in lines[old[1]:]:
            hms = [int(n) for n in re.findall(r"비전머신0(\d)", line)]
            # and a Pokémon to catch that the party does not have (the Slowpoke in its well: the
            # a6bdb92 runs beat Bugsy first, dropped the step and walked back from Olivine for it)
            catch = bool(re.search(r"야생 [가-힣]+[을를] [^.]*잡는다", line)) and not self.step_facts_hold(line)
            if "체육관 관장" not in line and (any(n not in held for n in hms) or catch):
                out.append(line if line.startswith(CARRIED) else CARRIED + line)
        return out

    def ask_step(self) -> None:
        """Walkthrough mode: the chapter for the badges held is read in order, one step at a
        time. Bobcat is asked whether the current step is done (a Noul, from the bag, the party,
        the recent dialog and the places visited); when it says so, the next step is shown.
        The harness keeps only the order, as a reader turns the pages of a guide."""
        chapter = [line for line in self.guide_chapter().splitlines() if line.strip()]
        if not chapter:
            return
        self.memory.__dict__["step_looked"] = (self.clock, self.memory.__dict__.get("win_count", 0))
        badges = ram.badges(self.emu)
        step = self.memory.__dict__.get("step")
        if step and badges < step[0]:  # badges are never lost: a lower count is a misread (the RAM bank
            return  # switched during a blackout's fade read 0; final561 restarted chapter 8, and its
            # evidence, at every Elite Four loss)
        if step and step[0] != badges:  # a new chapter opens at its first step, and its
            carried = self.carry_over(step)  # evidence starts afresh
            if carried:
                self.memory.__dict__.setdefault("carried", {})[badges] = carried
                self.memory.actions.append(f"(공략집: 앞 장의 {len(carried)}단계를 먼저)")
                chapter = [line for line in self.guide_chapter().splitlines() if line.strip()]
            self.memory.step = (badges, 0, chapter[0])
            self.memory.__dict__["step_visits"] = set(self.memory.visits)
            self.memory.__dict__["step_since"] = self.clock
            self.memory.__dict__["step_since_for"] = (badges, 0)
            self.memory.__dict__["events"] = []
            self.memory.actions.append("(공략집 1단계)")
            return
        if not step:  # the run starts here (a new game, or a saved state mid-chapter): look now
            step = self.memory.step = (badges, 0, chapter[0])
        index = step[1]
        names = self.item_names()

        def done_p(i: int) -> float:
            pos = ram.position(self.emu)
            keys = [names[i - 1] for i in ram.key_items(self.emu) if 0 < i <= len(names)]
            hms = [f"비전머신{k:02d}" for k in ram.hms(self.emu)]
            state = (f"[지금] {place_label(self.rom_path, *pos['map'])}, 배지 {badges}개"
                     + "\n[내 포켓몬] " + " / ".join(self.mon_line(m, moves=False) for m in ram.party(self.emu))
                     + ("\n[가방의 중요한 도구] " + ", ".join(keys + hms + self.card_names()) if keys or hms else "")
                     + ("\n[최근 대화] " + " / ".join(self.memory.recent_pages(10)) if self.memory.pages else "")
                     + ("\n[지금까지 받거나 주거나 이긴 것] " + " / ".join(self.memory.events[-10:])
                        if self.memory.__dict__.get("events") else "")
                     + ("\n[가 본 곳] " + ", ".join(dict.fromkeys(place_label(self.rom_path, *m)
                                                               for m in self.memory.visit_order[-40:]))
                        if self.memory.visit_order else "")
                     + ("\n[이 곳에 보이는 사람과 물건] " + (", ".join(person_label(p.sprite) for p in read_map(self.emu).people)
                                                         or "없음"))
                     + f"\n[공략집 단계] {chapter[i]}")
            started = time.perf_counter()
            answers, tokens, status = self.policy.ask_many(state, {"done": {
                "type": "noul", "instructions": "공략집의 이 단계를 이미 끝냈는가?"}})
            done = float((answers.get("done") or {}).get("noul") or 0.0)
            self.decisions.append(Decision("step", ["끝냈다", "아직"], "끝냈다" if done >= DONE_AT else "아직",
                                           done, tokens, (time.perf_counter() - started) * 1000, status))
            if self.log_path:
                with self.log_path.open("a") as f:
                    f.write(json.dumps({"t": time.time(), "kind": "step", "chosen": f"{i + 1}단계 "
                                        + ("끝" if done >= DONE_AT else "아직"), "p": done, "tokens": tokens,
                                        "ms": 0, "n_options": 2, "status": status,
                                        "map": list(pos["map"]), "frames": self.emu.frames, **self.row_extra()}, ensure_ascii=False) + "\n")
            return done

        for _ in range(3):  # forward only (a look back at 0.35 undid finished steps), three at most
            if index >= len(chapter) - 1:
                break
            if not self.step_facts_hold(chapter[index]):
                lapsed = self.step_lapsed(chapter[index]) if index == step[1] else ""
                if not lapsed:
                    break
                self.memory.actions.append(f"(공략집 {index + 1}단계를 두고 감: {lapsed})")
                index += 1
                continue
            if not self.past_step(chapter, index) and not self.facts_decide(chapter[index]) \
                    and done_p(index) < DONE_AT:  # (a step the game's own facts settle is not asked:
                break  # final561's Noul kept Tohjo Falls open for two hours, final600's the balls for 157 minutes)
            index += 1
        new = (badges, index, chapter[index])
        if new != step:
            self.memory.closed = set()  # a new step may have opened the way (a tree cut, a gate)
            self.memory.step = new
            self.memory.__dict__["step_visits"] = set(self.memory.visits)  # (facts_decide: a place first entered)
            self.memory.__dict__["step_since"] = self.clock
            self.memory.__dict__["step_since_for"] = (badges, index)
            self.memory.actions.append(f"(공략집 {index + 1}단계)")
            self.memory.dest_blocked = {}
            self.memory.blocked = {}

    @property
    def clock(self) -> int:
        """The decision count across the parts of a game continued from saves: the decisions of this
        run on top of the count the save was made at. Everything memory keeps by decision number
        (a shop set aside until, a set-aside's end, the last look at the guide) is on this clock;
        on the run's own count a resumed run kept them for thousands of decisions (s589 had Mt.
        Mortar's east door set aside until decision 8,418 of a run that went to 982)."""
        return self.memory.__dict__.get("clock_base", 0) + len(self.decisions)

    def step_lapsed(self, text: str) -> str:
        """Fixed rule: an optional step, one the story does not need (a catch, stocking up on balls),
        is left behind after STEP_LAPSE decisions on it (a training step after TRAIN_LAPSE, a ball
        step after QUICK_LAPSE), or at once when the balls it wants cannot be bought (under 200 for a
        Poké Ball); the reason goes into the history. final600-626 stood at
        Blackthorn's ball step for hours with no money; a catch carried over comes back next chapter."""
        import re

        catch = bool(re.search(r"야생 [가-힣]+[을를] [^.]*잡는다", text))
        balls = "볼이 5개 이상" in text or "볼을 10개 산다" in text
        train = self.levels_hold(text) is not None  # (a training step too: it helps, the story does not need it)
        meds = self.meds_hold(text) is not None  # (and stocking medicine)
        if balls:  # the balls are for a species the step names, already in the party (c909a had the
            have = {species_name(self.rom, m["species"]) for m in ram.party(self.emu) if not m["egg"]}
            if any(n in have for n in re.findall(r"([가-힣]+)[을를] 잡을 때 쓴다", text)):  # red Gyarados)
                return "볼로 잡을 포켓몬이 이미 파티에 있다"
        if meds and ram.money(self.emu) < 1200:
            return "약을 살 돈이 없다"
        if not (catch or balls or train or meds) or "가르친" in text or re.search(r"비전머신0\d", text) \
                or (catch and re.search(r"(파도타기|바다 회오리|폭포오르기)[을를] 배[우운워]", text)):  # (every form
            # of 배우다: the Slowpoke step says 파도타기를 배운다, which "배우" missed, and op7n left it behind with no
            # Surf learner; a catch's only: the Lake of Rage's ball step says its Gyarados 폭포오르기를 배워, and
            # op8n16 stood at it 600 decisions, the shop shut by the hideout and no ball to buy)
            return ""  # (a catch for an HM learner is the story's: without it Whirlpool or Surf never comes)
        held = sum(q for _, q in ram.pocket(self.emu, ram.NUM_BALLS))
        if ram.money(self.emu) < 200 and (balls or not held):  # (a catch with no ball and no money for one)
            return "볼이 없고 살 돈도 없다" if not held else "볼을 살 돈이 없다"
        since = self.memory.__dict__.get("step_since")
        if self.memory.__dict__.get("step_since_for") != tuple((self.memory.__dict__.get("step") or ())[:2]):
            since = None  # counted for another step (c749a's new training step lapsed at once on the old one's)
        if since is None or since > self.clock:  # a save from before the rule, or a new part
            since = self.memory.__dict__["step_since"] = self.clock
            self.memory.__dict__["step_since_for"] = tuple((self.memory.__dict__.get("step") or ())[:2])
        limit = TRAIN_LAPSE if train else QUICK_LAPSE if balls and not catch else CATCH_LAPSE if catch else STEP_LAPSE
        return f"{limit}번 판단 동안 끝나지 않았다" if self.clock - since >= limit else ""

    def facts_decide(self, text: str) -> bool:
        """Whether the step's end is something the game records and step_facts_hold checks: a badge
        is not (a leader's step ends with the next chapter), but an event flag, a card, an item to
        receive or hand over, an HM held or taught, a catch, a win, the Hall of Fame, a full heal,
        balls in the pocket, or a place first entered on this step. Such a step, its facts holding,
        is turned without the Noul; a step with nothing to check (talk to someone) is still asked."""
        import re

        if "체육관 관장" in text:
            return False
        names = self.item_names()
        checks = [
            self.levels_hold(text) is not None, self.meds_hold(text) is not None,
            any(all(w in text for w in words) for words, _ in STEP_FLAGS),
            any(n in text for n in ("라디오카드", "확장 카드")),
            "볼이 5개 이상" in text or "볼을 10개 산다" in text,
            bool(re.search(r"비전머신\d\d", text)),
            bool(re.search(r"[을를] (모두 )?이긴다", text)),
            bool(re.search(r"야생 [가-힣]+[을를] [^.]*잡는다", text)),
            "전당에 등록" in text, "회복한다" in text,
            any(len(n) >= 3 and n in text and not n.endswith("볼") and not n.startswith("비전머신") for n in names),
        ]
        if any(checks):
            return True
        if any(w in text for w in ("간다", "닿는다", "도착한다")):  # a place: only if first entered on this step
            from demos.pokemon.maps import landmark_names

            places = sorted((text.rfind(n), n) for n in landmark_names(self.rom_path)[1:] if len(n) > 2 and n in text)
            before = self.memory.__dict__.get("step_visits")
            if places and before is not None:
                target = places[-1][1]
                was = {place_label(self.rom_path, *m) for m in before}
                now = {place_label(self.rom_path, *m) for m in self.memory.visits}
                return any(target in v for v in now) and not any(target in v for v in was)
        return False

    def past_step(self, chapter: list[str], index: int) -> bool:
        """The player stands in a place only a later step of the chapter names, and the step's facts
        hold: a reader turns the page without asking (final561 stood at the Elite Four for two hours
        with the guide open at the step before Tohjo Falls, its Noul unsure of a long conditional step)."""
        from demos.pokemon.maps import landmark_names

        marks = [n for n in landmark_names(self.rom_path)[1:] if len(n) > 2]
        here = place_label(self.rom_path, *ram.position(self.emu)["map"])
        this = {n for n in marks if n in chapter[index]}
        later = {n for n in marks if any(n in line for line in chapter[index + 1:])} - this
        return any(n in here for n in later) and not any(n in here for n in this)

    def meds_hold(self, text: str) -> bool | None:
        """A step to stock medicine ("가방에 고급 상처약과 풀 회복약이 합쳐 8개 이상"): whether the bag
        holds that many of the items named; None when the step is not one (batch e4 met the Elite
        Four with none: final830 and final838 never bought any)."""
        import re

        m = re.search(MEDS_STEP, text)
        if not m:
            return None
        wanted = [w.strip() for w in re.split(r"[과와],? ", m.group(1)) if w.strip()]
        names = self.item_names()
        held = sum(q for i, q in ram.pocket(self.emu, ram.NUM_ITEMS) if 0 < i <= len(names) and names[i - 1] in wanted)
        return held >= int(m.group(2))

    def levels_hold(self, text: str) -> bool | None:
        """A training step ("레벨이 가장 높은 셋이 모두 레벨 26 이상"): whether the party's top levels
        reach it; None when the step is not one (final744 and final749 lost to Chuck 40 times each
        with a Lv37 Quilava and the rest at 18 to 25)."""
        import re

        size = re.search(PARTY_STEP, text)  # (or a step to grow the party: e8 lost to Clair 12-15
        if size:  # times with three Pokémon, most parties of four or five beat her sooner)
            return sum(1 for x in ram.party(self.emu) if not x["egg"]) >= COUNT_WORDS[size.group(1)]
        m = re.search(LEVEL_STEP, text)
        if not m:
            return None
        levels = sorted((x["level"] for x in ram.party(self.emu) if not x["egg"]), reverse=True)
        k = COUNT_WORDS[m.group(1)]
        return len(levels) >= k and all(v >= int(m.group(2)) for v in levels[:k])

    def step_facts_hold(self, text: str) -> bool:
        """What a reader checks before turning the page: the items the step names are in the bag
        (or were received), and a step that ends by going somewhere has seen that place."""
        import re

        if "체육관 관장" in text:
            return False  # a gym leader's step ends with the badge, which opens the next chapter
        if self.levels_hold(text) is False or self.meds_hold(text) is False:
            return False
        if self.levels_hold(text):  # "...이면 이 단계는 끝난다": the step's own end, whatever it then
            return True  # says to do when short (catch a Graveler, train on Route 45)
        names = self.item_names()
        held = {names[i - 1] for pocket in (ram.NUM_ITEMS, ram.NUM_BALLS) for i, _ in ram.pocket(self.emu, pocket)
                if 0 < i <= len(names)}
        held |= {names[i - 1] for i in ram.key_items(self.emu) if 0 < i <= len(names)}
        held |= {f"비전머신{k:02d}" for k in ram.hms(self.emu)}
        received = " ".join(self.memory.__dict__.get("events", []))
        ever = self.memory.__dict__.setdefault("ever_held", set())  # every item the bag has held
        ever |= held
        visited_labels = {place_label(self.rom_path, *m) for m in self.memory.visits}
        for sentence in text.split(". "):
            for name in re.findall(r"([가-힣]{2,4})[을를] 이긴다", sentence):  # "이향을 이긴다": the game's
                called = {"로켓단원": ("로켓단",), "선원": ("선원", "뱃사람")}.get(name, (name,))  # (the win line
                # names the trainer class: "로켓단 조무래기", "선원 창공") own line about winning; when the
                # sentence names where, the win is from there (the ship's lazy sailor: an Olivine sailor's
                # win had turned the step)
                where = {v for v in visited_labels if v and v in sentence}
                if not any(any(c in e for c in called) and "이겼" in e
                           and (not where or any(f"({v}" in e for v in where))  # (a floor of it: Clair is
                           # beaten in "검은먹시티 체육관 1층", the step says 검은먹시티 체육관의 이향)
                           for e in self.memory.__dict__.get("events", [])):
                    return False
        wins = self.memory.__dict__.get("wins", [])
        here = ram.position(self.emu)["map"]
        if any(tuple(m) == here for m, _ in wins):
            self.note_people(read_map(self.emu))
        seen = self.memory.__dict__.get("people_seen", {})
        for name in re.findall(r"([가-힣]{2,5})[을를] 모두 이긴다", text):  # "로켓단을 모두 이긴다":
            fought = {tuple(m) for m, page in wins if name in page}  # where they were fought, none of
            if not any(not any(name in who for who in seen.get(m, [name])) for m in fought):
                return False  # theirs is still to be seen there (the well's grunts leave when beaten)
        from demos.pokemon.labels import map_constant

        if "전당에 등록" in text and not any(map_constant(*m) == "HALL_OF_FAME" for m in self.memory.visits) \
                and not any("챔피언 목호" in e and "이겼" in e for e in self.memory.__dict__.get("events", [])):
            # (the Champion beaten counts too: op8n20x waited through the Hall of Fame with no look at its map,
            # stood at the Elite Four step after the credits and went back towards the Plateau)
            return False  # the Elite Four's step ends in the Hall of Fame (final177 was told it was done
            # on reaching the Indigo Plateau and went home with eight badges)
        if "회복한다" in text and text not in self.memory.__dict__.get("healed_steps", []):
            return False  # a step that heals the party: its HP and PP have been full since it began
        party = ram.party(self.emu)
        have = {species_name(self.rom, m["species"]) for m in party if not m["egg"]}
        for sentence in text.split(". "):  # a step to catch a species: it, or another the sentence
            caught = re.findall(r"야생 ([가-힣]+)[을를] [^.]*잡는다", sentence)  # names, is in the party;
            if not caught:  # for the Slowpoke (Surf) any Water type will do
                continue
            water = [k for k, v in B.TYPE_NAMES.items() if v == "물"]
            wet = "야돈" in caught and any(self.rom[B.BASE_STATS + (m["species"] - 1) * 32 + 7 + j] in water
                                          for m in party if not m["egg"] for j in (0, 1))
            if not any(n in sentence for n in have) and not wet:
                return False
        if "첫 포켓몬을 받" in text and not party:
            return False
        for who in re.findall(r"([가-힣]{2,4})(?:\([^)]*\))?(?:[을를] 찾아 |에게 )말을 걸고, 도와", text):  # a person the
            if not any(who in p for p in self.memory.pages):  # step says to talk to: their words were read
                return False
        if re.search(r"(?<!이상한 )알을 받", text) and not any(m["egg"] for m in party) and "알" not in received:
            return False  # an egg received is in the party until it hatches
        for hm in re.findall(r"비전머신\d\d", text):
            if hm not in held:
                return False
        for words, flag in STEP_FLAGS:  # what the game itself records for a step (pokegold
            if all(w in text for w in words) and not ram.event_flag(self.emu, flag):  # constants/event_flags.asm)
                return False
        if ("볼이 5개 이상" in text or "볼을 10개 산다" in text) and sum(q for _, q in ram.pocket(self.emu, ram.NUM_BALLS)) < 5:
            return False  # a step to stock up on balls before a catch (the runs met the Red Gyarados and
            # the Route 44 Poliwag with an empty ball pocket and stood at the Whirlpool step for hours)
        cards = ram.pokegear_cards(self.emu)  # the Pokégear's cards are not in the bag's pockets
        if any(name in text and card not in cards for card, name in (("라디오", "라디오카드"), ("확장", "확장 카드"))):
            return False
        known = {mv for m in party for mv in m["moves"]}
        for sentence in text.split(". "):  # a step that teaches an HM: someone in the party knows it
            if "가르친다" in sentence:
                for k in re.findall(r"비전머신0(\d)", sentence):
                    if ram.HM_MOVES.get(int(k)) not in known:
                        return False
        # an item the step only says to buy or to catch with ("몬스터볼은 ... 산다") is advice, not a fact
        bought = [x for x in text.split(". ") if any(w in x for w in ("산다", "사고", "잡아", "잡는다", "잡은", "쓴다", "합쳐"))]
        # (and "쓴다": an item the step says to use is used up, not held; c561a's Elite Four step named
        # 회복약 and stood unturned past the Hall of Fame, the ship's steps unseen)
        # a ball is never a fact to hold: "몬스터볼" is also what an item on the ground looks like
        # ("용의 굴의 몬스터볼에 가려면"), and shadow93d stood at the Whirlpool step, done, with none
        for item in {n for n in names if len(n) >= 3 and n in text and not n.startswith("비전머신")
                     and not n.endswith("볼")
                     and not all(n not in x or x in bought for x in text.split(". "))}:
            given = f"에게[^.]*{re.escape(item)}[^.]*준다|{re.escape(item)}[^.]*에게[^.]*준다"
            if any(re.search(given, x) for x in text.split(". ") if item in x):
                handed = item in GIVEN_FLAGS and ram.event_flag(self.emu, GIVEN_FLAGS[item])
                if item in held or (item not in received and item not in ever and not handed):  # a step that hands the
                    return False  # item over ("공박사에게 이상한 알을 준다") is not done while the bag has
                    # it, nor before it was had (the Kanto shadows' machine part)
            elif item not in held and item not in received:
                return False
        if any(w in text for w in ("간다", "닿는다", "도착한다")):  # (the ship's step ends at Vermilion's port:
            from demos.pokemon.maps import landmark_names  # the Kanto shadows turned it on board)

            visited = {place_label(self.rom_path, *m) for m in self.memory.visits}
            places = sorted((text.rfind(n), n) for n in landmark_names(self.rom_path)[1:] if len(n) > 2 and n in text)
            if places and not any(places[-1][1] in v for v in visited):
                return False
        return True

    def note_failure(self, text: str, battle: bool = False) -> None:
        """Something tried that did not work, said in the next requests so the next choice can
        change course (owner, 2026-10-01): a move with no effect or little, a miss, a refused move
        or item, an exit that did not lead out, a field move that did nothing. In battle the list is
        this battle's; outside, the last six, with the place."""
        if battle:
            fails = self.__dict__.setdefault("battle_failed", [])
        else:
            fails = self.memory.__dict__.setdefault("failed", [])
            text = f"{place_label(self.rom_path, *ram.position(self.emu)['map'])}: {text}"
        if fails and fails[-1][0] == text:
            fails[-1][1] += 1
        else:
            fails.append([text, 1])
        del fails[:-6]

    @staticmethod
    def failure_line(fails: list) -> str:
        return "[안 된 것] " + " / ".join(t + (f" ({n}번)" if n > 1 else "") for t, n in fails)

    def hud_lines(self) -> list[str]:
        """What the video's panels show above the party, for every request: the place, money and
        badges, the guide's step and where Bobcat is going (owner, 2026-10-01: Bobcat reads what
        the screen shows)."""
        pos = ram.position(self.emu)
        lines = [f"[지금] {place_label(self.rom_path, *pos['map'])}, 돈 {ram.money(self.emu)}원, 배지 {ram.badges(self.emu)}개"]
        step = self.memory.__dict__.get("step")
        if self.walkthrough and step:
            lines.append(f"[지금 할 일: 공략집 {step[1] + 1}단계] {step[2]}")
        where = getattr(self, "_where", None)
        if where and where.get("dest"):
            lines.append(f"[가려는 곳] {where['dest'].removesuffix('에 간다')}")
        fails = self.__dict__.get("battle_failed") if B.read_battle(self.emu) is not None else self.memory.__dict__.get("failed")
        if fails:
            lines.append(self.failure_line(fails[-4:]))
        return lines

    def short_state(self) -> str:
        """For prompts and menus: the place, money, badges, the guide's step, the party and the
        last dialog (the guide's general advice and the action history are for where to go)."""
        lines = self.hud_lines() + ["[내 포켓몬] " + (" / ".join(self.mon_line(m) for m in ram.party(self.emu)) or "없음")]
        if self.memory.pages:
            lines.append("[최근 대화] " + " / ".join(self.memory.recent_pages(4)))
        return "\n".join(lines)

    # ------------------------------------------------------------------ asking
    def ask(self, kind: str, state: str, instructions: str, options: dict[str, str]) -> str:
        started = time.perf_counter()
        try:
            label, probability, tokens, status = self.policy.choose(state, instructions, options, kind=kind)
        except TypeError:  # policies that do not route by kind
            label, probability, tokens, status = self.policy.choose(state, instructions, options)
        ms = (time.perf_counter() - started) * 1000
        d = Decision(kind, list(options), label, probability, tokens, ms, status)
        self.decisions.append(d)
        # fixed safety rule: the same question in the same state answered the same way 100
        # times in a row is a loop the harness does not understand; back out with B, record it
        key = (kind, state, tuple(options), label)
        run = getattr(self, "_same_run", (None, 0))
        self._same_run = (key, run[1] + 1 if run[0] == key else 1)
        # and a cycle: the last 60 menu/prompt answers are the same four or fewer questions and
        # answers (a shop's 사러 오다 -> 그만두다 -> 팔러 오다 went round 600 times)
        cycle = self.__dict__.setdefault("_cycle", [])
        cycle.append((kind, tuple(options), label) if kind not in ("overworld", "battle") else None)
        del cycle[:-60]
        looping = len(cycle) == 60 and None not in cycle and (
            len(set(cycle)) <= 4 or len({c[:2] for c in cycle}) <= 2)  # (or two questions, any answers)
        # fixed safety rule, the last net: 300 answers in a row with nothing in the game changed (place,
        # tile, money, badges, the guide's step, the party's levels, HP and PP, the bag, the foe's HP)
        # is a screen the harness does not read; leave every menu, B out, and say so in the history
        b_now = B.read_battle(self.emu)
        sig = (tuple(ram.position(self.emu).values()), ram.money(self.emu), ram.badges(self.emu),
               tuple((self.memory.__dict__.get("step") or (0, 0))[:2]),
               tuple((m["species"], m["level"], m["hp"], tuple(m["pp"])) for m in ram.party(self.emu)),
               self.bag_snapshot(), (b_now or {}).get("foe", {}).get("hp"))
        still = self._still = (sig, self._still[1] + 1) if getattr(self, "_still", (None, 0))[0] == sig else (sig, 1)
        if still[1] >= 300:
            self._still = (None, 0)
            self.leave_menus()
            for _ in range(4):
                self.emu.press("b", hold=6, after=30)
            self.note_failure("같은 화면에서 300번 답해도 아무것도 바뀌지 않음: 빠져나옴", battle=b_now is not None)
            self.recoveries = getattr(self, "recoveries", 0) + 1
        if self._same_run[1] >= 100 or looping:
            for _ in range(3):
                self.emu.press("b", hold=6, after=20)
            self.leave_menus()
            self.memory.actions.append("(같은 답 반복: 빠져나옴)")
            self.recoveries = getattr(self, "recoveries", 0) + 1
            self._same_run = (None, 0)
            cycle.clear()
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "kind": kind, "chosen": label,
                                    "p": probability, "tokens": tokens, "ms": round(ms, 1),
                                    "n_options": len(options), "status": status,
                                    "map": list(ram.position(self.emu)["map"]),
                                    "frames": self.emu.frames,
                                    **({"foe": (B.read_battle(self.emu) or {}).get("foe", {}).get("name")}
                                       if kind == "battle" else {}),
                                    "instructions": instructions, **self.row_extra()}, ensure_ascii=False) + "\n")
        return label

    def learn_move_answer(self, text: str) -> bool:
        """The game asks "잊게 하겠습니까?" / "배우는 것을 그만두겠습니까?" in turn; they are one
        choice: learn the new move by forgetting one of the four, or do not learn it. Bobcat is
        asked once per new move; the yes/no answers follow from that choice."""
        import re

        teach = getattr(self, "_teach", None)
        if teach:  # teaching an HM: the move is the HM's (reading it from the pages picked up an
            new_move = B.move_names(self.rom_path)[ram.HM_MOVES[teach["hm"]] - 1]  # older TM's name)
        else:  # the game's own "X를(을) 배우고싶다", on this screen or the last pages (a level up
            # in battle is in the battle pages; an older "파도타기를(을) 배웠다" is not the question)
            new_move = None
            for source in (text, " ".join(self.memory.battle_pages[-8:]), " ".join(self.memory.pages[-8:])):
                found = re.findall(r"(\S+?)를\(을\) ?배우고 ?싶다", source)
                if found:
                    new_move = found[-1]
                    break
            if new_move is None:
                recent = " ".join(self.memory.battle_pages[-6:] + self.memory.pages[-6:]) + " " + text
                found = re.findall(r"(\S+?)를\(을\)", recent)
                new_move = found[-1] if found else "새 기술"
        plan = getattr(self, "learn_plan", None)
        if not plan or plan.get("move") != new_move:
            b = B.read_battle(self.emu)
            names = B.move_names(self.rom_path)
            # the one learning is named by the game: "야돈는(은) 새로 X를(을)" / "야돈는(은) X를(을)
            # 배우고싶다" (after a battle it can be a Pokémon that is not the one out)
            said = " ".join(self.memory.battle_pages[-8:] + self.memory.pages[-8:]) + " " + text
            learner = None
            for m in ram.party(self.emu):
                nm = species_name(self.rom, m["species"])
                if not m["egg"] and re.search(re.escape(nm) + r"[는은]\(은\) (새로 )?" + re.escape(new_move), said):
                    learner = m
            if learner is not None and not getattr(self, "_teach", None):
                moves = [names[m - 1] for m in learner["moves"]]
                who = species_name(self.rom, learner["species"])
            elif b is not None:
                moves = [names[m - 1] for m, _ in b["me"]["moves"]]
                who = b["me"]["name"]
            elif getattr(self, "_teach", None):
                mon = ram.party(self.emu)[self._teach["slot"]]
                moves = [names[m - 1] for m in mon["moves"]]
                who = species_name(self.rom, mon["species"])
            else:
                mon = max(ram.party(self.emu), key=lambda m: m["level"])
                moves = [names[m - 1] for m in mon["moves"]]
                who = species_name(self.rom, mon["species"])
            hm_moves = {names[m - 1] for m in ram.HM_MOVES.values()}  # the game will not let these go
            options = {f"{new_move}을(를) 배우고 {mv}을(를) 잊는다": mv for mv in moves if mv not in hm_moves}
            if not getattr(self, "_teach", None) or not options:  # an HM Bobcat chose to teach is taught:
                options[f"{new_move}을(를) 배우지 않는다"] = None  # it picks the move to forget (final182's Meganium
                # declined Strength, the one Pokémon able to learn it, and chapter 4 stood still)

            def info(name):  # what the move summary screen shows: type, power, PP
                if name not in names:
                    return ""
                f = B.move_info(self.rom, names.index(name) + 1)
                return f"{name}: 타입 {B.TYPE_NAMES.get(f['type'], '?')}, 위력 {f['power'] or '-'}, PP {f['max_pp']}"
            described = {k: (f"잊는 기술 {info(v)} / 배우는 기술 {info(new_move)}" if v else f"배우는 기술 {info(new_move)}")
                         for k, v in options.items()}
            state = self.short_state() + f"\n[질문] {who}이(가) {new_move}을(를) 배우려 한다. 기술은 4개까지다."
            label = self.ask("learn_move", state, "기술을 배울지, 배운다면 어느 기술을 잊을지 고른다.", described)
            plan = {"move": new_move, "forget": options[label]}
            if options[label] is None and getattr(self, "_teach", None):  # Bobcat chose not to learn the HM:
                key = (self._teach["hm"], self._teach["species"])  # not offered again on this step
                self.memory.__dict__.setdefault("teach_declined", {})[key] = tuple(self.memory.__dict__.get("step") or ())
            self.learn_plan = plan
            self.memory.battle_actions.append(label)
        learn = plan["forget"] is not None
        return learn if "잊게하겠습니까" in text.replace(" ", "") else not learn

    def ask_yes_no(self, question_text: list[str]) -> bool:
        state = self.short_state()  # (with the guide's step: a prompt can be what it is about)
        state += "\n[질문] " + " ".join(question_text)
        last = getattr(self, "last_yes_no", None)
        if last:
            state += f"\n[직전 질문과 답] '{last[0]}' → {last[1]}"
        so_far = self.__dict__.setdefault("_conv_answers", [])
        if so_far:  # the answers already given in this conversation (a quiz: which question this is)
            state += f"\n[이 대화에서 앞서 한 대답 {len(so_far)}개] " + ", ".join(so_far)
        on_no = getattr(self, "_yes_no_cursor", 0) == 1  # where the ▶ is: A answers it, ↑/↓ A the other
        self._planned = {"예": "↑ A" if on_no else "A", "아니오": "A" if on_no else "↓ A"}
        choice = self.ask("yes_no", state, "화면의 질문에 어떻게 답할지 고른다.",
                          {"예": f"[{self._planned['예']}] 예라고 답한다", "아니오": f"[{self._planned['아니오']}] 아니오라고 답한다"})
        so_far.append(choice)
        sign = getattr(self, "_last_sign", None)
        if sign and sign[0] == ram.position(self.emu)["map"] and sign in self.memory.talked:
            record = self.memory.talked[sign]  # "스위치에 1이라고 써있다 / 꺼져 있다. 켜겠습니까? → 예"
            record[1] = record[1].split(" / ")[0] + f" / {' '.join(question_text)} → {choice}"
        self._last_sign = None
        return choice == "예"

    # ------------------------------------------------------------------ overworld
    def overworld_options(self) -> dict[str, tuple]:
        self._push_table, self._table_pushes = False, set()
        view = read_map(self.emu)
        can_reach = reachable(view)
        options: dict[str, tuple] = {}
        seen_dest = set()
        # several warps to one place: the one the player is not standing on first (standing on a
        # ladder after a fall does not use it)
        from demos.pokemon.labels import map_constant
        from demos.pokemon.world import PIT_CODES

        for w in sorted(view.warps, key=lambda w: (w.x, w.y) == view.player):
            if map_constant(*w.to) == "POKECENTER_2F" and view.map != tuple(w.to):
                continue  # fixed rule: the link club upstairs needs a second Game Boy; not used
            if view.code(w.x, w.y) == 0 and view.code(w.x, w.y) is not None:
                continue  # a warp on plain floor only marks where a fall lands; it goes nowhere
            from demos.pokemon.maps import map_events

            inside = None  # a door to another part of this same map: where it lands
            if tuple(w.to) == view.map:
                if view.code(w.x, w.y) in PIT_CODES:
                    continue  # a pit back into this map (the Ecruteak gym)
                if w.warp_id == 0xFF:
                    # stairs that lead back to wherever the player came from (a Pokémon Center's
                    # upstairs, an elevator): the game sends the player to the previous map
                    came = getattr(self, "came_from", None)
                    if not came:
                        continue
                    w = type(w)(w.x, w.y, tuple(came), w.warp_id, w.carpet)
                else:  # the Goldenrod underground's locked door, Saffron gym's pads
                    try:
                        land = map_events(self.rom_path, *view.map)["warps"][w.warp_id - 1]
                    except IndexError:
                        continue
                    inside = (land["x"], land["y"])
                    if inside in can_reach:
                        continue  # it lands where the player can walk to anyway
            if (w.x, w.y) not in can_reach and not self._adjacent(can_reach, w.x, w.y):
                continue
            if inside:
                options[f"이곳의 다른 곳({inside[0]},{inside[1]})으로 간다"] = (
                    "warp", w, f"→ 같은 곳 안의 ({inside[0]},{inside[1]})")
                continue
            # the same place by other stairs can land in another part of it (the Olivine
            # lighthouse's 5F): warps count as different when they land 3+ tiles apart

            try:
                land = map_events(self.rom_path, *w.to)["warps"][w.warp_id - 1]
                landing = (land["x"], land["y"])
            except (IndexError, KeyError, ValueError):
                landing = None
            same = [l for d, l in seen_dest if d == tuple(w.to)]
            if same and (landing is None or any(l is None or abs(l[0] - landing[0]) + abs(l[1] - landing[1]) < 3 for l in same)):
                continue
            seen_dest.add((tuple(w.to), landing))
            place = place_label(self.rom_path, *w.to)
            from demos.pokemon.labels import map_constant as _mc

            if _mc(*w.to) == "GOLDENROD_UNDERGROUND_SWITCH_ROOM_ENTRANCES" and landing and landing[1] >= 20:
                place = "금빛시티 지하 통로 입구"  # the map's lower part is the stairs between the city and the
                # passage, the switch room's name on it (fy17, op8n16 and fy01 went in and out of it for the
                # switch room, 400-1,000 decisions)
            visits = self.memory.visits.get(tuple(w.to), 0)
            # two maps can share a name (Route 43's two gates): the label counts every way there
            ways = sum(1 for k in options if k.split(" (")[0] == f"{place}(으)로 간다")
            label = f"{place}(으)로 간다" + (f" ({ways + 1}번째 길)" if ways else "")
            options[label] = ("warp", w, f"→ {place}, ({w.x},{w.y})의 문"  # (the guide names a door
                              # by its tile when a map has several to one place: the ship's cabins)
                              + (f", 가 본 곳({visits}회)" if visits else ", 처음 가는 곳")
                              + (", 방금 거기서 왔음" if tuple(w.to) == getattr(self, "came_from", None) else "")
                              + self._heard_note(place))
        from demos.pokemon.nav import edge_tiles

        for side, dest in view.connections.items():
            from demos.pokemon.nav import NOT_CROSSINGS

            if not ((edge_tiles(view, side) - NOT_CROSSINGS.get((view.map, side), set())) & can_reach):
                continue  # only exits the player can walk to now (New Bark's east edge is water)
            place = place_label(self.rom_path, *dest)
            visits = self.memory.visits.get(tuple(dest), 0)
            note = (f"→ {place}" + (f", 가 본 곳({visits}회)" if visits else ", 처음 가는 곳")
                    + (", 방금 거기서 왔음" if tuple(dest) == getattr(self, "came_from", None) else "")
                    + self._heard_note(place))
            groups = self.edge_groups(view, side, can_reach)
            for n, tiles in enumerate(groups):
                # one option per part of the next map the edge lands in (Route 10's north edge leads to
                # two parts of Route 9, one of them by the river to the Power Plant)
                label = f"{SIDE_KR[side]} 길로 {place}에 간다" + (f" ({n + 1}번째 길)" if n else "")
                xs = sorted(x if side in ("north", "south") else y for x, y in tiles)
                where_note = (f", {'x' if side in ('north', 'south') else 'y'} {xs[0]}~{xs[-1]} 쪽"
                              if len(groups) > 1 else "")
                options[label] = ("edge", side if len(groups) == 1 else (side, frozenset(tiles)), note + where_note)
        self.note_people(view)
        counts: dict[str, int] = {}
        for p in view.people:
            if not (self.talk_spots(view, p.x, p.y, p.tiles) & can_reach):
                continue
            who = person_label(p.sprite)
            shut = self.memory.__dict__.get("shop_until", {})
            if who == "점원" and any(tuple(m) == tuple(view.map) and self.clock < u for m, u in shut.items()):
                continue  # fixed rule: a clerk whose buy line is set aside is not offered meanwhile (main01
                # answered 아무것도 아닙니다, all its menu then held, 141 times in Azalea's mart)
            counts[who] = counts.get(who, 0) + 1
            verb = "을(를) 살펴본다" if who in OBJECT_LABELS else "에게 말을 건다"
            label = f"{who}{verb}" + (f" ({counts[who]})" if counts[who] > 1 else "")
            heard = self.memory.talked.get((view.map, label))
            note = (f"이미 {heard[0]}번 이야기함. 들은 말: '{heard[1][:24]}'" if heard
                    else "아직 이야기하지 않음")
            if who == "체육관 관장":  # a fact beside the leader: who could not fight now (c905a/c906c met
                # Chuck four times each with fainted Pokémon, back from wild battles at sea)
                mons = [m for m in ram.party(self.emu) if not m.get("egg")]
                down = sum(1 for m in mons if m["hp"] == 0)
                low = sum(1 for m in mons if 0 < m["hp"] * 2 < m["max_hp"])
                if down or low:
                    note += ". 지금 파티: " + ", ".join(x for x in (f"쓰러진 포켓몬 {down}마리" if down else "",
                                                               f"HP가 절반 아래인 포켓몬 {low}마리" if low else "") if x)
                held = self.memory.__dict__.setdefault("leader_held", {})
                if down and leader_step((self.memory.__dict__.get("step") or (0, 0, ""))[2]):
                    since = held.setdefault(tuple(view.map), self.clock)
                    if self.clock - since < 60:
                        continue  # fixed rule: the step's leader is not offered while one of the party has
                        # fainted (c900-c913 met Clair with one to three fainted, 4-7 losses each), for 60
                        # decisions at most (op8n17x, a Gyarados fainted and no visit to heal, went in and out
                        # of Surge's gym 500 decisions without him on offer; a loss heals the party too)
                else:
                    held.pop(tuple(view.map), None)
            options[label] = ("talk", p.map_object, note)  # the map object: stable while structs load
            self.__dict__.setdefault("_talk_pos", {})[(view.map, label)] = (p.x, p.y)
            if who == "포켓몬":  # a Pokémon in the open reacts to the side it is spoken to from:
                del options[label]  # the player picks the side, as with the buttons
                for side, (dx, dy) in DIRECTIONS.items():
                    if (p.x + dx, p.y + dy) not in can_reach:
                        continue
                    side_label = f"{label}: {SIDE_WORD[side]}쪽에서"
                    went = self.memory.__dict__.setdefault("herd", {}).get((view.map, (p.x, p.y), side))
                    options[side_label] = ("talk", (p.map_object, side),
                                           f"지난번 ({p.x},{p.y})에서 이쪽에서 말을 걸자 {went}(으)로 갔다" if went
                                           else f"({p.x},{p.y})에서 이쪽으로는 아직 말을 걸지 않음")
                    self._talk_pos[(view.map, side_label)] = (p.x, p.y)
        sleeper = next((p for p in view.people if p.sprite in big_sprites() and person_label(p.sprite) == "잠만보"), None)
        if sleeper and {"라디오", "확장"} <= ram.pokegear_cards(self.emu) \
                and self.talk_spots(view, sleeper.x, sleeper.y, sleeper.tiles) & can_reach:
            # the Pokégear radio where a sleeping Pokémon blocks the way, as a field move is offered
            # at the terrain it acts on; which station, and what it does, the guide says
            options["포켓기어 라디오를 20.0(포켓몬 피리 방송)에 맞춘다"] = (
                "radio", RADIO_FLUTE, "START ▸ 포켓기어 ▸ 라디오 카드. " + ("지금 나오고 있다" if self.radio_playing()
                                                                     else "지금은 틀지 않았다"))
        for label_h, target_h, note_h in self.heal_options():  # the bag's medicine outside battle (2026-10-03:
            options[label_h] = ("heal_item", target_h, note_h)  # batch e4 met the Elite Four with no way to heal between rooms)
        for town, slot in self.fly_targets(view):  # Fly, as a field move: to a town the player has been to
            # that the guide's step or the dialog names (owner, 2026-10-03: the long walks between towns)
            options[f"공중날기로 {town}에 간다"] = ("fly", (town, slot), f"START ▸ 포켓몬 ▸ 공중날기 ▸ {town}")
        if getattr(self, "strength_map", None) == view.map:  # Strength in use here: boulders can be pushed
            import re as _re

            from demos.pokemon.world import _walkable

            step = self.memory.__dict__.get("step")
            table = {(int(x), int(y)): d for x, y, d in _re.findall(r"\((\d+),(\d+)\) (위|아래|왼쪽|오른쪽)",
                                                                  step[2] if step else "")}
            self._push_table = bool(table)
            self._table_pushes = set()

            for p in view.people:
                if person_label(p.sprite) != "밀 수 있는 바위":
                    continue
                for d, (dx, dy) in DIRECTIONS.items():
                    stand, dest = (p.x - dx, p.y - dy), (p.x + dx, p.y + dy)
                    code = view.code(*dest)
                    # a boulder can go onto floor or down a hole (a pit: Ice Path, Blackthorn
                    # gym), not onto a door or stairs
                    if stand in can_reach and code is not None and _walkable(code) \
                            and dest not in view.blocked_by_people \
                            and (dest not in {(w.x, w.y) for w in view.warps} or code in PIT_CODES):
                        guide = table.get((p.x, p.y))  # the walkthrough's table for this spot, as read
                        if guide:
                            self._table_pushes.add(f"바위({p.x},{p.y})를 {SIDE_WORD[d]}쪽으로 민다")
                        options[f"바위({p.x},{p.y})를 {SIDE_WORD[d]}쪽으로 민다"] = (
                            "push", (p.map_object, d), f"바위는 ({dest[0]},{dest[1]})로 간다"
                            + (f". 공략집 표에서 ({p.x},{p.y})의 바위는 {guide}" if guide else ""))
        px, py = view.player
        bag = self.bag_snapshot()
        read = self.memory.__dict__.setdefault("sign_bag", {})
        asks = self.memory.__dict__.setdefault("interactive", set())

        locked = self.memory.__dict__.setdefault("locked_signs", {})

        def fresh(label):  # not read yet; read before the bag held what it holds now (a locked
            key = (view.map, label)  # door and its key); or it asked something (a switch); or a door
            # that said it was locked, with words heard since (a password: k6 had both of the
            # hideout's and never tried the boss room's door again)
            return key not in self.memory.talked or read.get(key) != bag or key in asks \
                or (key in locked and len(self.memory.pages) - locked[key] >= 4)

        step_text = (self.memory.__dict__.get("step") or (0, 0, ""))[2]
        unread = sorted((abs(x - px) + abs(y - py), x, y) for x, y, kind in view.signs
                        if (kind < 7 or f"({x},{y})" in step_text)  # 7+: hidden items, copies; a hidden
                        # item the guide's step points at by its tile is a place to look (the machine part)
                        and self._adjacent(can_reach, x, y) and fresh(f"({x},{y})의 물건을 살펴본다"))
        kinds = {(x, y): kind for x, y, kind in view.signs}
        for _, x, y in unread[:3]:  # the three nearest signs not read yet
            label = f"({x},{y})의 물건을 살펴본다"
            heard = self.memory.talked.get((view.map, label))
            options[label] = ("sign", (x, y, kinds[(x, y)]),
                              f"지난번에 살펴봤을 때: '{heard[1][-70:]}'" if heard else "표지판이나 물건")
        # terrain that answers when examined (the game then asks whether to use Cut, Surf...)
        FEATURES = {0x12: "자를 수 있을 것 같은 나무", 0x29: "물", 0x24: "소용돌이", 0x33: "폭포"}
        found: dict[int, list] = {}
        for y in range(view.height):
            for x in range(view.width):
                code = view.code(x, y)
                if code in FEATURES and self._adjacent(can_reach, x, y):
                    found.setdefault(code, []).append((abs(x - px) + abs(y - py), x, y))
        from demos.pokemon.world import WATER_CODES

        if view.code(px, py) in WATER_CODES:  # already surfing: water the player can swim to is not
            found = {c: [t for t in v if c not in WATER_CODES or (t[1], t[2]) not in can_reach]  # something to
                     for c, v in found.items()}  # examine; water beyond a strip of land still is
            found = {c: v for c, v in found.items() if v}
        water_spots = [t for c in WATER_CODES for t in found.pop(c, [])]
        if water_spots:  # one spot per body of water, nearest first (Route 27: water, land, water)
            body: set = set()
            nearest = []
            for _, x, y in sorted(water_spots):
                if (x, y) in body:
                    continue
                nearest.append((_, x, y))
                stack, seen = [(x, y)], {(x, y)}
                while stack:
                    cx, cy = stack.pop()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if (nx, ny) not in seen and view.code(nx, ny) in WATER_CODES:
                            seen.add((nx, ny))
                            stack.append((nx, ny))
                body |= seen
            found[0x29] = nearest[:3]
        for code, spots in found.items():  # the two nearest of each kind (three bodies of water)
            if code == 0x33:  # a waterfall is climbed from below, facing up
                spots = [t for t in spots if (t[1], t[2] + 1) in can_reach] or spots
            for n, (_, x, y) in enumerate(sorted(spots)[:3 if code == 0x29 else 2]):
                label = f"{FEATURES[code]}을(를) 살펴본다" + (f" ({n + 1})" if n else "")
                options[label] = ("sign", (x, y, 1) if code == 0x33 else (x, y), f"({x},{y})")
                # the loop rules count a field move at the same spot only (Route 27 is water,
                # land, water, land: Surf again at each strip)
                self.__dict__.setdefault("_talk_pos", {})[(view.map, label)] = (x, y)
        party = ram.party(self.emu)
        known = {mv for m in party for mv in m["moves"]}
        failed = self.declined_now()
        for hm in ram.hms(self.emu):
            move = ram.HM_MOVES[hm]
            if move not in known and any(self.can_learn(m["species"], hm) and (hm, m["species"]) not in failed
                                         for m in party if not m["egg"]):
                name = B.move_names(self.rom_path)[move - 1]
                options[f"비전머신{hm:02d}({name})을(를) 포켓몬에게 가르친다"] = (
                    "teach", hm, f"가방에 있다. 가르치면 밖에서 {name}을(를) 쓸 수 있다")
        if ram.read(self.emu, ram.NUM_ITEMS) >= 20 and any("더 이상 도구를 지닐 수 없" in p for p in self.memory.recent_pages(8)):
            options["가방의 도구 하나를 버린다"] = ("toss", None, "도구 포켓이 가득 차서 새 도구를 가질 수 없다")
        party_now = ram.party(self.emu)
        pcs = [(x, y) for y in range(view.height) for x in range(view.width) if view.code(x, y) == 0x93]
        step_now = self.memory.__dict__.get("step")
        if len(party_now) == 6 and pcs and (pcs[0][0], pcs[0][1] + 1) in can_reach and room_step(step_now):
            # a Pokémon Center's PC: a full party can leave one here to make room (the guide's catch)
            options["컴퓨터에 포켓몬 한 마리를 맡긴다"] = ("deposit", pcs[0], "파티가 6마리다. 맡긴 포켓몬은 나중에 데려올 수 있다")
        # the parts of this map not yet seen: people and things stand off screen until the player
        # walks near them (Lance on the Lake of Rage's shore); walking there is an action
        seen = self.memory.__dict__.setdefault("seen_spots", {}).setdefault(view.map, set())
        seen.add(view.player)
        unseen = [t for t in can_reach if all(max(abs(t[0] - x), abs(t[1] - y)) > 4 for x, y in seen)]
        if unseen:
            far = min(unseen, key=lambda t: abs(t[0] - view.player[0]) + abs(t[1] - view.player[1]))
            options["이 곳의 아직 못 본 쪽으로 걸어간다"] = ("explore", far, f"({far[0]},{far[1]}) 쪽, 화면에 들어온 적 없는 곳")
        # a tile the guide's step names on this map, in a sentence that names this place: walking
        # there is an action (c904b lost to the hideout's B2F executive and, his door already open,
        # had no way back in to him at (14,11) but the stairs, 400 decisions)
        import re as _re2

        here_label = place_label(self.rom_path, *view.map)
        names = {here_label} | ({here_label.split(" ", 1)[1]} if here_label.count(" ") >= 2 else set())
        warps_at = {(w.x, w.y) for w in view.warps}
        tiles = []
        for sentence in step_text.split(". "):
            if any(n in sentence for n in names):
                tiles += [(int(a), int(b)) for a, b in _re2.findall(r"\((\d+),(\d+)\)", sentence)]
        reached = self.memory.__dict__.setdefault("guide_tiles_reached", set())  # a tile stood on, on this
        key = (tuple((step_now or (None, None))[:2]), tuple(view.map))  # step, is not offered again (op7n10z
        if view.player in tiles:  # surfed from Pallet's (4,13), walked back to it from the water: 19 of 266 decisions)
            reached.add(key + (view.player,))
        for t in [t for t in dict.fromkeys(tiles) if t in can_reach and t != view.player and t not in warps_at
                  and key + (t,) not in reached and not any(f"({t[0]},{t[1]})" in k for k in options)][:4]:
            options[f"공략집에 나온 ({t[0]},{t[1]}) 칸으로 걸어간다"] = ("explore", t, "지금 할 일에 나온 칸")
        grass = {(x, y) for y in range(view.height) for x in range(view.width)
                 if view.code(x, y) in GRASS_CODES} & can_reach
        if grass:
            times = self.memory.grass.get(view.map, 0)
            options["풀숲을 걸으며 야생 포켓몬을 만난다"] = (
                "grass", grass, "야생 포켓몬과 싸우게 된다. 레벨을 올리거나 포켓몬을 잡을 수 있다"
                + (f". 이 곳에서 이미 {times}번 함" if times else ""))
        from demos.pokemon.world import WATER_CODES as _WATER

        water = {(x, y) for y in range(view.height) for x in range(view.width)
                 if view.code(x, y) in _WATER} & can_reach if view.code(*view.player) in _WATER else set()
        if water:  # surfing: water has wild Pokémon too (Poliwag on Route 44)
            times = self.memory.grass.get(view.map, 0)
            options["물 위를 돌아다니며 야생 포켓몬을 만난다"] = (
                "grass", water, "물에 사는 야생 포켓몬과 싸우게 된다. 포켓몬을 잡을 수 있다"
                + (f". 이 곳에서 이미 {times}번 함" if times else ""))
        step_now = self.memory.__dict__.get("step")
        here_name = place_label(self.rom_path, *view.map)
        import re

        from demos.pokemon.labels import map_constant

        cave = re.search(r"WELL|CAVE|MOUNT_|ICE_PATH|WHIRL_ISLAND|TOHJO_FALLS|VICTORY_ROAD|DRAGONS_DEN|"
                         r"TUNNEL|BURNED_TOWER|SPROUT_TOWER|TIN_TOWER|SEAFOAM", map_constant(*view.map))
        if cave and not grass and not water and step_now and "잡" in step_now[2] and here_name \
                and (here_name in step_now[2] or here_name.split(" ", 1)[-1] in step_now[2]):
            # a cave the step catches in (the Slowpoke Well): its floor has wild Pokémon, and
            # walking it is how to meet them (final88 went in and out of the well 37 times)
            times = self.memory.grass.get(view.map, 0)
            floor = set(can_reach) - {(w.x, w.y) for w in view.warps}  # not the ladder out: pacing onto
            # it left the well at once (the a6bdb92 runs walked "in the well" 100 times and met nothing)
            options["이 곳을 걸어 다니며 야생 포켓몬을 만난다"] = (
                "grass", floor, "이 곳에 사는 야생 포켓몬과 싸우게 된다. 포켓몬을 잡을 수 있다"
                + (f". 이 곳에서 이미 {times}번 함" if times else ""))
        # links out of this map the player cannot walk to from here (a tree, a person, a story
        # gate): a fact the Pokégear-map directions leave out until they can be reached again
        offered = {tuple(o[1].to) if o[0] == "warp" else tuple(view.connections[o[1][0] if isinstance(o[1], tuple) else o[1]])
                   for o in options.values() if o[0] in ("warp", "edge")}
        every = {tuple(w.to) for w in view.warps} | {tuple(d) for d in view.connections.values()}
        closed = {c for c in self.memory.__dict__.setdefault("closed", set()) if c[0] != view.map}
        import re

        usable = self.abilities()
        field_move = any(k.startswith(word) and name in usable for k in options
                         for word, name in (("물을", "surf"), ("자를 수 있을", "cut"), ("소용돌이", "whirlpool"),
                                            ("폭포", "waterfall")))
        if re.search(r"\d+층", place_label(self.rom_path, *view.map)) or field_move:
            # a floor of a building can be split (the Olivine lighthouse's 5F): which stairs reach
            # which part is for walking, not for the map's links; and water or a tree the player
            # has the HM for may lead to the links not reached on foot
            self.memory.closed = closed
        else:
            self.memory.closed = closed | {(view.map, d) for d in every - offered if self.link_in_my_area(view, d)}
        if SCREEN:
            options = self.screen_only(view, can_reach, options)
        else:  # every option's tile, said in its description and logged (where on the map it is)
            px, py = view.player
            self._coords = {}
            for k, v in options.items():
                tiles = self.option_tiles(view, v[0], v[1])
                if tiles:
                    self._coords[k] = min(tiles, key=lambda t: abs(t[0] - px) + abs(t[1] - py))
        return options

    def route_hint(self, view, targets, areas=None) -> str:
        """The maps on the shortest way from here to the destination (the Pokégear map's geography,
        with the field moves the party can use and the ways found closed left out)."""
        from demos.pokemon.maps import TILESET_TABLE, area_distances, region_graph

        if self.rom_path not in TILESET_TABLE or not targets:
            return ""
        ab = self.abilities()
        closed = frozenset(self.memory.__dict__.get("closed", set()))
        only = {}
        for m, a in areas or ():
            only.setdefault(m, set()).add(a)
        try:
            dist = area_distances(self.rom_path, set(targets), ab, closed, only=only or None)
            links = region_graph(self.rom_path, ab)[1]
        except Exception:  # noqa: BLE001 - a hint, never a reason to stop
            return ""
        here = [(view.map, a) for a in self.player_areas(view) if (view.map, a) in dist]
        if not here:
            return ""
        cur = min(here, key=lambda a: dist[a])
        maps, seen = [view.map], {cur}
        while dist[cur] > 0 and len(maps) < 10:
            nxt = next((b for b in links.get(cur, ()) if b in dist and b not in seen
                        and dist[b] + (0 if b[0] == cur[0] else 1) == dist[cur]), None)
            if nxt is None:
                break
            seen.add(nxt)
            cur = nxt
            if cur[0] != maps[-1]:
                maps.append(cur[0])
        names = list(dict.fromkeys(place_label(self.rom_path, *m) for m in maps))
        return " → ".join(names) if len(names) > 1 else ""

    def option_tiles(self, view, kind: str, target) -> set | None:
        """Where an option acts: the tiles it walks to or faces; None for one done in place (a menu)."""
        from demos.pokemon.nav import edge_tiles

        if kind == "warp":
            return {(target.x, target.y)}
        if kind == "edge":
            return set(target[1]) if isinstance(target, tuple) else set(edge_tiles(view, target))
        if kind == "talk":
            obj = target[0] if isinstance(target, tuple) else target
            person = next((q for q in view.people if q.map_object == obj), None)
            return set(person.tiles) if person is not None else None
        if kind == "sign" or kind == "explore" or kind == "deposit":
            return {tuple(target[:2])}
        if kind == "grass":
            return set(target)
        if kind == "push":
            person = next((q for q in view.people if q.map_object == target[0]), None)
            return {(person.x, person.y)} if person is not None else None
        return None

    def screen_only(self, view, can_reach: set, options: dict) -> dict:
        """The options whose place is on the screen (10 x 9 tiles, the player at the 5th column and
        row), and for each direction the reachable tile furthest that way on the screen: walking
        further is one screen at a time, Bobcat's choice each time. A place seen on screen before
        is named with the direction it lies in, as a player remembers it; menus stay as they are."""
        px, py = view.player

        def on_screen(t):
            return px - 4 <= t[0] <= px + 5 and py - 4 <= t[1] <= py + 4

        out = {}
        self._coords = {}
        for k, v in options.items():
            tiles = self.option_tiles(view, v[0], v[1])
            if tiles is None:
                out[k] = v
                continue
            shown = sorted((t for t in tiles if on_screen(t)), key=lambda t: abs(t[0] - px) + abs(t[1] - py))
            if not shown or (v[0] == "explore" and k == "이 곳의 아직 못 본 쪽으로 걸어간다"):
                continue  # (off the screen; and the unseen part is reached by walking to the screen's edge)
            if v[0] == "grass":
                v = (v[0], {t for t in v[1] if on_screen(t)}, v[2])
            out[k] = v
            self._coords[k] = shown[0]
        # the doors and ways out of this map off the screen, by the direction they lie in: what the
        # map shows a player (all six screen-only test games went in and out of the house at the start,
        # the lab off the screen to the east)
        remembered = [(k, min(ts, key=lambda t: abs(t[0] - px) + abs(t[1] - py)))
                      for k, v in options.items() if v[0] in ("warp", "edge") and k not in out
                      for ts in [self.option_tiles(view, v[0], v[1]) or {(px, py)}]]
        for side, (dx, dy) in DIRECTIONS.items():
            ahead = [t for t in can_reach if on_screen(t) and (t[0] - px) * dx + (t[1] - py) * dy >= 2]
            if not ahead:
                continue
            far = max(ahead, key=lambda t: ((t[0] - px) * dx + (t[1] - py) * dy,
                                            -abs((t[0] - px) * dy) - abs((t[1] - py) * dx)))
            word = {"up": "북", "down": "남", "left": "서", "right": "동"}[side]
            # a place lies this way when this is its main direction from the player
            there = [k2.removesuffix("(으)로 간다").removesuffix("에 간다").split(" (")[0]
                     for k2, t in sorted(remembered, key=lambda r: abs(r[1][0] - px) + abs(r[1][1] - py))
                     if (t[0] - px) * dx + (t[1] - py) * dy > 0
                     and abs((t[0] - px) * dx + (t[1] - py) * dy) >= abs((t[0] - px) * dy) + abs((t[1] - py) * dx)]
            there = list(dict.fromkeys(there))[:3]
            label = f"{word}쪽 화면 끝 ({far[0]},{far[1]})까지 걷는다"
            out[label] = ("explore", far, "화면 끝까지 걸어가 다음 화면을 본다"
                          + (f". 그쪽에 있는 곳: {', '.join(there)}" if there else ""))
            self._coords[label] = far
        return out

    def _heard_note(self, place: str) -> str:
        hits = [h for h in self.memory.heard if h in place or place.split(" ")[0] == h]
        return f", 대화에서 들은 곳({hits[-1]})" if hits else ""

    @staticmethod
    def _people_places() -> set[str]:
        from demos.pokemon.labels import SPECIAL_MAPS

        return {label.removesuffix(" 집") for label in SPECIAL_MAPS.values()}

    def _note_places(self, spoken: list[tuple[str, str | None]]) -> None:
        from demos.pokemon.labels import PLACE_ALIASES
        from demos.pokemon.maps import landmark_names

        people_places = self._people_places()
        for page, speaker in spoken:
            for word, place in PLACE_ALIASES.items():
                if word in page:
                    if place in self.memory.heard:
                        self.memory.heard.remove(place)
                    self.memory.heard.append(place)
            for name in list(landmark_names(self.rom_path)[1:]) + sorted(people_places):
                # "야돈 우물" is also said "야돈의 우물" (the possessive the ROM's name leaves out)
                forms = {name, name.replace(" ", "의 ", 1)} if name and " " in name else {name}
                if name and any(f in page for f in forms):
                    if name in self.memory.heard:
                        self.memory.heard.remove(name)
                    self.memory.heard.append(name)
                    self.memory.heard_where[name] = (len(self.memory.pages), page, speaker)

    def _ask_goal(self, spoken: list[tuple[str, str | None]]) -> bool:
        """After a story conversation that names places or comes from someone with a place of
        their own (공박사), Bobcat reads it and says where it asks the player to go next, or
        nowhere. The harness lists only the places the conversation named and the speaker's
        place; the answer is the goal shown in later states until that place is reached."""
        story = [(p, who) for p, who in spoken if not any(x in p for x in ROUTINE_PHRASES)]
        text = " ".join(p for p, _ in story)
        asked = self.__dict__.setdefault("_goal_asked", set())
        if not story or text in asked:  # the same words again (a person repeating): same answer
            return False
        asked.add(text)
        here = place_label(self.rom_path, *ram.position(self.emu)["map"])
        people_places = self._people_places()
        candidates: dict[str, tuple[str, str | None, str]] = {}
        def said(name, page):
            return name in page or (" " in name and name.replace(" ", "의 ", 1) in page)

        for name in sorted(set(self.memory.heard) | set(self.memory.heard_where), key=len, reverse=True):
            if said(name, text) and not any(name in c for c in candidates.values()):
                page, who = next((p, w) for p, w in reversed(story) if said(name, p))
                candidates[f"{name}에 간다"] = (name, who, page)
        for page, who in reversed(story):
            base = (who or "").removesuffix("(전화)")
            if base in people_places and f"{base}에 간다" not in candidates:
                candidates[f"{base}에 간다"] = (base, who, page)
        if not candidates:
            return False
        convo, last = [], object()
        for page, who in story:  # the speaker written once per turn, as on screen
            convo.append((f"{who}: " if who and who != last else "") + page)
            last = who
        state = f"[지금] {here}"
        chapter = self.guide_chapter()
        if chapter:
            names = self.item_names()
            keys = [names[i - 1] for i in ram.key_items(self.emu) if 0 < i <= len(names)]
            if keys:
                state += "\n[가방의 중요한 도구] " + ", ".join(keys)
            state += f"\n[공략집: 배지 {ram.badges(self.emu)}개일 때]\n{chapter.strip()}"
        if self.memory.goal:
            # keep or change: the words that set the goal and the words just heard, side by side
            place, who, quote = self.memory.goal
            state += f"\n[지금 목표를 정한 말] {place} — " + (f"{who}: '{quote}'" if who else f"'{quote}'")
            state += "\n[방금 대화] " + " / ".join(convo)
            keep = f"목표를 그대로 둔다({place})"
            options = {keep: ""}
            change = {f"목표를 바꾼다: {v[0]}": k for k, v in candidates.items() if v[0] != place}
            if not change:
                return False
            options.update({k: ("지금 있는 곳" if candidates[v][0] in here else "") for k, v in change.items()})
            label = self.ask("goal", state, "방금 대화 때문에 목표를 바꿔야 하는지 고른다. 방금 대화에서 누가 "
                             "나에게 다른 곳으로 가라고 부탁하거나 오라고 했을 때만 바꾼다.", options)
            label = change.get(label)
        else:
            state += "\n[대화] " + " / ".join(convo)
            options = {k: ("지금 있는 곳" if v[0] in here else "") for k, v in candidates.items()}
            options["가라는 곳 없음"] = "이 대화는 다음에 갈 곳을 말하지 않는다"
            label = self.ask("goal", state, "이 대화를 듣고, 내가 다음에 가야 할 곳 하나를 고른다.", options)
        if label in candidates and list(candidates[label]) != self.memory.goal:
            self.memory.goal = list(candidates[label])
            self.memory.actions.append(f"(목표: {candidates[label][0]})")
            return True
        return False

    @staticmethod
    def _adjacent(tiles: set, x: int, y: int) -> bool:
        return any((x + dx, y + dy) in tiles for dx, dy in DIRECTIONS.values())

    @staticmethod
    def talk_spots(view, x: int, y: int, body: set | None = None) -> set:
        """Tiles to talk from: next to the person, or two away across a counter (nurses, clerks);
        all around a big one (`body`: Vermilion's Snorlax fills two by two)."""
        body = body or {(x, y)}
        spots = set()
        for bx, by in body:
            for dx, dy in DIRECTIONS.values():
                spots.add((bx + dx, by + dy))
                if view.code(bx + dx, by + dy) in (0x90, 0x98):  # COLL_COUNTER
                    spots.add((bx + 2 * dx, by + 2 * dy))
        return spots - body

    @staticmethod
    def facing(x: int, y: int, body: set) -> str | None:
        """The way to face from (x, y) to talk to someone on `body`: next to it, else across a counter."""
        return next((d for d, (dx, dy) in DIRECTIONS.items() if (x + dx, y + dy) in body), None) \
            or next((d for d, (dx, dy) in DIRECTIONS.items() if (x + 2 * dx, y + 2 * dy) in body), None)

    def can_learn(self, species: int, hm: int) -> bool:
        """Whether the species can learn the HM, from its base data's TM/HM bits in the ROM (TM01-TM50,
        then HM01-HM07: bit 50 + n - 1, eight bytes from offset 24)."""
        idx = 50 + hm - 1
        return bool(self.rom[B.BASE_STATS + (species - 1) * 32 + 24 + idx // 8] >> (idx % 8) & 1)

    def declined_now(self) -> set:
        """HM and species pairs Bobcat declined to learn on this step (shadow132g taught Whirlpool to a
        Mantine with four moves 263 times, declining to forget one each time)."""
        step = tuple(self.memory.__dict__.get("step") or ())
        out = {k for k, v in self.memory.__dict__.get("teach_declined", {}).items() if v == step}
        # and an HM tried 5 times on this step without anyone learning it is not offered again on it
        for (hm, at), n in self.memory.__dict__.get("teach_count", {}).items():
            if at == step and n >= 5:
                out |= {(hm, m["species"]) for m in ram.party(self.emu)}
        return out

    def teach_now(self, state: str, options: dict) -> str | None:
        """The guide's step says to teach an HM the bag holds and someone may learn it: whether to
        teach it now is asked on its own (a Noul), at most once every 20 decisions per HM (shadow93d
        pushed the Blackthorn gym's boulders 1,400 times with Whirlpool to teach)."""
        import re

        step = self.memory.__dict__.get("step")
        if not step or "가르" not in step[2]:
            return None
        named = {int(n) for n in re.findall(r"비전머신0(\d)", step[2])}
        asked = self.__dict__.setdefault("_teach_asked", {})
        for label, (kind, hm, _) in options.items():
            if kind != "teach" or hm not in named or self.clock - asked.get(hm, -99) < 20:
                continue
            asked[hm] = self.clock
            started = time.perf_counter()
            answers, tokens, status = self.policy.ask_many(state, {"teach": {
                "type": "noul", "instructions": f"공략집의 지금 할 일로 보아 지금 {label.split('을(를)')[0]}을(를) "
                                                "포켓몬에게 가르쳐야 하는가?"}})
            p = float((answers.get("teach") or {}).get("noul") or 0.0)
            chosen = "가르친다" if p >= 0.5 else "가르치지 않는다"
            self.decisions.append(Decision("teach_now", ["가르친다", "가르치지 않는다"], chosen, p, tokens,
                                           (time.perf_counter() - started) * 1000, status))
            if self.log_path:
                with self.log_path.open("a") as f:
                    f.write(json.dumps({"t": time.time(), "kind": "teach_now", "chosen": chosen, "p": p,
                                        "tokens": tokens, "ms": 0, "n_options": 2, "status": status,
                                        "map": list(ram.position(self.emu)["map"]), "frames": self.emu.frames,
                                        "hm": hm, **self.row_extra()}, ensure_ascii=False) + "\n")
            if p >= 0.5:
                return label
        return None

    def step_place_entered(self, step: tuple) -> bool:
        """The player stands, for the first time on this step, in a place the step's text names."""
        here = place_label(self.rom_path, *ram.position(self.emu)["map"])
        looked = self.__dict__.setdefault("_step_places_looked", set())
        if not here or here not in step[2] or (step[:2], here) in looked:
            return False
        looked.add((step[:2], here))
        return True

    def overworld_decision(self) -> None:
        self._conv_answers = []  # a new action starts a new conversation
        keys = sorted(ram.key_items(self.emu))
        if self.memory.__dict__.get("talk_keys") != keys:  # a key item gained or given: people may
            self.memory.__dict__["talk_keys"] = keys  # have something new to say (five games held the
            self.memory.talked = {}  # Power Plant's part, Bobcat's top action the manager at 0.6-0.8,
            # and the rule for one who repeats himself sent them back out, 300 decisions)
        if self.memory.__dict__.get("unaffordable") and tuple(self.memory.__dict__.get("unaffordable_map") or ()) \
                != tuple(ram.position(self.emu)["map"]):  # out of the shop: what it could not pay for is
            self.memory.__dict__["unaffordable"] = set()  # offered again next visit (op7n12 kept 몬스터볼
            # off Azalea's list on every visit after, on 541 money, marked when a dropped press bought 목탄)
        step = self.memory.__dict__.get("step")
        looked = self.memory.__dict__.get("step_looked", (self.clock, 0))
        if self.walkthrough and (step is None or step[0] != ram.badges(self.emu)):
            self.ask_step()  # a new chapter (a badge was won) or none chosen yet
        elif self.walkthrough and (self.memory.__dict__.get("win_count", 0) > looked[1]
                                   or self.clock - looked[0] >= 150):
            self.ask_step()  # a trainer beaten since the last look, or long on this step: look again
            # (the Slowpoke Well was cleared in battle, with no conversation after it)
        elif self.walkthrough and step and self.step_place_entered(step):
            self.ask_step()  # a place the step names, just entered: look now (the ship's step ends at
            # Vermilion's port; its arrival was read on board, op7n03x walked off with the step unturned
            # and took the ship back to Olivine, eight games on board for hours)
        if LEAD and self.lead_due():
            self.ask_lead()
            return
        options = self.overworld_options()
        here = read_map(self.emu).map
        if self.intent and self.intent[2] == here and self.intent[0] in options and self.intent[1] > 0:
            # carry on with the exit Bobcat chose before a wild battle cut the walk short
            label, left, _ = self.intent
            self.intent = (label, left - 1, here)
            self.continued += 1
            self.execute(options[label])
            return
        self.intent = None
        grass_run = 0
        for past in reversed(self.memory.actions):
            if past != "풀숲을 걸으며 야생 포켓몬을 만난다":
                break
            grass_run += 1
        if grass_run >= 30:  # fixed rule: at most 30 walks in the grass in a row, then something else
            options.pop("풀숲을 걸으며 야생 포켓몬을 만난다", None)
        visit = (tuple(here), self.memory.visits.get(tuple(here), 0))
        trail = self.memory.__dict__.setdefault("ow_trail", [])
        pos_now = (ram.position(self.emu)["x"], ram.position(self.emu)["y"])
        aside = self.memory.__dict__.setdefault("back_and_forth", {})
        for key_v in [kv for kv, v in aside.items() if not isinstance(v, tuple)]:
            aside[key_v] = (aside[key_v], self.clock + 60)  # (an older save's: from now)
        for key_v in [kv for kv, v in aside.items() if v[1] <= self.clock]:
            del aside[key_v]  # a set-aside lasts 60 decisions (k6b had Dragon's Den's only way north
            # set aside for the visit, which could then never end)
        for k in aside.get(visit, (set(), 0))[0]:
            if any(v[0] in ("warp", "edge") or k2.split("을(를) 살펴본다")[0] in ("물", "소용돌이", "폭포")
                   for k2, v in options.items() if k2 != k):
                options.pop(k, None)  # never the only way on
        if len(trail) >= 6 and len({t[2] for t in trail[-6:]}) == 1 and {t[0] for t in trail[-6:]} == {visit} \
                and len({t[1] for t in trail[-6:]}) <= 2 and trail[-1][2] in options \
                and options[trail[-1][2]][0] != "grass":  # (walking in the grass to train is meant to)
            # fixed rule: the same action taken six times in a row from two spots in turn only goes back
            # and forth (kc16 surfed across one strip of Cerulean's gym pool 290 times): set aside here
            # for this visit, and said in the requests
            label_bf = trail[-1][2]
            entry = aside.get(visit, (set(), 0))
            aside[visit] = (entry[0] | {label_bf}, self.clock + 60)
            options.pop(label_bf, None)
            self.note_failure(f"{label_bf}: 왔다 갔다만 함")
            trail.clear()
        # two maps in turn: the same exit out of each, eight actions in a row (the Kanto shadows went
        # between Route 9 and Route 10's north part 300 times): the exit back is set aside on this map
        # for the step (said in the requests)
        since = self.memory.__dict__.setdefault("blocked_since", self.clock)
        if not self.memory.blocked and not self.memory.__dict__.get("transient_tries"):
            self.memory.__dict__["blocked_since"] = self.clock
        elif self.clock - since >= 300:  # fixed rule: ways that failed are tried again after 300
            self.memory.blocked = {}  # decisions (a gym step never changes the step: s610 had Route
            self.memory.__dict__["transient_tries"] = {}  # 30's way north set aside for good)
            self.memory.__dict__["blocked_since"] = self.clock
            self.memory.actions.append("(막혔던 길을 다시 시도)")
        step_key = tuple(self.memory.__dict__.get("step") or ())
        crossed = self.memory.__dict__.setdefault("ping_pong", {})
        now_n = self.clock
        for key, val in list(crossed.items()):
            if not isinstance(val, tuple):  # (an older save's set-aside: from now)
                crossed[key] = (set(val), now_n + 60)
        for key in [key for key, val in crossed.items() if val[1] <= now_n]:
            del crossed[key]  # a set-aside lasts 60 decisions (final354 had the underground's door set
            # aside for the step and was shut in with the Game Corner's)
        for k in (crossed.get((tuple(here), step_key)) or (set(), 0))[0]:
            if any(v[0] in ("warp", "edge") for k2, v in options.items() if k2 != k):
                options.pop(k, None)
        last8 = trail[-8:]
        if len(last8) == 8 and len({t[0][0] for t in last8}) == 2 \
                and all(len({t[2] for t in last8 if t[0][0] == m}) == 1 for m in {t[0][0] for t in last8}) \
                and all(a[0][0] != b[0][0] for a, b in zip(last8, last8[1:], strict=False)):
            back = next((t[2] for t in reversed(last8) if t[0][0] == tuple(here)), None)
            if back in options and any(v[0] in ("warp", "edge") for k, v in options.items() if k != back):
                # (never the only way out: kc21 had the Route 10 Pokémon Center's door set aside)
                entry = crossed.get((tuple(here), step_key))
                entry = entry if isinstance(entry, tuple) else (set(), 0)
                crossed[(tuple(here), step_key)] = (entry[0] | {back}, now_n + 60)
                options.pop(back, None)
                self.note_failure(f"{back}: 두 곳 사이를 오가기만 함")
                trail.clear()
        if self.memory.__dict__.get("climbed") == (tuple(here), self.memory.visits.get(tuple(here), 0)):
            # fixed rule: a waterfall climbed on this visit to a map is not offered again on it (facing
            # one from below means going back down; sh8 climbed Tohjo Falls' west waterfall 50 times)
            for k in [k for k in options if k.startswith("폭포을(를) 살펴본다")]:
                options.pop(k)
        if not options:
            self.memory.actions.append("할 수 있는 행동이 없음")
            self.emu.step(60)
            return
        streak = 0
        for past in reversed(self.memory.actions):
            if past != self.memory.actions[-1]:
                break
            streak += 1
        descriptions = {}
        for k, v in options.items():
            d = v[2]
            times = self.memory.blocked.get((here, k), 0)
            if times:
                d += f". 가려 했지만 막혀서 못 감({times}회)"
            if self.memory.actions and k == self.memory.actions[-1]:
                d += f". 방금 {streak}번 연속으로 한 행동"
            if k in getattr(self, "_coords", {}) and "화면 끝" not in k:
                d = f"({self._coords[k][0]},{self._coords[k][1]}) 칸. " + d  # where it is on the map
            descriptions[k] = d
        from demos.pokemon.tui import keys_text

        view_now = read_map(self.emu)
        self._planned = {}
        for k, v in options.items():
            plan = self.planned_keys(view_now, v)
            if plan is not None:  # (a long walk: its first turns and how many presses in all)
                self._planned[k] = (keys_text(plan, 5) + (f" ({len(plan)}번)" if len(plan) > 8 else "")) if plan else "제자리"
        state = self.base_state()
        if ASCII_MAP:
            state += "\n" + ascii_map(read_map(self.emu), options, None)
        instructions = "지금 할 행동 하나를 고른다. 안내와 최근 대화를 보고 이야기를 진행한다."
        label = self.teach_now(state, options) if hasattr(self.policy, "ask_many") else None
        if label is None and hasattr(self.policy, "ask_many"):
            label = self.ask_goal_and_action(state, instructions, options, descriptions)
        elif label is None:
            label = self.ask("overworld", state, instructions, descriptions)
        self.memory.actions.append(label)
        trail.append((visit, pos_now, label))
        del trail[:-8]
        if options[label][0] in ("warp", "edge", "talk", "sign"):  # a walk a wild battle can cut
            self.intent = (label, 5, here)  # short (a whirlpool across the Dragon's Den lake)
        if options[label][0] == "grass":
            here = read_map(self.emu).map
            self.memory.grass[here] = self.memory.grass.get(here, 0) + 1
        before = len(self.memory.pages)
        start_map = read_map(self.emu).map
        start_pos = (ram.position(self.emu)["x"], ram.position(self.emu)["y"])
        asked = len(self.decisions)
        walked = self.execute(options[label]) or {}
        from demos.pokemon.screen import text_box

        # the way did not lead out: no path, or the exit was reached and nothing happened. A
        # person in the way, a battle or a scene that speaks is not this (it may be open next time)
        transient = walked.get("result") in ("blocked", "interrupted", "too_far")
        if transient and options[label][0] in ("warp", "edge") and ram.position(self.emu)["map"] == start_map \
                and walked.get("result") != "interrupted" and B.read_battle(self.emu) is None:
            # (an interruption is a script or words: a wild battle starts as a script before its RAM
            # is set, and s610's two walks north out of Route 30 cut short that way set the only way back aside)  # (a wild battle on the way is not the way failing: c604
            # stood one step from Mt. Silver's third room for an hour, the exit set aside after five)
            tries = self.memory.__dict__.setdefault("transient_tries", {})  # a person in the way can move;
            key = (start_map, label)  # five cut-short walks in a row to the same exit are a way that is
            tries[key] = tries.get(key, 0) + 1  # not there (final82 walked at the hideout's B1F stairs 150 times)
            transient = tries[key] < 5
        elif options[label][0] in ("warp", "edge"):
            self.memory.__dict__.setdefault("transient_tries", {}).pop((start_map, label), None)
        import re as _re

        inside = _re.match(r"이곳의 다른 곳\((\d+),(\d+)\)", label)  # a warp within this map: it led
        pos = ram.position(self.emu)  # on if the player is where it lands (the map stays the same)
        arrived = bool(inside) and abs(pos["x"] - int(inside[1])) + abs(pos["y"] - int(inside[2])) <= 2
        field = label.split("을(를) 살펴본다")[0] in ("물", "자를 수 있을 것 같은 나무", "소용돌이", "폭포")
        if field and pos["map"] == start_map and (pos["x"], pos["y"]) == start_pos and len(self.decisions) == asked \
                and len(self.memory.pages) == before and B.read_battle(self.emu) is None:
            # (a prompt answered no is not a field move that did nothing: final194's Surf on Route 27
            # was set aside that way and it could not go east)
            # water or a tree where the field move did nothing: no move, no words (final84's test at
            # Mount Mortar's waterfall basin chose it 60 times); it fails like an exit that failed
            key = (start_map, label)
            self.memory.blocked[key] = self.memory.blocked.get(key, 0) + 1
            self.note_failure(f"{label}: 아무 일도 일어나지 않음")
        if OUTCOMES:  # the owner's idea (2026-09-30), an experiment: what each action led to
            if B.read_battle(self.emu) is not None:
                result = "배틀이 시작됨"
            elif pos["map"] != start_map:
                result = f"{place_label(self.rom_path, *pos['map'])}에 도착함"
            elif len(self.memory.pages) > before:
                result = f"'{self.memory.pages[before][:40]}'라는 말을 들음"
            elif walked.get("result") in ("blocked", "too_far"):
                result = "길이 막혀 가지 못함"
            elif (pos["x"], pos["y"]) == start_pos:
                result = "아무 일도 일어나지 않음"
            else:
                result = f"({pos['x']},{pos['y']})로 움직임"
            self.memory.__dict__.setdefault("outcomes", []).append((label, result))
        if options[label][0] in ("warp", "edge") and pos["map"] == start_map and not arrived \
                and B.read_battle(self.emu) is None and text_box(self.emu) is None and not transient:
            key = (start_map, label)
            self.memory.blocked[key] = self.memory.blocked.get(key, 0) + 1
            self.note_failure(f"{label}: 길이 막혀 가지 못함")
            dest = getattr(self, "_last_dest", None)
            if dest:
                self.memory.dest_blocked[dest] = self.memory.dest_blocked.get(dest, 0) + 1
        if options[label][0] in ("talk", "sign"):
            # remember the first page heard (the dialog is read by the next advance())
            here_map = read_map(self.emu).map
            self._pending_talk = (here_map, label, before,
                                  self.__dict__.get("_talk_pos", {}).get((here_map, label)))

    def destinations(self, view, options: dict) -> dict[str, tuple[frozenset, str]]:
        """Where Bobcat can decide to go: places heard in dialog, towns and the lab it has seen,
        the nearest Pokémon Center it has visited; plus levelling up or looking around here."""
        from demos.pokemon.labels import building_label, map_constant
        from demos.pokemon.maps import world_graph

        from demos.pokemon.maps import landmark_names

        graph = world_graph(self.rom_path)
        out: dict[str, tuple[frozenset, str]] = {}

        def add(label, targets, why):
            targets = frozenset(targets)
            if targets and not self.at(view, targets) and label not in out:
                out[label] = (targets, why)

        if self.memory.goal:
            place, who, quote = self.memory.goal
            add(f"{place}에 간다", {m for m in graph if place in place_label(self.rom_path, *m)},
                "목표" + (f". {who}의 말: '{quote[:40]}'" if who else f": '{quote[:40]}'"))
        step = self.memory.__dict__.get("step")
        chapter = step[2] if self.walkthrough and step else ""
        if chapter:  # places the step Bobcat chose names, in its order
            names = set(landmark_names(self.rom_path)[1:]) | {place_label(self.rom_path, *m) for m in graph}
            named = sorted((chapter.find(n), n) for n in names if len(n) > 2 and n in chapter)
            from demos.pokemon.labels import SPECIAL_MAPS
            from demos.pokemon.maps import place_name

            for m in graph:  # a building named without its town ("지하 창고", "로켓단 아지트 지하 3층"),
                b = building_label(*m)  # the town named too
                if (b in SPECIAL_MAPS.values() or "아지트" in b) and len(b) > 2 and b in chapter \
                        and place_name(self.rom_path, *m) in chapter:
                    named.append((chapter.find(b), place_label(self.rom_path, *m)))
            named = sorted(set(named))
            kept = [n for _, n in named if not any(n != o and n in o for _, o in named)]  # longest names
            import re

            for n in kept[:6]:
                targets = {m for m in graph if n in place_label(self.rom_path, *m)}
                floors = {m: int(f.group(1)) for m in targets
                          if (f := re.search(r"(\d+)층", place_label(self.rom_path, *m)))}
                if "꼭대기" in chapter and floors:  # "the top of X": its highest floor
                    top = max(floors.values())
                    targets = {m for m, f in floors.items() if f == top}
                shut = self.memory.__dict__.get("shop_until", {})  # a shop whose buy line is set aside is not
                if targets and all(m in shut and self.clock < shut[m] for m in targets):  # a destination
                    continue  # then (e9's final925/928 went in and out of Azalea's mart 100-180 times, the
                    # Slowpoke step naming it, with nothing but 아무것도 아닙니다 to answer there)
                add(f"{n}에 간다", targets, "지금 할 일에 나온 곳")  # (not "passed" by the order the step
                # names them in: Clair's step names her gym before the Center to heal at first; 2942cae's
                # note sent e8 between the two, 380 decisions; the hideout is three steps instead)
        for place in reversed(self.memory.heard[-4:]):
            at, page, speaker = (list(self.memory.heard_where.get(place, (None, ""))) + [None])[:3]
            if self.walkthrough and step and not any(place in v for c, v in self.walkthrough.items() if c <= step[0]) \
                    and any(place in v for c, v in self.walkthrough.items() if c > step[0]):
                continue  # a place the guide names only in a later chapter (e8 left Clair's gym for the
                # Plateau a man in Blackthorn's Center names, at each visit to heal; a town stays a town)
            if at is not None and len(self.memory.pages) - at > 150:
                continue  # heard long ago (c905b went for Goldenrod, a sailor's word 352 pages back,
                # 90 times from Cianwood; a town stays among the towns)
            why = "대화에서 들은 곳" + (f", {len(self.memory.pages) - at}쪽 전" if at is not None else "")
            if page:
                why += f" {speaker}의 말: '{page[:40]}'" if speaker else f": '{page[:40]}'"
            add(f"{place}에 간다", {m for m in graph if place in place_label(self.rom_path, *m)}, why)
        from demos.pokemon.labels import SPECIAL_MAPS

        from demos.pokemon.maps import landmark_names

        # the towns the Pokégear map names (Johto, and the Indigo Plateau); Bobcat knows or
        # finds out which has the next gym
        landmarks = landmark_names(self.rom_path)
        visited = {place_label(self.rom_path, *m) for m in self.memory.visits}
        for town in [n for n in landmarks[1:46] if "시티" in n or "마을" in n] + \
                [n for n in landmarks if n == "석영고원"]:
            add(f"{town}에 간다", {x for x in graph if place_label(self.rom_path, *x) == town},
                "가 본 곳" if town in visited else "안 가 본 곳")
        buildings = 0
        for m in dict.fromkeys(reversed(self.memory.visit_order)):  # newest first
            if buildings < 3 and building_label(*m) in SPECIAL_MAPS.values():  # the lab, ...
                buildings += 1
                add(f"{place_label(self.rom_path, *m)}에 간다", {m}, "가 본 곳")
        # the step's gym leader stands on this floor but cannot be walked to from here (the
        # Blackthorn gym: the way is by the other floor's stairs): the leader's part of the
        # map is a destination, and the area-level map leads there
        self._dest_areas = {}
        import re as _re0

        if "체육관 관장" in chapter or _re0.search(r"체육관의 \S+[을를] 이긴다", chapter):  # the leader is the step
            from demos.pokemon.maps import TILESET_TABLE, find_tileset_table, region_graph
            from demos.pokemon.nav import reachable

            find_tileset_table(self.emu)
            seen = self.memory.__dict__.setdefault("leader_areas", {})  # chapter -> areas
            leader = next((p for p in view.people if person_label(p.sprite) == "체육관 관장"), None)
            if leader and self.rom_path in TILESET_TABLE:
                # the leader's part of the floor as it is now (blocks the game changed, such as
                # fallen boulders, join parts the ROM's map keeps apart), named by the ROM areas
                from collections import deque

                from demos.pokemon.world import DIRECTIONS as _D, can_step

                label = region_graph(self.rom_path, self.abilities())[0].get(view.map) or []
                part = set(self.talk_spots(view, leader.x, leader.y))
                queue = deque(part)
                while queue:
                    x, y = queue.popleft()
                    for d in _D:
                        n = can_step(view, x, y, d)
                        if n is not None and n not in part:
                            part.add(n)
                            queue.append(n)
                seen[step[0]] = {(view.map, label[y][x]) for x, y in part
                                 if 0 <= y < len(label) and 0 <= x < len(label[0]) and label[y][x] >= 0}
                if self.talk_spots(view, leader.x, leader.y) & reachable(view):
                    seen[step[0]] = set()  # reachable here: talking to the leader does it
            areas = seen.get(step[0])
            gym = {m for m, _ in areas or ()}
            building = {m for m in graph if gym and place_label(self.rom_path, *m).split(" 체육관")[0]
                        == place_label(self.rom_path, *next(iter(gym))).split(" 체육관")[0]
                        and "체육관" in place_label(self.rom_path, *m)}
            if areas and view.map in building:
                out["체육관 관장에게 간다"] = (frozenset(gym), "지금 할 일의 체육관 관장이 있는 곳. "
                                          "여기서는 걸어서 갈 수 없음")
                self._dest_areas["체육관 관장에게 간다"] = areas
        centers = {m for m in self.memory.visits if map_constant(*m).endswith("POKECENTER_1F")}
        if centers:
            add("포켓몬센터에 가서 회복한다", centers, "가 본 포켓몬센터")
            if view.map in centers:
                out["포켓몬센터에 가서 회복한다"] = (frozenset(centers), "지금 포켓몬센터 안")
        # the goal was a person's place and it has been reached: that person, if here, is one
        reached = self.memory.__dict__.get("reached_goal")
        if reached:
            place, who, quote = reached
            base = (who or "").removesuffix("(전화)")
            said = self.memory.talked.get((view.map, f"{base}에게 말을 건다"), [0])[0]
            if base and said < 2 and any(v[0] == "talk" and k.startswith(f"{base}에게") for k, v in options.items()):
                out.setdefault(f"{base}에게 말을 건다", (frozenset(), f"목표였던 {place}에 왔음. {who}의 말: '{quote[:40]}'"))
        here_label = place_label(self.rom_path, *view.map)
        import re as _re

        building = _re.sub(r" (지하 )?\d+층$", "", here_label)  # a floor of the building the step names
        own = building_label(*view.map)  # or the building named without its town ("공박사 연구소")
        # a floor of a building the step names, unless the step names other floors of it and not
        # this one (the Ice Path's B1F is where the boulders are: shadow146a did "here" on B2F 540 times)
        other_floors = building != here_label and bool(_re.search(rf"{_re.escape(building)} (지하 )?\d+층", chapter or ""))
        if chapter and (here_label in chapter or (building != here_label and len(building) >= 3 and building in chapter
                                                  and not other_floors)
                        or (own in SPECIAL_MAPS.values() and len(own) > 2 and own in chapter)):
            out["여기서 지금 할 일을 한다"] = (frozenset(), f"'{here_label}'은(는) 지금 할 일에 나온 곳: 사람, 물건, 바위")
        if chapter and _re.search(rf"{_re.escape(here_label)}[을를]?\s?(지나|건너)", chapter):
            out.pop("여기서 지금 할 일을 한다", None)  # the step goes through here to a place after it
            # (sh6 did "here" in Victory Road for 200 decisions, with the step "챔피언 로드를 지나 석영고원에")
        if "체육관 관장에게 간다" in out and "걸어서 갈 수 없음" not in out["체육관 관장에게 간다"][1]:
            out.pop("여기서 지금 할 일을 한다", None)  # the step's point is the leader, not this part of the
            # floor; when the leader cannot be walked to (Cianwood's boulders) doing the step here stays
        if any(v[0] == "grass" for v in options.values()):
            out["여기서 레벨을 올린다"] = (frozenset(), "풀숲에서 야생 포켓몬과 싸운다")
        out["이 근처를 둘러본다"] = (frozenset(), "사람에게 말을 걸거나 가까운 처음 가는 곳에 간다")
        return out

    def toward(self, view, options: dict, dests: dict) -> dict[str, set[str]]:
        """For each exit option, the chosen-able destinations it leads towards on the Pokégear
        map: the exits the player can take whose map is fewest map changes from it. (A map's
        own connection can be out of reach from where the player stands: Route 43's south edge
        from its north half, whose way south is a gate.)"""
        from demos.pokemon.maps import (TILESET_TABLE, area_distances, distances_to, find_tileset_table,
                                        map_events, region_graph)
        from demos.pokemon.nav import edge_tiles, reachable

        find_tileset_table(self.emu)
        by_area = self.rom_path in TILESET_TABLE
        abilities = self.abilities()
        cache = self.__dict__.setdefault("_dist_cache", {})
        notes: dict[str, set[str]] = {k: set() for k in options}
        # where each exit lands: the areas of the next map (map-level: the map itself)
        landings: dict[str, set] = {}
        area = region_graph(self.rom_path, abilities)[0] if by_area else {}
        can_reach = reachable(view) if by_area else set()

        def areas_at(m, x, y) -> set:
            label = area.get(m)
            if label is None:
                return set()
            near = [(x, y)] if 0 <= y < len(label) and 0 <= x < len(label[0]) and label[y][x] >= 0 else \
                [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            return {(m, label[ny][nx]) for nx, ny in near
                    if 0 <= ny < len(label) and 0 <= nx < len(label[0]) and label[ny][nx] >= 0}

        for k, (kind, target, _) in options.items():
            if kind == "warp":
                to = tuple(target.to)
                if not by_area:
                    landings[k] = {to}
                    continue
                try:
                    if target.warp_id == 0xFF:  # the previous map: any of its areas
                        landings[k] = {(to, a) for a in {v for row in area.get(to, []) for v in row if v >= 0}}
                    else:
                        land = map_events(self.rom_path, *to)["warps"][target.warp_id - 1]
                        landings[k] = areas_at(to, land["x"], land["y"])
                except IndexError:
                    landings[k] = set()
            elif kind == "edge":
                side, only = target if isinstance(target, tuple) else (target, None)
                to = tuple(view.connections[side])
                if not by_area:
                    landings[k] = {to}
                    continue
                yoff, xoff = map_events(self.rom_path, *view.map)["offsets"][side]
                landings[k] = set()
                for x, y in (edge_tiles(view, side) & can_reach) & (set(only) if only else edge_tiles(view, side)):
                    lx, ly = (x + xoff, yoff) if side in ("north", "south") else (xoff, y + yoff)
                    landings[k] |= areas_at(to, lx, ly)
        needs = {"물": "surf", "자를 수 있을 것 같은 나무": "cut", "소용돌이": "whirlpool", "폭포": "waterfall"}
        field_moves = [k for k, (kind, _, _) in options.items() if kind == "sign" and by_area
                       and needs.get(k.split("을(를) 살펴본다")[0]) in abilities]
        here_areas = areas_at(view.map, *view.player) if by_area else set()
        for dest, (targets, _) in dests.items():
            areas = self.__dict__.get("_dest_areas", {}).get(dest)
            if not targets or self.at(view, targets, areas):
                continue  # nowhere to go, or already there
            key = (targets, frozenset(self.memory.__dict__.get("closed", set())), abilities, by_area,
                   frozenset(areas or ()))
            if key not in cache:
                if len(cache) > 200:
                    cache.clear()
                if areas:
                    only = {}
                    for m, a in areas:
                        only.setdefault(m, set()).add(a)
                else:
                    mains = {m: self.main_area(m) for m in targets} if by_area else {}
                    only = {m: {a} for m, a in mains.items() if a is not None}
                cache[key] = (area_distances(self.rom_path, set(targets), abilities, key[1], only=only) if by_area
                              else distances_to(self.rom_path, set(targets), key[1]))
            dist = cache[key]
            exits = {k: min((dist.get(a, 99) for a in land), default=99) for k, land in landings.items()}
            best = min(exits.values(), default=99)
            inside = [k for k in options if k.startswith("이곳의 다른 곳") and options[k][0] == "warp"]
            if inside and by_area:  # warps within this map (Victory Road's ladders): the one whose way
                way = self._inside_route(view, dist, areas_at)  # on reaches this map's best exit first
                taken = sum(1 for a in self.memory.__dict__.get("recent_actions", [])[-50:]
                            if a[0] == view.map and a[1] == way)  # (not after 4 times lately: op8n18
                # went through the Goldenrod passage's basement door and back 260 times, the way past it
                # marked towards the city, and the passage's own end stairs left unmarked)
                if way and way in inside and way in options and taken < 4:
                    notes[way].add(dest)
                    continue
            # water, a tree, a whirlpool or a waterfall the player has the HM for: using it
            # leads towards the destination when the area's way there is not on foot from here
            by_water = min((dist.get(a, 99) for a in here_areas), default=99) - 1
            if field_moves and by_water < best:
                # which spot leads on: a search over this map from its exits (each at its
                # distance), over land and water alike; the spot nearest to the best way wins
                values = self._water_values(view, dist, areas_at, field_moves, options)
                water_best = min(values.values(), default=(99, 0))
                for k in field_moves:
                    if values.get(k) == water_best or water_best[0] >= 99:
                        notes[k].add(dest)
                continue
            for k, d in exits.items():
                if d == best < 99:
                    notes[k].add(dest)
        return notes

    def _inside_route(self, view, dist, areas_at) -> str | None:
        """A walk over this map in which a warp to another part of the same map jumps to where it
        lands: the first such warp on the shortest way to the map's exit with the fewest map changes
        left (only when that exit is not reached on foot without one)."""
        from collections import deque

        from demos.pokemon.maps import map_events
        from demos.pokemon.world import DIRECTIONS, can_step

        events = map_events(self.rom_path, *view.map)["warps"]
        jumps, goals, best = {}, set(), 99
        for w in view.warps:
            if tuple(w.to) == view.map:
                if 0 < w.warp_id <= len(events):
                    land = events[w.warp_id - 1]
                    jumps[(w.x, w.y)] = (land["x"], land["y"])
                continue
            try:
                land = map_events(self.rom_path, *w.to)["warps"][w.warp_id - 1]
            except IndexError:
                continue
            d = min([dist.get(a, 99) for a in areas_at(tuple(w.to), land["x"], land["y"])] or [99])
            if d < best:
                best, goals = d, {(w.x, w.y)}
            elif d == best:
                goals.add((w.x, w.y))
        if not goals or not jumps:
            return None
        start = view.player
        seen = {start: None}
        queue = deque([start])
        while queue:
            here = queue.popleft()
            for direction in DIRECTIONS:
                nxt = can_step(view, *here, direction)
                if nxt is None or (nxt in seen and nxt not in goals and not (nxt == start and nxt in jumps)):
                    continue  # (standing on a ladder: stepping off and back on uses it)
                first = seen[here]
                if nxt in goals:
                    return first
                if nxt in jumps:
                    landed = jumps[nxt]
                    if landed in seen:
                        continue
                    seen[nxt] = first
                    seen[landed] = first or f"이곳의 다른 곳({landed[0]},{landed[1]})으로 간다"
                    queue.append(landed)
                    continue
                seen[nxt] = first
                queue.append(nxt)
        return None

    def _water_values(self, view, dist, areas_at, field_moves, options) -> dict:
        """For each field-move spot: (fewest map changes to the destination, tiles to go) by way
        of this map's exits, over land and water alike (a search that starts at the exits)."""
        import heapq

        from demos.pokemon.maps import map_events
        from demos.pokemon.world import WATER_CODES, _walkable

        start: dict = {}
        for w in view.warps:
            try:
                land = map_events(self.rom_path, *w.to)["warps"][w.warp_id - 1]
            except IndexError:
                continue
            d = min([dist.get(a, 99) for a in areas_at(tuple(w.to), land["x"], land["y"])] or [99])
            start[(w.x, w.y)] = min(start.get((w.x, w.y), 99), d)
        offsets = map_events(self.rom_path, *view.map)["offsets"]
        for side, to in view.connections.items():
            yoff, xoff = offsets[side]
            cells = ([(x, 0) for x in range(view.width)] if side == "north" else
                     [(x, view.height - 1) for x in range(view.width)] if side == "south" else
                     [(0, y) for y in range(view.height)] if side == "west" else
                     [(view.width - 1, y) for y in range(view.height)])
            from demos.pokemon.maps import region_graph

            label = region_graph(self.rom_path, self.abilities())[0].get(tuple(to))
            for x, y in cells:
                lx, ly = (x + xoff, yoff) if side in ("north", "south") else (xoff, y + yoff)
                if label is None or not (0 <= ly < len(label) and 0 <= lx < len(label[0])) or label[ly][lx] < 0:
                    continue  # the edge only leads on where it lands on open ground (Route 44's east
                    # edge meets Blackthorn's cliff: no way there along the map's bottom row)
                d = min([dist.get(a, 99) for a in areas_at(tuple(to), lx, ly)] or [99])
                start[(x, y)] = min(start.get((x, y), 99), d)
        usable = self.abilities()  # whirlpools and waterfalls the party can deal with are water too
        extra = ({0x24} if "whirlpool" in usable else set()) | ({0x33} if "waterfall" in usable else set())
        from demos.pokemon.world import DIRECTIONS, can_step

        def wet(code):
            return code in WATER_CODES or code in extra

        def move(a, direction):  # where a press from `a` ends: a walk, a ledge hop, or surfing on
            end = can_step(view, *a, direction)  # water, off it, and through a field-move tile
            if end is not None:
                return end
            dx, dy = DIRECTIONS[direction]
            b = (a[0] + dx, a[1] + dy)
            here, there = view.code(*a), view.code(*b)
            if here is None or there is None or b in view.blocked_by_people:
                return None
            from demos.pokemon.world import OPPOSITE, SIDE_WALL

            if SIDE_WALL.get(here) == direction or SIDE_WALL.get(there) == OPPOSITE[direction]:
                return None  # a fence or a cliff edge on that side (Route 44's bottom row)
            return b if (wet(there) and (wet(here) or _walkable(here))) or (wet(here) and _walkable(there)) else None

        best = {t: (d, 0) for t, d in start.items() if d < 99}
        heap = [(c, t) for t, c in best.items()]
        heapq.heapify(heap)
        far = (99, 0)
        doors = {(w.x, w.y) for w in view.warps}  # a door is where the walk ends, not a way past it
        while heap:  # backwards from the exits: a tile's cost is that of where a press from it ends
            c, (x, y) = heapq.heappop(heap)  # (ledges go one way)
            if c > best.get((x, y), far):
                continue
            n = (c[0], c[1] + 1)
            for direction, (dx, dy) in DIRECTIONS.items():
                for a in ((x - dx, y - dy), (x - 2 * dx, y - 2 * dy)):
                    if a not in doors and n < best.get(a, far) and move(a, direction) == (x, y):
                        best[a] = n
                        heapq.heappush(heap, (n, a))
        def lands(k):  # where using it puts the player: climbing a waterfall ends above it
            x, y = options[k][1][:2]
            while view.code(x, y) == 0x33:
                y -= 1
            return x, y

        return {k: best.get(lands(k), far) for k in field_moves}

    def fits(self, dest: str, kind: str, label: str, toward: set, targets: frozenset, here, key: str = "") -> bool:
        """Whether an action serves the chosen destination (a fixed rule on the action's kind)."""
        if kind == "toss":
            return True  # room in the bag for what the player is picking up
        if kind == "teach":  # done in place, wherever the player is going (shadow91c pushed the
            return True  # Blackthorn gym's boulders 700 times with Whirlpool to teach and no way to)
        if kind == "deposit":  # room in the party, when the step says to make it or to catch
            return room_step(self.memory.__dict__.get("step"))
        if kind == "heal_item" or "화면 끝" in (key or label):  # done in place, whatever the destination (as
            return True  # teaching is); and walking to the screen's edge may lead anywhere: Bobcat's call
        if kind == "fly":  # flying to a town serves a destination in it (a building, a floor there)
            town = (key or label).removeprefix("공중날기로 ").removesuffix("에 간다")
            return bool(town) and (town in dest or any(place_label(self.rom_path, *m).startswith(town) for m in targets))
        if dest == "여기서 레벨을 올린다":
            return kind == "grass"
        if kind == "talk" and (key or label).startswith("체육관 관장에게 말을 건다") \
                and leader_step((self.memory.__dict__.get("step") or (0, 0, ""))[2]):
            return True  # the step's own leader in reach serves any destination (final910 pushed Chuck's
            # boulders and left 34 times for Goldenrod, a place heard, its top action the leader at 0.85)
        if kind == "push":  # moving a boulder opens a way here, whatever the destination; when the
            # step has a table of boulder spots, only a boulder on one of its spots does
            return not getattr(self, "_push_table", False) or (key or label) in getattr(self, "_table_pushes", set())
        if dest == "여기서 지금 할 일을 한다":  # people, things, and doors to the rest of this place;
            step = self.memory.__dict__.get("step")  # wild Pokémon when the step catches one here
            import re

            here_label = place_label(self.rom_path, *here) if here else ""
            building = re.sub(r" (지하 )?\d+층$", "", here_label)
            other_floor = bool(building) and bool(re.fullmatch(  # the stairs to another floor of the
                rf"{re.escape(building)} (지하 )?\d+층\(으\)로 간다( \(\d+번째 길\))?", key))  # same building
            from demos.pokemon.labels import building_label

            in_town = (bool(here_label) and not building_label(*here) and ("시티" in here_label or "마을" in here_label)
                       and key.startswith(here_label + " "))
            plain = re.sub(r" \(\d+번째 길\)$", "", key)  # (a numbered door is a door too: k8 took the
            # S.S. Aqua's B1F stairs 82 times, the cabin doors being "(2번째 길)")
            if kind == "warp" and step and plain.endswith("(으)로 간다"):  # a door to a room the step names
                goes = plain.removesuffix("(으)로 간다").split(" (")[0]
                named = goes.split(" ", 1)[1] if " " in goes else goes
                if len(named) > 2 and named in step[2] and named != building:
                    in_town = True
            # in a town, its houses and shops too (the Olivine cafe's sailor, Kurt's house); not on a
            # route, where the step's place is the way itself (final64 went in and out of Route 30's
            # houses 1,000 times on the way back to the lab)
            return kind in ("talk", "sign", "explore", "deposit", "radio") or (kind == "warp" and (key.startswith("이곳의 다른 곳") or other_floor or in_town)) \
                or (kind == "grass" and bool(step) and "잡" in step[2])
        if dest == "이 근처를 둘러본다":
            return kind in ("talk", "sign", "explore", "deposit") or (kind in ("warp", "edge") and "처음 가는 곳" in label)
        if dest.endswith("에게 말을 건다"):
            return kind == "talk" and (key or label).startswith(dest.removesuffix(" 말을 건다"))
        if dest == "포켓몬센터에 가서 회복한다" and here in targets:
            return kind == "talk" and "간호사" in (key or label)
        if dest in toward:
            return True
        # a place in a town the player is not in: a way to that town serves it too (final84's test
        # on Route 42: the east exit to Mahogany was its top action for the hideout, and the map's
        # links did not mark it, the shop's stairs being hidden until Lance opens them)
        town = dest.removesuffix("에 간다").split(" ")[0]
        here_label = place_label(self.rom_path, *here) if here else ""
        return (kind in ("warp", "edge") and " " in dest.removesuffix("에 간다") and ("시티" in town or "마을" in town)
                and f"{town}에 간다" in toward and not here_label.startswith(town))

    def ask_goal_and_action(self, state, instructions, options, descriptions) -> str:
        """One request, two Choices: where to go and what to do. Each exit says which of the
        destinations it leads towards (Pokégear map); the action taken is the most probable one
        that serves the destination Bobcat chose. Both answers are Bobcat's; walking stays one
        map at a time."""
        self._last_sign = None  # a question after this decision belongs to what it does
        view = read_map(self.emu)
        dests = self.destinations(view, options)
        notes = self.toward(view, options, dests)
        kept = getattr(self, "_where", None)
        step_now = tuple(self.memory.__dict__.get("step") or ())
        reached = self.memory.__dict__.setdefault("dest_reached", {})
        progress = (self.memory.__dict__.get("win_count", 0), len(self.memory.__dict__.get("events", [])))
        if reached.get("_step") != step_now or reached.get("_progress") != progress:
            reached.clear()  # counted per step of the guide, and afresh after a win or an item received
            reached["_step"], reached["_progress"] = step_now, progress  # (final84 set aside the
            # Mahogany shop, the hideout's way in, after five visits between wins, and wandered)
        arrived_now = False
        if kept and kept.get("targets") and not kept.get("arrived") \
                and self.at(view, kept["targets"], kept.get("areas")):
            kept["arrived"] = arrived_now = True
            reached[kept["dest"]] = reached.get(kept["dest"], 0) + 1
        set_aside = []
        # the step's own places are never all set aside: the one reached least stays offered
        # (shadow86a beat the hideout's executive, then all four of its places were set aside and
        # it paid the Route 43 toll back and forth)
        step_places = [d for d, (_, why) in dests.items() if why.startswith("지금 할 일에 나온 곳")]
        keep_one = None
        if step_places and all(reached.get(d, 0) >= 5 for d in step_places):
            keep_one = min(step_places, key=lambda d: (reached.get(d, 0), step_places.index(d)))
        stay = self.memory.__dict__.setdefault("stay_count", {})  # (map, step, here-destination) -> times
        for dest in list(dests):
            if dest in ("여기서 지금 할 일을 한다", "이 근처를 둘러본다") and len(dests) > 2 \
                    and stay.get((view.map, self.memory.visits.get(view.map, 0), step_now, dest), 0) >= 40:
                del dests[dest]  # fixed rule: 40 decisions on one visit to a map doing things here
                set_aside.append(dest)  # while the step stays: not offered again on this visit
                continue  # (final64 did Route 30's people and signs 700 times on the way to the lab)
            if dest == "이 근처를 둘러본다" and len(dests) > 2 \
                    and stay.get(("all", view.map, step_now, progress), 0) >= 100:
                del dests[dest]  # fixed rule: 100 decisions looking around one map on one step, over
                set_aside.append(dest)  # all visits, until a win or an item (shadow95d looked around
                continue  # the Blackthorn gym's two floors 950 times, falling between them)
            if reached.get(dest, 0) >= 5 and len(dests) > 2 and not dest.startswith(("여기서", "이 근처")) \
                    and dest != keep_one and dest != "체육관 관장에게 간다":  # (the leader is the step's point:
                # final280-287 had it set aside in Cianwood's gym, then left for Route 35, came back, 3,000 times)
                del dests[dest]  # fixed rule: a place reached three times on this step is not offered
                set_aside.append(dest)  # again until the step changes (the switch room and the
                continue  # underground, in turn); logged with the decision
            times = self.memory.dest_blocked.get(dest, 0)
            if times >= 3 and len(dests) > 2:  # tried and blocked: not offered until the story moves
                del dests[dest]
            elif times >= 2:  # what happened when trying to go there, as a fact
                targets, why = dests[dest]
                dests[dest] = (targets, why + f". 그쪽 길이 막혀서 못 감({times}회)")
        for dest, (targets, why) in list(dests.items()):
            if targets and not self.at(view, targets, self._dest_areas.get(dest)) \
                    and not any(dest in notes.get(k, set()) for k in options):
                dests[dest] = (targets, why + ". 지금 갈 수 있는 출구 중에 그쪽으로 가는 길이 없음")
        # the destination is asked again only when the situation changed: new dialog, a new
        # goal, the destination reached or no longer offered, or 15 overworld decisions since
        kept = getattr(self, "_where", None)
        situation = (len(self.memory.pages), tuple(self.memory.goal or ()),
                     tuple(self.memory.__dict__.get("step") or ()))
        if arrived_now and "여기서 지금 할 일을 한다" in dests:
            # fixed rule: arrived where it chose to go, a place the step names, Bobcat does the step
            # there for its next 5 actions before being asked where next (final68 walked into the
            # lab with talking to Elm its top action, and left for Cherrygrove)
            kept = self._where = {"dest": "여기서 지금 할 일을 한다", "situation": situation, "age": 10,
                                  "targets": frozenset(), "areas": None, "arrived": True}
        reuse = (kept is not None and kept["dest"] in dests and kept["situation"] == situation
                 and kept["age"] < 15 and not self.at(view, dests[kept["dest"]][0], self._dest_areas.get(kept["dest"])))
        described = {}
        for k, d in descriptions.items():
            shown = notes.get(k, set()) & ({kept["dest"]} if reuse else set(notes.get(k, set())))
            if shown:
                d += " → " + ", ".join(sorted(x.removesuffix("에 간다") for x in shown)) + " 쪽"
            described[k] = d
        # walking on to a destination on another map: the harness takes the exit that leads there by
        # the fewest map changes, without asking again, until it arrives or the situation changes
        # (fixed rule, logged as "journey"; final190 chose the Ice Path on Route 29 and its loop
        # rules set the way there aside for 800 decisions)
        stalled = self.memory.__dict__.setdefault("journey_stalled", set())
        jtrail = self.memory.__dict__.setdefault("journey_trail", [])
        if reuse and JOURNEY and (kept["dest"], step_now) not in stalled:
            marked = [k for k in options if kept["dest"] in notes.get(k, set()) and options[k][0] in ("warp", "edge")
                      and self.memory.blocked.get((view.map, k), 0) < 2]
            recent_j = [m for d, m in jtrail[-8:] if d == kept["dest"]]
            if len(recent_j) >= 8 and len(set(recent_j)) <= 2:
                # fixed rule: walking on to it went between two maps eight times (kc14 between Routes 9 and
                # 10 for the Power Plant, 600 times): no more walking on to it on this step; Bobcat picks
                stalled.add((kept["dest"], step_now))
                self.note_failure(f"{kept['dest'].removesuffix('에 간다')}에 가는 길: 두 곳 사이를 오가기만 함")
                marked = []
            walked = kept.get("journey", 0)
            if marked and walked < 60:  # (60 maps without arriving: ask again)
                kept["journey"] = walked + 1
                jtrail.append((kept["dest"], view.map))
                del jtrail[:-16]
                recent = [a for a in self.memory.__dict__.setdefault("recent_actions", [])[-50:] if a[0] == view.map]
                uses = {k: sum(1 for a in recent if a[1] == k) for k in marked}
                label = min(marked, key=lambda k: (uses[k], marked.index(k)))
                self.memory.recent_actions.append((view.map, label, None))
                self._last_dest = kept["dest"]
                if self.log_path:
                    with self.log_path.open("a") as f:
                        f.write(json.dumps({"t": time.time(), "kind": "journey", "where": kept["dest"],
                                            "chosen": label, "p": None, "decided": "journey", "tokens": 0, "ms": 0,
                                            "n_options": len(marked), "status": 200,
                                            "map": list(ram.position(self.emu)["map"]), "frames": self.emu.frames,
                                            **self.row_extra(asked=False)}, ensure_ascii=False) + "\n")
                return label
        started = time.perf_counter()
        questions = {
            "action": {"type": "choice", "instructions": instructions,
                       "criteria": {k: (self.with_keys(k, v) or None) for k, v in described.items()}}}
        if reuse:
            state += f"\n[가려는 곳] {kept['dest'].removesuffix('에 간다')}"
            way = self.route_hint(view, dests[kept["dest"]][0], self._dest_areas.get(kept["dest"]))
            if way:  # a hint, as the Pokégear map shows a player: the maps on the way (owner, 2026-10-03:
                state += f"\n[가는 길] {way}"  # the harness may give more hints; the choice stays Bobcat's)
        long_on = self.clock - (self.memory.__dict__.get("step_since") or self.clock)
        if long_on >= 300 and self.walkthrough:  # a hint on a long step: its places not yet entered
            from demos.pokemon.maps import landmark_names

            text = (self.memory.__dict__.get("step") or (0, 0, ""))[2]
            been = {place_label(self.rom_path, *m) for m in self.memory.visits}
            named = [n for n in landmark_names(self.rom_path)[1:] if len(n) > 2 and n in text]
            fresh = [n for n in dict.fromkeys(named) if not any(n in b for b in been)][:4]
            state += f"\n[오래 머문 단계] 이 단계에서 {long_on}번 판단했다" + (
                f". 단계에 나온 곳 가운데 아직 안 가 본 곳: {', '.join(fresh)}" if fresh else "")
        else:
            questions = {"where": {"type": "choice", "instructions": "지금 가려는 곳이나 할 일 하나를 고른다. "
                                   "안내, 최근 대화, 목표를 보고 고른다.",
                                   "criteria": {k: (v[1] or None) for k, v in dests.items()}}, **questions}
        answers, tokens, status = self.policy.ask_many(state, questions)
        ms = (time.perf_counter() - started) * 1000
        if reuse:
            dest = kept["dest"]
            kept["age"] += 1
        else:
            dest = (answers.get("where") or {}).get("choice") or next(iter(dests))
            self._where = {"dest": dest, "situation": situation, "age": 0,
                           "targets": dests.get(dest, (frozenset(), ""))[0], "areas": self._dest_areas.get(dest)}
        probs = (answers.get("action") or {}).get("probabilities") or {k: 0.0 for k in options}
        targets = dests.get(dest, (frozenset(), ""))[0]
        if dest in ("여기서 지금 할 일을 한다", "이 근처를 둘러본다"):
            key = (view.map, self.memory.visits.get(view.map, 0), step_now, dest)
            stay[key] = stay.get(key, 0) + 1
            if dest == "이 근처를 둘러본다":
                stay[("all", view.map, step_now, progress)] = stay.get(("all", view.map, step_now, progress), 0) + 1
        def exhausted(k):
            """Someone who only repeats themselves, or a sign already read twice."""
            if k.startswith("체육관 관장에게 말을 건다") and "체육관 관장" in (step_now or (0, 0, ""))[2]:
                return False  # the leader on the leader's step: the step's point (fx03 and fx16 tried to
                # reach Chuck behind boulders not yet pushed, no answer three times, and were then kept
                # from him with the way open, Bobcat's top action, 730-1,000 decisions)
            heard = self.memory.talked.get((view.map, k))
            if heard is not None and len(heard) > 2 and heard[2] is not None \
                    and self.__dict__.get("_talk_pos", {}).get((view.map, k)) not in (None, heard[2]) \
                    and self.memory.__dict__.get("said_count", {}).get((view.map, k, heard[1]), 0) < 5:
                return False  # it has moved since: worth another word, unless it has said the same
                # thing 5 times wherever it stood (final138 talked to Azalea's Slowpokes 350 times)
            if k.split("을(를) 살펴본다")[0].split(" (")[0] in ("물", "자를 수 있을 것 같은 나무", "소용돌이", "폭포",
                                                              "밀 수 있는 바위", "깰 수 있는 바위"):
                return False  # water, a tree or a boulder to use a field move on: not a sign that repeats
                # itself (Strength is used again on each visit: fy15, back on the Ice Path's B1F, had its
                # boulders set aside as read twice, Bobcat's top action, 775 decisions)
            if (view.map, k) in self.memory.__dict__.get("talk_battles", set()):
                return False  # speaking to it starts a battle (the hideout's Electrodes): not repeating
            lock = self.memory.__dict__.get("locked_signs", {}).get((view.map, k))
            if lock is not None and len(self.memory.pages) - lock >= 4:
                return False  # a locked door with words heard since: worth another try
            return options[k][0] in ("talk", "sign") and heard is not None and heard[0] >= (3 if options[k][0] == "talk" else 2)
        recent = [a for a in self.memory.__dict__.setdefault("recent_actions", [])[-50:] if a[0] == view.map]
        talk_pos = self.__dict__.get("_talk_pos", {})

        def repeated(k):  # the same action (at the same spot, for someone who moves) 4 times lately
            here = talk_pos.get((view.map, k))
            return sum(1 for a in recent if a[1] == k and (len(a) < 3 or a[2] == here)) >= 4
        def on_the_way(k):  # an exit towards a destination on another map is not a repeat, nor a walk
            # to the screen's edge (a long route is many of them)
            return (not SCREEN and dest in notes.get(k, set()) and options[k][0] in ("warp", "edge")) or "화면 끝" in k
            # (on the screen only, an exit is a repeat like any action: scrb1-6 went in and out of
            # Route 29's gate 450 times, the exit marked towards Route 30)
        open_ = {k: p for k, p in probs.items() if k in options and not exhausted(k)
                 and (not repeated(k) or on_the_way(k)) and self.memory.blocked.get((view.map, k), 0) < 2}
        fitting = {k: p for k, p in open_.items()
                   if self.fits(dest, options[k][0], described[k], notes.get(k, set()), targets, view.map, k)}
        served = bool(fitting)
        if not fitting:
            # the actions that serve the destination were set aside by a loop rule: the one of
            # them done least lately, rather than one that leads elsewhere (the Tohjo Falls door)
            serving = [k for k in options if k in probs
                       and self.fits(dest, options[k][0], described[k], notes.get(k, set()), targets, view.map, k)
                       and self.memory.blocked.get((view.map, k), 0) < 2]
            if serving and dest not in ("이 근처를 둘러본다", "여기서 레벨을 올린다"):
                uses = {k: sum(1 for a in recent if a[1] == k) for k in serving}
                least = min(uses.values())
                fitting = {k: probs.get(k, 0.0) for k in serving if uses[k] == least}
                served = True
        if not fitting:  # nothing serves the destination here: move or talk, not the grass
            fitting = {k: p for k, p in open_.items() if options[k][0] != "grass"} or open_
        best = max(open_, key=open_.get, default=None)
        late = ((self.memory.__dict__.get("step") or (0,))[0] or 0) >= OVERRIDE_FROM
        if late and best is not None and open_[best] >= 0.5 and best not in fitting:
            # Bobcat's own action at 0.5 or more outranks its destination, kept or just chosen: it
            # is taken, and the destination is asked next time (c901a left the hideout's B2F door,
            # its top action at 0.86, for the gift shop it had picked earlier, 600 decisions; e8 left
            # Clair's gym, the stairs up at 0.7, for the Plateau a man in the Center names)
            fitting = {best: open_[best]}
            self._where = None
        if fitting:
            label = max(fitting, key=fitting.get)
        else:  # every action is set aside by a loop rule: the one done least lately, then Bobcat's order
            uses = {k: sum(1 for a in recent if a[1] == k) for k in options}
            label = min(options, key=lambda k: (uses[k], -probs.get(k, 0.0)))
        # what decided the action, for the published tally: Bobcat's own top action, its top
        # action among those that serve its destination, or a fixed rule that set its top aside
        top = max((k for k in probs if k in options), key=probs.get, default=label)
        if not open_:
            decided = "rule_all_set_aside_least_used"
        elif label == top:
            decided = "bobcat_top_action"
        elif top not in open_:
            decided = ("rule_repeat_person_or_sign" if exhausted(top) else
                       "rule_repeated_action" if repeated(top) else "rule_blocked_exit")
        elif served:
            decided = "bobcat_destination"
        else:
            decided = "rule_no_action_serves_destination"
        self.memory.recent_actions.append((view.map, label, talk_pos.get((view.map, label))))
        self._last_dest = dest if dest in notes.get(label, set()) else None
        self.decisions.append(Decision("overworld", list(options), label, probs.get(label), tokens, ms, status))
        self.__dict__.setdefault("_cycle", []).append(None)  # an overworld step breaks a menu cycle
        self._menus_in_row = 0  # (only an overworld answer: final457's PC menus went on 1,500 answers
        # while a redraw now and then let the overworld look start and leave without one)
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "kind": "overworld", "where": dest, "where_reused": reuse,
                                    "dests": {k: v[1][:90] for k, v in dests.items()},
                                    "where_probs": {k: round(v, 3) for k, v in ((answers.get("where") or {}).get("probabilities") or {}).items()},
                                    "chosen": label, "p": probs.get(label), "fitting": len(fitting),
                                    "decided": decided, "dests_set_aside": set_aside,
                                    "top3": sorted(((round(v, 3), k) for k, v in probs.items()), reverse=True)[:3],
                                    "tokens": tokens, "ms": round(ms, 1), "n_options": len(options),
                                    "status": status, "map": list(ram.position(self.emu)["map"]),
                                    "frames": self.emu.frames, **self.row_extra()}, ensure_ascii=False) + "\n")
        return label

    def execute(self, option: tuple) -> dict | None:
        """Carry out an option; for exits, the walk's result."""
        kind, target, _ = option
        if kind == "warp":
            w = target
            r = walk_to(self.emu, {(w.x, w.y)})
            if r["result"] == "reached" and w.carpet:
                step(self.emu, w.carpet)
            elif r["result"] == "reached":
                # doors and stairs warp on arrival; a warp at the map edge needs a step out
                self.emu.step(20)
                if (ram.read(self.emu, ram.X_COORD), ram.read(self.emu, ram.Y_COORD)) == (w.x, w.y):
                    view = read_map(self.emu)
                    edge = next((d for d, (dx, dy) in DIRECTIONS.items() if view.code(w.x + dx, w.y + dy) is None), None)
                    if edge:
                        step(self.emu, edge)
                    else:  # standing on it already (landed there): step off, then back on
                        from demos.pokemon.world import OPPOSITE, can_step

                        off = next((d for d in DIRECTIONS if can_step(view, w.x, w.y, d)), None)
                        if off:
                            step(self.emu, off)
                            step(self.emu, OPPOSITE[off])
            return r
        elif kind == "edge":
            side, only = target if isinstance(target, tuple) else (target, None)
            return leave_by(self.emu, side, only)
        elif kind in ("talk", "sign"):
            side = None
            if kind == "talk":
                view = read_map(self.emu)
                obj, side = target if isinstance(target, tuple) else (target, None)
                person = next((p for p in view.people if p.map_object == obj), None)
                if person is None:
                    return
                tx, ty = person.x, person.y
                body = person.tiles
            else:
                tx, ty = target[:2]
                body = {(tx, ty)}
                # a sign read only when faced one way (the Radio Tower's card slot faces up): the
                # game's event type says from which side (1 up, 2 down, 3 right, 4 left)
                side = {1: "down", 2: "up", 3: "left", 4: "right"}.get(target[2] if len(target) > 2 else 0)
            view = read_map(self.emu)
            doors = {(w.x, w.y) for w in view.warps}
            goals = self.talk_spots(view, tx, ty, body) - doors  # never step on a door on the way
            if side:  # from the side the player chose (or the sign needs)
                dx, dy = DIRECTIONS[side]
                goals = {(tx + dx, ty + dy)}
            r = walk_to(self.emu, goals, through_warps=False)
            if r["result"] == "reached":
                x, y = ram.read(self.emu, ram.X_COORD), ram.read(self.emu, ram.Y_COORD)
                direction = self.facing(x, y, body)
                if direction:
                    face(self.emu, direction)
                    self.emu.press("a")
        elif kind == "push":
            obj, d = target
            view = read_map(self.emu)
            boulder = next((p for p in view.people if p.map_object == obj), None)
            if boulder is None:
                return None
            dx, dy = DIRECTIONS[d]
            r = walk_to(self.emu, {(boulder.x - dx, boulder.y - dy)}, through_warps=False)
            if r["result"] == "reached":
                face(self.emu, d)
                for _ in range(2):  # a push takes a held step into the boulder
                    self.emu.press(d, hold=16, after=30)
        elif kind == "teach":
            counts = self.memory.__dict__.setdefault("teach_count", {})
            at = (target, tuple(self.memory.__dict__.get("step") or ()))
            counts[at] = counts.get(at, 0) + 1
            party = ram.party(self.emu)
            failed = self.declined_now()  # who can learn it is the game's own list (a refusal read off the
            # screen had marked final555's Slowpoke unable to learn Surf, and it stood at Olivine's sea)
            choices = {f"{species_name(self.rom, m['species'])}({species_en(m['species'])})에게 가르친다": i
                       for i, m in enumerate(party)
                       if not m["egg"] and self.can_learn(m["species"], target) and (target, m["species"]) not in failed}
            name = B.move_names(self.rom_path)[ram.HM_MOVES[target] - 1]
            if not choices:  # no one left to try (an egg was counted when it was offered)
                return None
            label = self.ask("teach", self.short_state(), f"{name}을(를) 가르칠 포켓몬 하나를 고른다.",
                             {k: self.mon_line(party[i]) for k, i in choices.items()})
            self._teach = {"hm": target, "slot": choices[label], "species": party[choices[label]]["species"]}
            self.learn_plan = None  # a new try at teaching asks again which move to forget (final57
            # kept one "do not learn Cut" for 30 tries)
            self.memory.battle_actions.append(label)
            if not self.open_bag_item(name):
                self._teach = None
        elif kind == "toss":  # Bobcat picks the item; the harness works START -> 가방 -> 버리다
            names = self.item_names()
            items = {names[i - 1]: q for i, q in ram.pocket(self.emu, ram.NUM_ITEMS) if 0 < i <= len(names)}
            label = self.ask("toss", self.short_state(), "도구 포켓이 가득 찼다. 버릴 도구 하나를 고른다.",
                             {f"{n}을(를) 버린다": f"{q}개 있음" for n, q in items.items()})
            item = label.removesuffix("을(를) 버린다")
            self._toss = item
            if self.open_bag_item(item, "버리다"):
                self.emu.step(30)
                if items.get(item, 1) > 1:  # all of them, to free the slot (down from 1 wraps to the count)
                    self.emu.press("down", hold=6, after=16)
                self.emu.press("a", hold=6, after=40)  # the number; the game then asks to confirm
            else:
                self._toss = None
        elif kind == "deposit":
            party = ram.party(self.emu)
            labels = self.party_labels(party)
            choices = {f"{labels[i]}을(를) 맡긴다": i for i, m in enumerate(party) if i > 0 or len(party) > 1}
            state = self.short_state()  # with the guide's step, which says whom to leave (the advice was
            now = self.memory.__dict__.get("step")  # not in the deposit question's state)
            if self.walkthrough and now:
                state += f"\n[지금 할 일: 공략집 {now[1] + 1}단계] {now[2]}"
            label = self.ask("deposit", state, "컴퓨터에 맡길 포켓몬 하나를 고른다.",
                             {k: self.mon_line(party[i]) for k, i in choices.items()})
            self.memory.battle_actions.append(label)
            return self.deposit(choices[label], target)
        elif kind == "radio":
            return self.tune_radio(target)
        elif kind == "fly":
            return self.fly_to(*target)
        elif kind == "heal_item":
            before = ram.party(self.emu)[target[1]]["hp"]
            r = self.use_item_on(*target)
            if ram.party(self.emu)[target[1]]["hp"] == before:  # fixed rule: medicine that did not take is not
                self.memory.__dict__.setdefault("heal_failed", {})[tuple(target)] = self.clock + 300  # offered
                # again for 300 decisions (op3n18 used a Hyper Potion on Gyarados 180 times, its HP at 21/101 throughout)
            return r
        elif kind == "explore":
            r = walk_to(self.emu, {target}, through_warps=False)
            here = ram.position(self.emu)
            self.memory.__dict__.setdefault("seen_spots", {}).setdefault(here["map"], set()).add((here["x"], here["y"]))
            return r
        elif kind == "grass":
            r = walk_to(self.emu, target, through_warps=False)
            for _ in range(60):  # pace in the grass until something happens
                if r["result"] != "reached" or B.read_battle(self.emu) or ram.script_running(self.emu):
                    break
                view = read_map(self.emu)
                x, y = view.player
                moves = [d for d, (dx, dy) in DIRECTIONS.items()
                         if (x + dx, y + dy) in target and (x + dx, y + dy) not in view.blocked_by_people]
                step(self.emu, moves[_ % len(moves)] if moves else "left")

    # ------------------------------------------------------------------ battle
    def deposit(self, index: int, pc: tuple) -> dict:
        """The PC: 이수재의 컴퓨터 -> 포켓몬을 맡기다 -> the chosen Pokémon -> 맡기다, then out. Carrying
        out Bobcat's choice (like teaching an HM); every screen is checked before a press."""
        from demos.pokemon.screen import menus, text_box

        def wait_menu(first, tries=20):
            for _ in range(tries):  # texts before the menu are pressed through with A
                self.emu.step(20)
                found = [m for m in menus(self.emu) if first in m["options"]]
                if found:
                    self.emu.step(8)  # a menu takes input a few frames after it is drawn
                    return found[0]
                if not menus(self.emu) or text_box(self.emu) is not None:  # a text over the last menu
                    self.emu.press("a", hold=6, after=30)
            return None

        def choose(m, option):
            target = m["options"].index(option)
            for _ in range(abs(target - m["selected"])):
                self.emu.press("down" if target > m["selected"] else "up", hold=4, after=14)
            self.emu.press("a", hold=6, after=40)

        before = len(ram.party(self.emu))
        r = walk_to(self.emu, {(pc[0], pc[1] + 1)}, through_warps=False)
        if r["result"] != "reached":
            return r
        face(self.emu, "up")
        self.emu.press("a", hold=6, after=40)
        m = wait_menu("이수재의 컴퓨터")
        if m is None:
            return {"result": "no_pc"}
        choose(m, "이수재의 컴퓨터")
        m = wait_menu("포켓몬을 맡기다")
        if m is None:
            return {"result": "no_pc"}
        choose(m, "포켓몬을 맡기다")
        self.emu.step(90)
        from demos.pokemon.screen import read_line

        party = ram.party(self.emu)
        names = [species_name(self.rom, x["species"]) for x in party]
        want, nth = names[index], names[:index + 1].count(names[index])

        def shown():  # the selected Pokémon's name, in the panel on the left
            return read_line(self.emu, 10, 0, 10).strip("· ").split(" ")[0]
        seen = 1 if shown() == want and nth == 1 else 0
        at = 0
        while seen < nth and at < 8:  # down until the panel names it (as often as it occurs before)
            before_name = shown()
            self.emu.press("down", hold=4, after=30)
            for _ in range(10):
                if shown() != before_name:
                    break
                self.emu.step(6)
            at += 1
            if shown() == want:
                seen += 1
        if shown() != want:
            for _ in range(12):
                self.emu.press("b", hold=6, after=30)
            return {"result": "failed"}
        self.emu.press("a", hold=6, after=40)
        m = wait_menu("맡기다", 3)
        if m is not None:
            choose(m, "맡기다")
        for _ in range(60):  # the deposit is done when the party is one shorter
            if len(ram.party(self.emu)) < before:
                break
            self.emu.step(4)
        for _ in range(16):  # back out of the list, the PC and its texts
            if not menus(self.emu) and text_box(self.emu) is None and not ram.script_running(self.emu):
                break
            top = [x for x in menus(self.emu) if "스위치를 끄다" in x["options"]]
            if top:  # the PC's first menu: switch it off
                choose(top[0], "스위치를 끄다")
                continue
            self.emu.press("b", hold=6, after=30)
        self.leave_menus()  # whatever is still open of the PC
        done = len(ram.party(self.emu)) < before
        self.memory.actions.append("(컴퓨터에 포켓몬을 맡겼다)" if done else "(컴퓨터: 맡기지 못했다)")
        return {"result": "deposited" if done else "failed"}

    def battle_options(self, b: dict) -> dict[str, tuple]:
        names = B.move_names(self.rom_path)
        options: dict[str, tuple] = {}
        # only actions the game accepts: a move with no PP left is not offered; with no PP on
        # any move the game uses Struggle whatever is picked, so one move stays
        if not b["me"]["moves"]:  # the battle struct is not filled yet (just after a switch)
            return {}
        refused = self.__dict__.get("refused_moves", set())  # moves the game did not let us use
        usable = [(slot, move, pp) for slot, (move, pp) in enumerate(b["me"]["moves"]) if pp > 0
                  and (b["me"]["species"], move) not in refused]
        if not usable:  # every move with PP was taken for refused (a lost turn looks the same): they
            # stay; the first move, which the game turns into Struggle, only when none has PP
            # (shadow89b picked a move with no PP 1,800 times while two others had PP)
            usable = [(slot, move, pp) for slot, (move, pp) in enumerate(b["me"]["moves"]) if pp > 0]
        facts = {f["move"]: f for f in b["me"]["move_facts"]}
        for slot, move, pp in usable or [(0, b["me"]["moves"][0][0], 0)]:
            label = f"{names[move - 1]}({move_en(move)})을(를) 쓴다"
            f = facts.get(move, {})
            # what the fight menu shows (type, PP) and the move's power; no effectiveness, except
            # what the game itself said the last time this move hit this kind of foe
            seen = self.memory.__dict__.get("move_effects", {}).get((b["foe"]["name"], names[move - 1]))
            others = [u for u in usable if self.memory.__dict__.get("move_effects", {}).get(
                (b["foe"]["name"], names[u[1] - 1])) != "효과가 없었다"]
            if seen == "효과가 없었다" and others:
                continue  # the game said it does not affect this kind of foe (Tackle on a Gastly, 90 times),
                # and another move might (with none left, every move stays: a turn must be taken)
            options[label] = ("move", slot, f"기술타입 {f.get('type', '?')}, 위력 {f.get('power', '?')}, PP {pp}"
                              + (f". 이 상대에게 지난번에 썼을 때: {seen}" if seen else ""))
        party = ram.party(self.emu)
        active_slot = self.battle_slot(b, party)
        labels = self.party_labels(party)
        for i, m in enumerate(party):
            if getattr(self, "no_switch", False):
                break  # the game said the one out cannot come back (Mean Look): no switching this battle
            if getattr(self, "since_switch", 99) < 2:
                break  # fixed rule: after a switch the next two turns are fought (a switch every turn
                # let the foe hit for free; Victory Road, 30 switches against one Golbat)
            if m["hp"] > 0 and not m["egg"] and i != active_slot:
                options[f"{labels[i]}(으)로 교체한다"] = ("switch", i, self.mon_line(m))
        names = self.item_names()
        for item, qty in ram.pocket(self.emu, ram.NUM_ITEMS):
            label_item = names[item - 1] if 0 < item <= len(names) else "?"
            if label_item in self.__dict__.get("failed_items", set()):
                continue  # the game did not let it be used in this battle
            if label_item in HEAL_ITEMS and b["me"]["hp"] < b["me"]["max_hp"]:
                options[f"{label_item}을(를) {b['me']['name']}에게 쓴다"] = (
                    "item", (label_item, active_slot or 0), f"{qty}개 있음. {HEAL_ITEMS[label_item]}")
        step_now = self.memory.__dict__.get("step")
        named = not self.walkthrough or bool(step_now and b["foe"]["name"] in step_now[2]
                                             and b["foe"]["species"] not in {m["species"] for m in party})
        # (and not one the party already has: final755 caught four Woopers, then had no ball for the step)
        if named and self.walkthrough and len(party) >= 6 and "가르친" in step_now[2]:
            named = False  # (an HM learner caught with six goes to the box: s620's four Poliwags; the step's
            # deposit makes room first)
        if b["mode"] == "wild" and named:  # with six in the party a caught one goes to the PC's box (a full box
            # refuses the ball, and a refused item is not offered again in the battle); final-run
            # shadows met Ho-Oh with six and no ball to throw (pokegold engine/items/item_effects.asm).
            # Fixed rule: with a guide, balls only for a wild Pokémon the step names (final700-719
            # threw theirs at Zubat and Hoothoot, then had 29 won and no ball for the Mareep step)
            for item, qty in ram.pocket(self.emu, ram.NUM_BALLS):
                label_item = names[item - 1] if 0 < item <= len(names) else "?"
                if label_item in self.__dict__.get("failed_items", set()):
                    continue
                note = BALL_NOTES.get(label_item, "상대를 잡는다")
                where = ". 파티가 6마리라 잡으면 컴퓨터의 상자로 간다" if len(party) >= 6 else ""
                options[f"{label_item}을(를) 던진다"] = ("ball", label_item, f"{qty}개 있음. {note}{where}")
        step = self.memory.__dict__.get("step")
        to_beat = bool(self.walkthrough and step and b["foe"]["name"] in step[2]
                       and any(w in step[2] for w in ("쓰러뜨", "이긴", "싸우")))  # fixed rule: a foe the
        # guide names as one to knock out is not run from (the hideout's Electrodes, run from 670 times)
        if b["mode"] == "wild" and getattr(self, "run_tries", 0) < 3 and not to_beat:  # fixed rule: three tries at
            options["도망친다"] = ("run", None, "야생 포켓몬에게서 도망친다")  # running that did not end the
        return options  # battle, and running is not offered again in it (final82 tried 300 times)

    def abilities(self) -> frozenset:
        """The field moves the player can use: the HM is in the bag and someone knows the move."""
        held = set(ram.hms(self.emu))
        known = {mv for m in ram.party(self.emu) for mv in m["moves"]}
        return frozenset(name for hm, name in ((1, "cut"), (3, "surf"), (6, "whirlpool"), (7, "waterfall"))
                         if hm in held and ram.HM_MOVES[hm] in known)

    def main_area(self, m) -> int | None:
        """A building's main part: its largest area (the Goldenrod switch room, not the entrance
        corridors that share its map). Towns and routes have no main part."""
        from demos.pokemon.labels import SPECIAL_MAPS, building_label
        from demos.pokemon.maps import TILESET_TABLE, region_graph

        if self.rom_path not in TILESET_TABLE or building_label(*m) not in SPECIAL_MAPS.values():
            return None  # only named buildings (a cave floor or a gym floor has no main part)
        label = region_graph(self.rom_path, self.abilities())[0].get(m)
        if not label:
            return None
        sizes: dict[int, int] = {}
        for row in label:
            for v in row:
                if v >= 0:
                    sizes[v] = sizes.get(v, 0) + 1
        if len(sizes) < 2:
            return None
        first, second = sorted(sizes.values(), reverse=True)[:2]
        # (only when it is clearly the main part: the S.S. Aqua's cabins are three rooms of 50, 47 and
        # 45 tiles, and k8 never entered the third, the step's, the largest standing for all three)
        return max(sizes, key=sizes.get) if first >= 2 * second else None

    def player_areas(self, view) -> set:
        from demos.pokemon.maps import TILESET_TABLE, region_graph

        if self.rom_path not in TILESET_TABLE:
            return set()
        label = region_graph(self.rom_path, self.abilities())[0].get(view.map) or []
        x, y = view.player
        near = [(x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return {label[b][a] for a, b in near if 0 <= b < len(label) and 0 <= a < len(label[0]) and label[b][a] >= 0}

    def at(self, view, targets, areas=None) -> bool:
        """Whether the player is at one of the target maps (in a building's main part, or in
        one of the given areas: where an unreachable gym leader stands)."""
        if view.map not in targets:
            return False
        if areas:
            return bool(self.player_areas(view) & {a for m, a in areas if m == view.map})
        main = self.main_area(view.map)
        if main is None:
            return True
        return main in self.player_areas(view)

    def link_in_my_area(self, view, dest) -> bool:
        """Whether a link to `dest` leaves from the part of this map the player is in (on the
        area-level map): only then does not reaching it say the way is closed (a person, the
        story), rather than that it belongs to another part of the map."""
        from demos.pokemon.maps import TILESET_TABLE, region_graph

        if self.rom_path not in TILESET_TABLE:
            return True
        label = region_graph(self.rom_path, self.abilities())[0].get(view.map)
        if not label:
            return True
        h, w = len(label), len(label[0])

        def area(x, y):
            near = [(x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            return {label[b][a] for a, b in near if 0 <= b < h and 0 <= a < w and label[b][a] >= 0}

        mine = area(*view.player)
        exits = [(wp.x, wp.y) for wp in view.warps if tuple(wp.to) == tuple(dest)]
        for side, to in view.connections.items():
            if tuple(to) == tuple(dest):
                exits += {"north": [(x, 0) for x in range(w)], "south": [(x, h - 1) for x in range(w)],
                          "west": [(0, y) for y in range(h)], "east": [(w - 1, y) for y in range(h)]}[side]
        return any(area(x, y) & mine for x, y in exits)

    def bag_snapshot(self) -> tuple:
        """The key items and HMs held: what can change what a sign or a door answers."""
        return tuple(ram.key_items(self.emu)) + tuple(100 + k for k in ram.hms(self.emu))

    def item_names(self) -> list[str]:
        if not hasattr(self, "_item_names"):
            from demos.pokemon.text import string_list
            self._item_names = string_list(self.rom, 0x1B0000, 255)[0]
        return self._item_names

    def _item_count(self, name: str) -> int:
        names = self.item_names()
        return sum(q for pocket in (ram.NUM_ITEMS, ram.NUM_BALLS) for item, q in ram.pocket(self.emu, pocket)
                   if 0 < item <= len(names) and names[item - 1] == name)

    EFFECTS = (("효과는 굉장했다", "효과가 굉장했다"), ("효과는 조금 부족", "효과가 조금 부족했다"),
               ("효과가 없", "효과가 없었다"))

    def note_move_effects(self, pages: list[str]) -> None:
        """What the game said after one of our moves hit this kind of foe ("효과는 굉장했다",
        "효과가 없는 것 같다"), kept per foe species and move: a fact the player saw."""
        last = getattr(self, "_last_move", None)  # (move name, foe name) of the move chosen
        if not last:
            return
        move, foe = last
        for i, page in enumerate(pages):
            if not (page.endswith(f"의 {move}!") or f"{move}를(을) 사용했다" in page) or page.startswith("적의"):
                continue
            nxt = pages[i + 1] if i + 1 < len(pages) else ""
            said = next((text for key, text in self.EFFECTS if key in nxt), None)
            if said is None and any(w in nxt for w in ("빗나갔", "실패", "않았다")):
                self.note_failure(f"{move} → {foe}: {'빗나갔다' if '빗나갔' in nxt else '실패했다'}", battle=True)
                self._last_move = None
                return
            effects = self.memory.__dict__.setdefault("move_effects", {})
            effects[(foe, move)] = said or "보통"
            if said in ("효과가 없었다", "효과가 조금 부족했다"):
                self.note_failure(f"{move} → {foe}: {said}", battle=True)
            self._last_move = None
            return

    def battle_decision(self, b: dict) -> None:
        me, foe = b["me"], b["foe"]
        chosen = getattr(self, "_move_pending", None)  # (species, move, PP before, pages) of our last
        if chosen and chosen[0] == me["species"]:  # move
            now = dict(me["moves"]).get(chosen[1])
            since = self.memory.battle_pages[chosen[3]:]
            # its PP did not go down and the foe did not move either: the game refused it and gave
            # the menu back (Disable), rather than a turn lost to sleep or a flinch
            once = self.__dict__.setdefault("refused_once", set())
            if now is not None and now >= chosen[2] and not any(p.startswith("적의") for p in since) \
                    and (chosen[0], chosen[1]) not in once:
                once.add((chosen[0], chosen[1]))  # the first time it may be a press the game dropped
                # (17-20% of chapter 8's move choices in e4 played no turn and lost the best move for the battle)
            elif now is not None and now >= chosen[2] and not any(p.startswith("적의") for p in since):
                self.__dict__.setdefault("refused_moves", set()).add((chosen[0], chosen[1]))  # (Disable)
                self.memory.battle_pages.append(f"({B.move_names(self.rom_path)[chosen[1] - 1]}을(를) 쓰지 못했다)")
                self.note_failure(f"{B.move_names(self.rom_path)[chosen[1] - 1]}: 쓰지 못했다", battle=True)
            else:
                once.discard((chosen[0], chosen[1]))  # it was used: a later miss starts afresh
        self._move_pending = None
        pending = getattr(self, "_item_pending", None)
        if pending:  # an item Bobcat chose last turn that was not used up: the game refused it
            if self._item_count(pending[0]) >= pending[1]:
                self.__dict__.setdefault("failed_items", set()).add(pending[0])
                self.memory.battle_pages.append(f"({pending[0]}을(를) 쓰지 못했다)")
                self.note_failure(f"{pending[0]}: 쓰지 못했다", battle=True)
            self._item_pending = None
        hud = [x for x in self.hud_lines() if not x.startswith("[지금 할 일")]  # (the step is added below)
        state = ("\n".join(hud) + "\n[내 포켓몬] " + " / ".join(self.mon_line(m, moves=False) for m in ram.party(self.emu))
                 + f"\n[전투] {'야생 포켓몬' if b['mode'] == 'wild' else '트레이너'}와 싸우는 중"
                 + f"\n내 포켓몬: {me['name']}({species_en(me['species'])}) 타입 {'/'.join(me['type_names'])} Lv{me['level']}"
                 + f" HP {me['hp']}/{me['max_hp']} {B.status_name(me['status'])}".rstrip()
                 # the opponent's types are not on the battle screen: Bobcat has to know them
                 + f"\n상대: {foe['name']}({species_en(foe['species'])}) Lv{foe['level']}"
                 + f" HP {round(100 * foe['hp'] / max(1, foe['max_hp']))}% {B.status_name(foe['status'])}".rstrip())
        if self.memory.battle_pages:
            state += "\n[전투 기록] " + " / ".join(self.memory.battle_pages[-4:])
        step = self.memory.__dict__.get("step")
        instructions = "이번 턴에 할 행동 하나를 고른다. 상성에서 유리한 포켓몬과 기술로 싸운다."
        if self.walkthrough and step:  # the guide's step, as in the overworld (the hideout's step says
            state += f"\n[지금 할 일: 공략집 {step[1] + 1}단계] {step[2]}"  # to knock the Electrodes out;
            # final82 ran from them 50 times)
        if self.walkthrough and step and b["mode"] == "wild" and "잡" in step[2]:
            instructions += " 지금 할 일이 잡으라는 포켓몬이면 HP를 줄인 뒤 볼을 던져 잡는다."
        self._party_screens = 0  # a battle question between party screens
        options = self.battle_options(b)
        if not options:
            self.emu.step(20)
            return
        # fixed rule: an action chosen 8 times in a row in this battle with nothing changing (no HP
        # on either side, no PP, the same two Pokémon) did not happen: it is set aside for this
        # battle (final111 switched 1,500 times to a Rattata that was already out, the game saying
        # so each time; final115 picked Ember 1,500 times and the turn never came)
        mark = (me["species"], me["hp"], foe["species"], foe["hp"], tuple(pp for _, pp in me["moves"]))
        trail = self.__dict__.setdefault("_battle_trail", [])
        stuck = self.__dict__.setdefault("stuck_actions", set())
        if len(trail) >= 8 and len({t for t in trail[-8:]}) == 1 and trail[-1][1] == mark:
            stuck.add(trail[-1][0])
            trail.clear()
        if stuck and any(k not in stuck for k in options):
            options = {k: v for k, v in options.items() if k not in stuck}
        balls = [k for k, v in options.items() if v[0] == "ball"]
        label = None
        if balls and self.walkthrough and step and b["mode"] == "wild" and "잡" in step[2]:  # (the step names it)
            # the step catches a Pokémon: whether this one is it is asked on its own (a Noul);
            # yes means a ball is thrown this turn
            started = time.perf_counter()
            answers, tokens, status = self.policy.ask_many(state, {"catch": {
                "type": "noul", "instructions": "지금 할 일로 보아 이 야생 포켓몬을 볼로 잡아야 하는가?"}})
            p = float((answers.get("catch") or {}).get("noul") or 0.0)
            self.decisions.append(Decision("catch", ["잡는다", "잡지 않는다"], "잡는다" if p >= 0.5 else "잡지 않는다",
                                           p, tokens, (time.perf_counter() - started) * 1000, status))
            if self.log_path:
                with self.log_path.open("a") as f:
                    f.write(json.dumps({"t": time.time(), "kind": "catch", "chosen": "잡는다" if p >= 0.5 else "잡지 않는다",
                                        "p": p, "tokens": tokens, "ms": 0, "n_options": 2, "status": status,
                                        "map": list(ram.position(self.emu)["map"]), "frames": self.emu.frames,
                                        "foe": foe.get("name"), **self.row_extra()}, ensure_ascii=False) + "\n")
            if p >= 0.5:  # which ball, when there are kinds to choose from
                label = balls[0] if len(balls) == 1 else self.ask(
                    "ball", state, "던질 볼 하나를 고른다.", {k: options[k][2] for k in balls})
        if label is None:
            # each answer as the buttons that give it: the main menu's ▶ to 싸우다/포켓몬/가방/도망치다
            # and A, then the move or the Pokémon in the list that opens
            here = B._cursor_at(self.emu)

            def main_keys(action):
                if here is None:
                    return ""
                tx, ty = B.MAIN_CURSOR[action]
                keys = ([("→" if tx > here[0] else "←")] if tx != here[0] else []) + \
                       ([("↓" if ty > here[1] else "↑")] if ty != here[1] else [])
                return " ".join(keys + ["A"])
            menu = {"move": "fight", "run": "run", "switch": "pokemon", "item": "pack", "ball": "pack"}
            self._planned = {}
            for k, (kind_k, target_k, _) in options.items():
                keys = main_keys(menu.get(kind_k, "fight"))
                if keys:
                    n = target_k + 1 if isinstance(target_k, int) else None
                    then = {"move": f" ▸ 기술 {n}번째 A" if n else "", "switch": f" ▸ {n}번째 포켓몬 A" if n else "",
                            "item": " ▸ 가방에서 고른다", "ball": " ▸ 가방에서 고른다"}.get(kind_k, "")
                    self._planned[k] = keys + then
            label = self.ask("battle", state, instructions, {k: self.with_keys(k, v[2]) for k, v in options.items()})
        kind, target, _ = options[label]
        self.memory.battle_actions.append(label)
        trail.append((label, mark))
        del trail[:-8]
        self.since_switch = 0 if kind == "switch" else getattr(self, "since_switch", 99) + 1
        self._last_move = (label.split("(")[0], foe["name"]) if kind == "move" else None
        if kind == "move":
            move, pp = me["moves"][target]
            self._move_pending = (me["species"], move, pp, len(self.memory.battle_pages))
        if kind == "move":
            if B.choose_main(self.emu, "fight"):
                B.choose_move(self.emu, target)
        elif kind == "run":
            self.run_tries = getattr(self, "run_tries", 0) + 1
            B.choose_main(self.emu, "run")
        elif kind == "switch":
            self.switch_to(target)
        elif kind in ("item", "ball"):
            name = target[0] if kind == "item" else target
            self._item_pending = (name, self._item_count(name))
            used = B.use_item(self.emu, name, target[1] if kind == "item" else None)
            if not used and B.read_battle(self.emu) is not None:  # the bag drops presses now and then:
                self.emu.step(30)  # once more before it counts as refused (test86b's Slowpoke well: a
                used = B.use_item(self.emu, name, target[1] if kind == "item" else None)  # ball Bobcat
            if not used:  # chose was marked unusable, balls were no longer offered, and it ran)
                self.__dict__.setdefault("failed_items", set()).add(name)
                self.memory.battle_pages.append(f"({name}을(를) 쓰지 못했다)")

    def switch_to(self, index: int) -> None:
        """Battle party screen: wait for it, put the ▶ on the chosen Pokémon (row 1 + 2 * slot),
        press A, then 바꾸다 in the submenu. Carrying out Bobcat's choice, not a new decision."""
        from demos.pokemon.screen import cursor_cells, menus, read_line

        if not B.choose_main(self.emu, "pokemon"):
            return
        self._pick_on_party_screen(index)

    def _pick_on_party_screen(self, index: int) -> None:
        """On the battle party screen: put the ▶ on party slot `index` and send it out."""
        from demos.pokemon.screen import cursor_cells, menus, read_line

        for _ in range(40):
            if "골라" in read_line(self.emu, 15, 0, 20):
                break
            self.emu.step(4)
        rows = []
        for _ in range(30):  # the ▶ appears a few frames after the list
            rows = sorted(r for c, r in cursor_cells(self.emu, cols=range(0, 1)))
            if rows:
                break
            self.emu.step(2)
        if not rows:
            for _ in range(index):
                self.emu.press("down", hold=4, after=12)
        for _ in range(12):
            if not rows or rows[0] == 1 + 2 * index:
                break
            self.emu.press("down" if rows[0] < 1 + 2 * index else "up", hold=4, after=12)
            rows = sorted(r for c, r in cursor_cells(self.emu, cols=range(0, 1))) or rows
        self.emu.press("a", hold=4, after=20)
        def submenu():
            return [m for m in menus(self.emu) if m["options"] and m["options"][0].endswith(("바꾸다", "꺼내다"))]
        for _ in range(40):
            if submenu():
                break
            self.emu.step(4)
        for _ in range(3):  # a menu takes input a few frames after it is drawn: press until it closes
            sub = submenu()
            if not sub:
                break
            self.emu.step(10)
            for _ in range(sub[0]["selected"]):
                self.emu.press("up", hold=4, after=10)
            self.emu.press("a", hold=6, after=20)
        # the game can refuse ("야돈를(을) 돌아오게 할 수 없다!": a trapping move): a fact of
        # this battle, so switching is not offered again in it
        for _ in range(30):
            lines = " ".join(read_line(self.emu, r, 0, 20, single=True) for r in (13, 14, 15, 16))
            if "할 수 없" in lines:
                self.no_switch = True
                self.memory.battle_pages.append("(교체할 수 없다)")
                break
            self.emu.step(4)

    @staticmethod
    def battle_slot(b: dict, party: list[dict]) -> int | None:
        """The party slot of the Pokémon out in battle: the one whose species, level, HP and
        stats match the battle struct (three Rattatas at full HP are told apart by their stats)."""
        me = b["me"]
        best, score = None, -1
        for i, m in enumerate(party):
            if m["species"] != me["species"] or m["egg"]:
                continue
            s = (m["level"] == me["level"]) + (m["hp"] == me["hp"]) + (m["max_hp"] == me["max_hp"]) \
                + 2 * (m["stats"] == list(me.get("stats") or []))
            if s > score:
                best, score = i, s
        return best

    def party_labels(self, party: list[dict]) -> list[str]:
        """Party members as options: species and level, numbered when two would read the same."""
        base = [f"{species_name(self.rom, m['species'])}({species_en(m['species'])}) Lv{m['level']}" for m in party]
        return [b + (f" ({base[:i + 1].count(b)}번째)" if base.count(b) > 1 else "") for i, b in enumerate(base)]

    def battle_party_choice(self) -> str:
        """The party screen in battle ("어느 포켓몬을 꺼내겠습니까?"): Bobcat picks who goes out
        among the Pokémon that can fight and are not already out, or to keep the one out."""
        b = B.read_battle(self.emu)
        party = ram.party(self.emu)
        active_up = b is not None and b["me"]["hp"] > 0
        options: dict[str, tuple] = {}
        out_slot = self.battle_slot(b, party) if b is not None else None
        labels = self.party_labels(party)
        out = self.__dict__.setdefault("already_out", set())  # the game said "이미 나가 있습니다" to
        last = getattr(self, "_last_party_pick", None)  # this pick: three Rattatas of one level looked
        if last is not None and any("이미 나가 있" in p for p in self.memory.battle_pages[-3:]):
            out.add(last)  # alike, and final111 sent the one already out 1,500 times
        self._last_party_pick = None
        again = self._party_screens = getattr(self, "_party_screens", 0) + 1  # in a row (battle_decision resets)
        if again >= 2 and last is not None:  # the screen came back after that pick: it did not go out (it
            out.add(last)  # had fainted, its party HP not yet zero; final550 picked it 800 times)
        for i, m in enumerate(party):
            if m["hp"] > 0 and not m["egg"] and i != out_slot and i not in out:
                options[f"{labels[i]}(으)로 바꾼다"] = (i, self.mon_line(m))
        if again > 3:  # the screen stays after B: it wants one sent out (final540: "바꾸지 않는다" and B
            active_up = False  # 7,000 times in Morty's gym, the RAM's HP of the one out not yet zero)
            options = {k: v for k, v in options.items()}
        if active_up:
            options["바꾸지 않는다"] = (None, "지금 나와 있는 포켓몬으로 계속 싸운다")
            if getattr(self, "no_switch", False):
                options = {"바꾸지 않는다": options["바꾸지 않는다"]}
        if not options and not active_up:  # one must go out (the one out fainted): any that can fight,
            # whatever was marked (final462: two Lv5 Caterpies alike, both set aside, B forever)
            options = {f"{labels[i]}(으)로 바꾼다": (i, self.mon_line(m)) for i, m in enumerate(party)
                       if m["hp"] > 0 and not m["egg"]}
        if not options:
            self.emu.press("b", hold=6, after=20)
            return "party_back"
        state = self.short_state()
        if b is not None:
            foe = b["foe"]
            state += (f"\n[전투] 상대: {foe['name']}({species_en(foe['species'])})"
                      f" Lv{foe['level']} HP {round(100 * foe['hp'] / max(1, foe['max_hp']))}%")
        label = self.ask("battle", state, "내보낼 포켓몬을 고른다. 상성에서 유리한 포켓몬과 기술로 싸운다.",
                         {k: v[1] for k, v in options.items()})
        self.memory.battle_actions.append(label)
        index = options[label][0]
        if index is None:
            for _ in range(2):
                self.emu.press("b", hold=6, after=20)
        else:
            self._last_party_pick = index
            self._pick_on_party_screen(index)
        return "party"

    def list_decision(self, lm: dict) -> str:
        """An unframed list (a shop's goods): Bobcat picks a line; in a shop that is a purchase
        of one, and an item that could not be bought (money unchanged) is not offered again."""
        from demos.pokemon.labels import map_constant

        names = set(self.item_names())
        goods = [o for o in lm["options"] if "그만" not in o]
        in_shop = map_constant(*ram.position(self.emu)["map"]).endswith("MART") or (
            bool(goods) and all(o in names for o in goods))  # a list of items sold anywhere (the
        # Goldenrod Underground's herb shop: final190 picked an herb it could not afford and answered
        # its price for 3,600 decisions)
        if in_shop:
            self.shop_goods = [o for o in lm["options"] if "그만" not in o]
        options = [o for o in lm["options"] if o not in self.memory.__dict__.setdefault("unaffordable", set())]
        if in_shop and options and not any("그만" in o for o in options):
            options.append("그만둔다")  # leaving is always one of the answers (B)
        if not options or (in_shop and all("그만" in o for o in options)):
            self.emu.press("b", hold=6, after=20)
            return "list_back"
        state = self.short_state() + f"\n[돈] {ram.money(self.emu)}원\n[목록] " + " / ".join(options)

        def list_keys(o):
            if o not in lm["options"]:
                return "B"
            d = lm["options"].index(o) - lm["selected"]
            return ("↓" if d > 0 else "↑") + (str(abs(d)) if abs(d) > 1 else "") + " A" if d else "A"
        self._planned = {o: list_keys(o) for o in options}
        about = {o: f"[{self._planned[o]}]" for o in options}
        if in_shop:  # facts beside each good: how many the bag holds, and whether the step names it
            # (e8's Elite Four games had 10,000-40,000 in money and no medicine, the step to buy 8 lapsed)
            item_names = self.item_names()
            have: dict[str, int] = {}
            for pocket in (ram.NUM_ITEMS, ram.NUM_BALLS):
                for i, q in ram.pocket(self.emu, pocket):
                    if 0 < i <= len(item_names):
                        have[item_names[i - 1]] = have.get(item_names[i - 1], 0) + q
            step_text = (self.memory.__dict__.get("step") or (0, 0, ""))[2] or ""
            for o in options:
                if "그만" not in o:
                    about[o] += f" 가방에 {have.get(o, 0)}개" + (". 지금 할 일에 나온 물건" if o in step_text else "")
        label = self.ask("shop" if in_shop else "list", state,
                         "살 물건 하나를 고르거나 그만둔다." if in_shop else "목록에서 하나를 고른다.", about)
        if label == "그만둔다" and label not in lm["options"]:
            self.emu.press("b", hold=6, after=20)
            return "list_back"
        from demos.pokemon.screen import list_menu

        target = lm["options"].index(label)
        selected = lm["selected"]
        for _ in range(2 * len(lm["options"]) + 4):  # each press checked on the ▶ read again: a dropped
            if selected == target:  # press bought the line above (op7n12 chose 몬스터볼 and was sold
                break  # 목탄 it could not pay for; the balls were then marked unaffordable, 720 decisions)
            self.emu.press("down" if target > selected else "up", hold=8, after=12)  # (a 4-frame press
            self.emu.step(6)  # is never taken in a mart's list: tested on op7n12's save, 6 and 12 move it)
            now = list_menu(self.emu)
            if now and now["options"] == lm["options"]:
                selected = now["selected"]
            else:  # the list scrolled or is not readable: the press counts as taken
                selected += 1 if target > selected else -1
        if in_shop and "그만" not in label:
            self.buy_plan = {"item": label, "money": ram.money(self.emu), "map": ram.position(self.emu)["map"]}
        self.emu.press("a", hold=6, after=20)
        return "list"

    def leave_menus(self) -> None:
        """Out of every menu on screen: B, and a PC's first menu by 스위치를 끄다 (B there was dropped
        while it redrew; final433, final457 and final535 went round PC menus for hundreds of answers)."""
        for _ in range(10):
            self.emu.step(24)
            shown = menus(self.emu)
            off = [m for m in shown if "스위치를 끄다" in m["options"]]
            if off:
                target = off[0]["options"].index("스위치를 끄다")
                self._move_cursor(off[0], target)
                self._confirm(dict(off[0], _target=target))
            elif shown:
                self.emu.press("b", hold=6, after=30)
            else:
                break
        for _ in range(4):  # the PC's goodbye text
            self.emu.step(30)
            if text_box(self.emu) is None:
                break
            self.emu.press("b", hold=6, after=20)

    def card_names(self) -> list[str]:
        """The Pokégear's cards beyond the clock and phone, as the key items line lists them."""
        cards = ram.pokegear_cards(self.emu)
        return [name for card, name in (("라디오", "라디오카드"), ("확장", "확장 카드")) if card in cards]

    def radio_playing(self) -> bool:
        """The Poké Flute station tuned on this map since the player came in: the map's music is
        the station's until the next map (pokegold engine/pokegear/pokegear.asm keeps it on exit)."""
        on = self.memory.__dict__.get("radio_on")
        return bool(on) and tuple(on[0]) == ram.position(self.emu)["map"] and on[1] == len(self.memory.visit_order)

    def heal_options(self) -> list[tuple[str, tuple, str]]:
        """Medicine from the bag outside battle: for each party Pokémon under half its HP (or
        fainted, with a Revive), the item that heals it best of those held. Not where a Pokémon
        Center heals for free (its map), and not in battle (the battle options have their own)."""
        from demos.pokemon.labels import map_constant

        if B.read_battle(self.emu) is not None or map_constant(*ram.position(self.emu)["map"]).endswith("POKECENTER_1F"):
            return []
        names = self.item_names()
        held = {names[i - 1]: q for i, q in ram.pocket(self.emu, ram.NUM_ITEMS) if 0 < i <= len(names)}
        heal = [n for n in HEAL_ITEMS if held.get(n)]
        revive = [n for n in REVIVES if held.get(n)]
        out = []
        party = ram.party(self.emu)
        labels = self.party_labels(party)
        failed = self.memory.__dict__.get("heal_failed", {})
        for i, m in enumerate(party):
            if m["egg"]:
                continue
            if m["hp"] == 0 and revive:
                item = revive[0]
                out.append((f"{item}을(를) {labels[i]}에게 쓴다", (item, i), f"{held[item]}개 있음. {REVIVES[item]}. 지금 기절"))
            elif 0 < m["hp"] < m["max_hp"] / 2 and heal:
                def amount(n):
                    return 999 if "모두" in HEAL_ITEMS[n] else int("".join(ch for ch in HEAL_ITEMS[n] if ch.isdigit()) or 0)
                missing = m["max_hp"] - m["hp"]
                enough = [n for n in heal if amount(n) >= missing]  # the smallest that heals it all, else the largest
                item = min(enough, key=amount) if enough else max(heal, key=amount)
                out.append((f"{item}을(를) {labels[i]}에게 쓴다", (item, i),
                            f"{held[item]}개 있음. {HEAL_ITEMS[item]}. HP {m['hp']}/{m['max_hp']}"))
        return [o for o in out if self.clock >= failed.get(tuple(o[1]), 0)]

    def use_item_on(self, item: str, slot: int) -> dict:
        """START -> 가방 -> the item (found pocket by pocket) -> 사용하다 -> the Pokémon; its words are
        read, then the bag and the menu are closed. Read from the screen at each step."""
        def wait_for(test, frames=200):
            for _ in range(frames // 2):
                found = test()
                if found:
                    return found
                self.emu.step(2)
            return None

        def menu_with(word):
            return lambda: [m for m in menus(self.emu) if any(word in o for o in m["options"])]

        before = ram.party(self.emu)[slot]["hp"]
        for _ in range(30):
            if text_box(self.emu) is None:
                break
            self.emu.press("a", hold=6, after=30)
        self.emu.step(20)
        self.emu.press("start", hold=8, after=20)
        m = wait_for(menu_with("가방"))
        ok = False
        if m:
            self._move_cursor(m[0], m[0]["options"].index("가방"))
            self.emu.press("a", hold=8, after=20)
            self.emu.step(60)
            if B.pick_bag_item(self.emu, item):
                use = wait_for(menu_with("사용하다"), 120)
                if use:
                    self.emu.step(20)
                    for _ in range((use[0]["options"].index("사용하다") - use[0].get("selected", 0)) % len(use[0]["options"])):
                        self.emu.press("down", hold=6, after=14)
                    self.emu.press("a", hold=8, after=20)
                    self.emu.step(60)
                    B.pick_party_slot(self.emu, slot)
                    self.emu.step(60)
                    r = advance(self.emu, self.memory.pages)
                    ok = ram.party(self.emu)[slot]["hp"] > before
        for _ in range(6):
            self.emu.press("b", hold=6, after=30)
        if not ok:
            self.note_failure(f"{item}을(를) 쓰지 못했다")
        else:
            self.memory.actions.append(f"({item}: {before} -> {ram.party(self.emu)[slot]['hp']})")
        return {"result": "arrived" if ok else "blocked"}

    def fly_targets(self, view) -> list[tuple[str, int]]:
        """Where Fly can take the player now: outdoors, with the Storm Badge and a party Pokémon that
        knows Fly, to a fly-map town visited before (other than this one) that the guide's chapter
        or the dialog names. (town, party slot of the flier)"""
        if not ram.read(self.emu, ram.JOHTO_BADGES) & (1 << 4) or ram.read(self.emu, ram.PLAYER_STATE) == 4:
            return []
        party = ram.party(self.emu)
        slot = next((i for i, m in enumerate(party) if not m["egg"] and FLY in m["moves"]), None)
        here = place_label(self.rom_path, *view.map)
        if slot is None or not (here in FLY_TOWNS or here.endswith("번 도로")):
            return []  # (only outdoors: a town or a route)
        import re

        route = re.match(r"(\d+)번 도로", here)
        kanto = here in KANTO_FLY - {"석영고원"} or bool(route and (int(route[1]) <= 25 or int(route[1]) == 28))
        visited = {place_label(self.rom_path, *m) for m in self.memory.visits} & (KANTO_FLY if kanto else JOHTO_FLY)
        step = (self.memory.__dict__.get("step") or (0, 0, ""))[2]  # the step's places, and the last places heard
        heard = sorted(self.memory.heard_where, key=lambda h: self.memory.heard_where[h][0])[-3:]
        named = [t for t in FLY_TOWNS if t in visited and t != here and (t in step or any(t in h for h in heard))]
        return [(t, slot) for t in named]

    def fly_to(self, town: str, slot: int) -> dict:
        """START -> 포켓몬 -> the Pokémon with Fly -> 공중날기 -> UP through the fly map's towns until
        it reads `town` (RIGHT for the other region if it is not in this one) -> A. Read from the
        screen at each step; a town not found backs out and is said in the next requests."""
        def wait_for(test, frames=200):
            for _ in range(frames // 2):
                found = test()
                if found:
                    return found
                self.emu.step(2)
            return None

        def menu_with(word):
            return lambda: [m for m in menus(self.emu) if any(word in o for o in m["options"])]

        def fly_map_name():
            line = read_line(self.emu, 0, 0, 20).replace("·", " ").strip()
            return line.split("어디에", 1)[1].strip() if "어디에" in line else None

        start_map = ram.position(self.emu)["map"]
        for _ in range(30):  # a phone call or words on screen first
            if text_box(self.emu) is None:
                break
            self.emu.press("a", hold=6, after=30)
        self.emu.step(20)
        self.emu.press("start", hold=8, after=20)
        m = wait_for(menu_with("포켓몬"))
        if m:
            self._move_cursor(m[0], m[0]["options"].index("포켓몬"))
            self.emu.press("a", hold=8, after=20)
            self.emu.step(80)
            B.pick_party_slot(self.emu, slot)
            sub = wait_for(menu_with("공중날기"), 120)
            if sub:  # (the party submenu: plain presses from the ▶'s row; _move_cursor reads it wrongly)
                self.emu.step(20)  # (a menu drops presses for a few frames after it is drawn)
                for _ in range((sub[0]["options"].index("공중날기") - sub[0].get("selected", 0)) % len(sub[0]["options"])):
                    self.emu.press("down", hold=6, after=14)
                for _ in range(5):  # A until the fly map is up
                    self.emu.press("a", hold=8, after=20)
                    if wait_for(fly_map_name, 160):
                        break
                for _region in range(2):
                    seen = []
                    for _ in range(26):
                        name = fly_map_name()
                        if name == town:
                            self.emu.press("a", hold=8, after=20)
                            for _ in range(60):  # the flight, then the town
                                self.emu.step(20)
                                if ram.position(self.emu)["map"] != start_map and not ram.script_running(self.emu):
                                    self.emu.step(60)
                                    self.memory.actions.append(f"(공중날기: {town})")
                                    return {"result": "arrived", "flew": town}
                            break
                        if name in seen[:1] and len(seen) > 1:
                            break  # round the whole list
                        seen.append(name)
                        self.emu.press("up", hold=6, after=16)
                    self.emu.press("right", hold=6, after=40)  # the other region's map
        for _ in range(6):
            self.emu.press("b", hold=6, after=30)
        self.note_failure(f"공중날기로 {town}에 가지 못했다")
        return {"result": "blocked"}

    def tune_radio(self, knob: int) -> dict:
        """START -> 포켓기어 -> RIGHT to the radio card -> UP or DOWN one press at a time until the
        tuning knob (wRadioTuningKnob, 2 a press) reads `knob` -> B, B. The Pokégear opens on its
        clock; RIGHT goes card by card and stops at the radio, the last."""
        def wait_for(test, frames=160):
            for _ in range(frames // 2):
                found = test()
                if found:
                    return found
                self.emu.step(2)
            return None

        def gear_menu():
            return [m for m in menus(self.emu) if any("포켓기어" in o for o in m["options"])]

        self.emu.step(20)
        self.emu.press("start", hold=8, after=20)
        start = wait_for(gear_menu)
        if not start:
            self.emu.press("b", hold=6, after=30)
            self.note_failure("START 메뉴에서 포켓기어를 찾지 못했다")
            return {"result": "no menu"}
        self.emu.step(16)
        self._move_cursor(start[0], next(i for i, o in enumerate(start[0]["options"]) if "포켓기어" in o))
        self.emu.step(8)
        self.emu.press("a", hold=8, after=20)
        self.emu.step(90)  # the Pokégear draws its clock card
        for _ in range(3):
            self.emu.press("right", hold=6, after=30)
        still = 0
        for _ in range(80):
            now = ram.read(self.emu, ram.RADIO_KNOB)
            if now == knob:
                break
            self.emu.press("up" if now < knob else "down", hold=4, after=12)
            moved = ram.read(self.emu, ram.RADIO_KNOB) != now
            still = 0 if moved else still + 1
            if still >= 4:  # not on the radio card yet
                self.emu.press("right", hold=6, after=30)
                still = 0
        self.emu.step(90)  # the station comes in
        tuned = ram.read(self.emu, ram.RADIO_KNOB) == knob
        station = " ".join(t for t in (read_line(self.emu, r, 1, 19) for r in range(8, 16)) if t)
        self.emu.press("b", hold=6, after=40)  # out of the Pokégear, back to the START menu, which
        wait_for(gear_menu, 240)  # takes a moment to be drawn again; B closes it (B in the field
        self.emu.press("b", hold=6, after=30)  # does nothing)
        for _ in range(3):
            self.emu.step(30)
            if not gear_menu():
                break
            self.emu.press("b", hold=6, after=30)
        self.emu.step(20)
        pos = ram.position(self.emu)
        if tuned:
            self.memory.radio_on = (list(pos["map"]), len(self.memory.visit_order))
            self.memory.actions.append("(포켓기어 라디오: 20.0)")
        else:
            self.note_failure("포켓기어 라디오를 20.0에 맞추지 못했다")
        return {"result": "tuned" if tuned else "not tuned", "station": station[:40]}

    def open_bag_item(self, name: str, action: str = "사용하다") -> bool:
        """START -> 가방 -> the item -> 사용하다, outside battle, patiently (menus drop presses
        for a few frames after they are drawn, and a pocket takes ~75 frames to come up). The
        prompts that follow are read by the loop (the yes/no, the party screen, a move to forget)."""
        from demos.pokemon.screen import list_menu

        def wait_for(test, frames=160):
            for _ in range(frames // 2):
                found = test()
                if found:
                    return found
                self.emu.step(2)
            return None

        self.emu.step(20)
        self.emu.press("start", hold=8, after=20)
        start = wait_for(lambda: [m for m in menus(self.emu) if "가방" in m["options"]])
        if not start:
            self.emu.press("b", hold=6, after=30)
            return False
        self.emu.step(16)
        self._move_cursor(start[0], start[0]["options"].index("가방"))
        self.emu.step(8)
        self.emu.press("a", hold=8, after=20)
        if not wait_for(lambda: list_menu(self.emu), 240):
            for _ in range(3):
                self.emu.press("b", hold=6, after=30)
            return False
        for _ in range(6):  # pocket by pocket until the item's row shows (the TM pocket draws slowly)
            lm = wait_for(lambda: (lambda x: x if x and any(x["options"]) else None)(list_menu(self.emu)), 300)
            still = 0
            for _ in range(30):  # a pocket shows five lines: scroll down until it shows or ends
                if not lm or name in lm["options"] or still >= 3:
                    break
                before = (tuple(lm["options"]), lm["selected"])
                self.emu.press("down", hold=8, after=16)
                lm = list_menu(self.emu) or lm
                still = still + 1 if (tuple(lm["options"]), lm["selected"]) == before else 0
            if lm and name in lm["options"]:
                target = lm["options"].index(name)
                for _ in range(12):
                    lm = list_menu(self.emu) or lm
                    if lm["selected"] == target:
                        break
                    self.emu.press("down" if target > lm["selected"] else "up", hold=8, after=20)
                self.emu.press("a", hold=8, after=20)
                use = wait_for(lambda: [m for m in menus(self.emu) if action in m["options"]])
                if use:
                    self.emu.step(12)
                    target = use[0]["options"].index(action)
                    self._move_cursor(use[0], target)
                    self._confirm(dict(use[0], _target=target))
                return True
            self.emu.press("right", hold=8, after=60)
        for _ in range(3):
            self.emu.press("b", hold=6, after=30)
        return False

    def _confirm(self, m: dict) -> None:
        """A on a framed menu until it closes or changes (a press can be dropped)."""
        for _ in range(4):
            self.emu.press("a", hold=6, after=24)
            if not [x for x in menus(self.emu) if x["box"] == m["box"] and x["options"] == m["options"]
                    and x["selected"] == m.get("_target", x["selected"])]:
                return
            self.emu.step(12)

    def lead_due(self) -> bool:
        """In a Pokémon Center with the party healed, once a visit: the Pokémon in front is
        LEAD_GAP levels or more above every other one that can fight (final190 won with its
        starter alone, at level 51 with six badges and the next at 15, and lost to the Champion)."""
        from demos.pokemon.labels import map_constant

        pos = ram.position(self.emu)
        if not map_constant(*pos["map"]).endswith("POKECENTER_1F") or not self.party_full():
            return False
        party = [m for m in ram.party(self.emu) if not m["egg"]]
        if len(party) < 2:
            return False
        visit = (tuple(pos["map"]), self.memory.visits.get(tuple(pos["map"]), 0))
        if self.memory.__dict__.get("lead_asked") == visit:
            return False
        top = max(m["level"] for m in party[1:])
        fit = [m["level"] for m in party[1:] if m["hp"] > 0]
        # LEAD_GAP above one that could fight and learn (owner, 2026-10-02: raise the others too, not
        # only the starter), or far below the strongest: a weak Pokémon in front where the wild ones
        # are strong (the Kanto shadows' Lv58 led into Mt. Silver's Lv40-50 caves past their Lv96)
        return bool(fit) and party[0]["level"] >= min(fit) + LEAD_GAP or party[0]["level"] <= top - 2 * LEAD_GAP

    def ask_lead(self) -> None:
        """Bobcat picks the Pokémon that goes out first in the next battles, or keeps the order.
        The harness then moves it to the front on the party screen (순서바꾸기)."""
        pos = ram.position(self.emu)
        self.memory.__dict__["lead_asked"] = (tuple(pos["map"]), self.memory.visits.get(tuple(pos["map"]), 0))
        party = ram.party(self.emu)
        labels = self.party_labels(party)
        options = {"지금 순서 그대로 둔다": (None, f"{labels[0]}이(가) 계속 먼저 나간다")}
        for i, m in enumerate(party[1:], 1):
            if not m["egg"] and m["hp"] > 0:
                options[f"{labels[i]}을(를) 맨 앞에 세운다"] = (i, self.mon_line(m, moves=False))
        levels = " / ".join(f"{labels[i]} Lv{m['level']}" for i, m in enumerate(party) if not m["egg"])
        state = self.base_state() + ("\n[질문] 다음 싸움들에 먼저 나갈 포켓몬. 먼저 나간 포켓몬이 싸워서 경험치를 받는다. "
                                     "싸움 중에 교체해도 처음 나갔던 포켓몬은 쓰러지지 않았으면 경험치를 나눠 받는다(게임의 규칙). "
                                     f"지금 순서: {levels}")
        label = self.ask("lead", state, "다음 싸움들에 먼저 나갈 포켓몬을 고른다.", {k: v[1] for k, v in options.items()})
        slot = options[label][0]
        self.memory.actions.append(f"(맨 앞: {label})")
        if slot is not None and not self.swap_lead(slot):
            self.memory.actions.append("(순서를 바꾸지 못함)")

    def swap_lead(self, slot: int) -> bool:
        """START -> 포켓몬 -> the Pokémon in `slot` -> 순서바꾸기 -> the first place, then out.
        Carrying out Bobcat's choice of who goes first."""
        from demos.pokemon.screen import cursor_cells, read_line

        before = [m["species"] for m in ram.party(self.emu)]

        def wait_for(test, frames=200):
            for _ in range(frames // 2):
                found = test()
                if found:
                    return found
                self.emu.step(2)
            return None

        def rows():
            return sorted(r for c, r in cursor_cells(self.emu, cols=range(0, 1)))

        def put(row):  # the party screen's ▶ on screen row `row` (slot i is row 1 + 2i)
            for _ in range(14):
                now = rows()
                if now and now[0] == row:
                    return True
                self.emu.press("down" if not now or now[0] < row else "up", hold=6, after=16)
            return bool(rows()) and rows()[0] == row

        def leave():
            for _ in range(6):
                if not menus(self.emu) and not rows() and "골라" not in read_line(self.emu, 15, 0, 20):
                    break
                self.emu.press("b", hold=6, after=30)
            self.emu.step(30)

        self.emu.step(20)
        self.emu.press("start", hold=8, after=20)
        start = wait_for(lambda: [m for m in menus(self.emu) if "포켓몬" in m["options"]])
        if not start:
            leave()
            return False
        self.emu.step(16)
        self._move_cursor(start[0], start[0]["options"].index("포켓몬"))
        self.emu.step(8)
        self.emu.press("a", hold=8, after=20)
        if not wait_for(lambda: "골라" in read_line(self.emu, 15, 0, 20) and rows(), 240):
            leave()
            return False
        self.emu.step(20)
        if not put(1 + 2 * slot):
            leave()
            return False
        self.emu.press("a", hold=6, after=30)
        sub = wait_for(lambda: [m for m in menus(self.emu) if "순서바꾸기" in m["options"]])
        if not sub:
            leave()
            return False
        self.emu.step(10)
        self._move_cursor(sub[0], sub[0]["options"].index("순서바꾸기"))
        self.emu.step(8)
        self.emu.press("a", hold=6, after=30)
        if not wait_for(lambda: "이동" in read_line(self.emu, 15, 0, 20) and rows()):
            leave()
            return False
        self.emu.step(10)
        put(1)
        self.emu.press("a", hold=6, after=40)
        self.emu.step(40)
        leave()
        after = [m["species"] for m in ram.party(self.emu)]
        return after[0] == before[slot]

    def _move_cursor(self, m: dict, target: int) -> None:
        """Put a framed menu's ▶ on option `target` (across columns in a grid menu). A menu drops
        presses for a few frames after it is drawn, so the ▶ is read again after each press."""
        cells = m.get("cells") or [(0, i) for i in range(len(m["options"]))]
        selected = m["selected"]
        for _ in range(16):
            (c0, r0), (c1, r1) = cells[selected], cells[target]
            if (c0, r0) == (c1, r1):
                return
            button = ("right" if c1 > c0 else "left") if c0 != c1 else ("down" if r1 > r0 else "up")
            self.emu.press(button, hold=6, after=12)
            now = [x for x in menus(self.emu) if x["box"] == m["box"] and x["options"] == m["options"]]
            if now:
                selected = now[0]["selected"]
            else:  # the menu is not readable now: assume the press was taken
                selected = cells.index(((c0 + (1 if button == "right" else -1 if button == "left" else 0)),
                                        (r0 + (1 if button == "down" else -1 if button == "up" else 0)))) \
                    if ((c0 + (1 if button == "right" else -1 if button == "left" else 0)),
                        (r0 + (1 if button == "down" else -1 if button == "up" else 0))) in cells else target

    def _naming_screen(self) -> bool:
        from demos.pokemon.screen import read_line

        top = read_line(self.emu, 1, 0, 20)
        field = read_line(self.emu, 5, 0, 20)  # the name being typed: "_----"
        return any(w in top for w in ("이름", "닉네임", "별명")) and ("_" in field or "--" in field)

    # ------------------------------------------------------------------ main loop
    def tick(self) -> str:
        """One step of the loop; returns what it did."""
        # watchdog: 20,000 frames (5.6 game minutes) without a question means a screen the loop
        # does not know; back out with B and record it
        last_frame = getattr(self, "_last_decision_frame", 0)
        if self.decisions and self.decisions[-1] is not getattr(self, "_watched", None):
            self._watched, self._last_decision_frame = self.decisions[-1], self.emu.frames
        elif self.emu.frames - last_frame > 20000:
            # escalating: B (menus), then START + A (a name keyboard: 결정 with the default
            # name), then A; each time the state is saved for a later look
            n = getattr(self, "recoveries", 0)
            if self.log_path:
                self.emu.save_file(self.log_path.parent / f"recovery{n + 1:03d}.state")
            steps = [["b", "b", "b"], ["start", "a", "b", "b"], ["a", "a", "a"]][n % 3]
            for button in steps:
                self.emu.press(button, hold=6, after=30)
            self.memory.actions.append("(화면에서 빠져나옴)")
            self.recoveries = n + 1
            self._last_decision_frame = self.emu.frames
        pos = ram.position(self.emu)
        from demos.pokemon.labels import map_constant

        if map_constant(*pos["map"]) == "HALL_OF_FAME":
            # fixed rule: the Hall of Fame and the credits are not choices; wait, then A (the game
            # goes on in New Bark Town; kt1 asked 100 questions in the credits)
            if pos["map"] != self.last_map:  # the visit counts (the guide's step checks it)
                self.memory.visits[pos["map"]] = self.memory.visits.get(pos["map"], 0) + 1
                self.memory.visit_order.append(pos["map"])
                self.last_map = pos["map"]
            self.emu.step(600)
            self.emu.press("a", hold=8, after=60)
            self._last_decision_frame = self.emu.frames
            return "credits"
        if pos["map"] != self.last_map:
            self.memory.dest_blocked = {}  # a destination blocked from one map may be open from the next
            for key in self.memory.__dict__.get("interactive", set()):
                if key[0] == pos["map"]:  # switches can be used again on a new visit
                    self.memory.talked.pop(key, None)
            self.memory.visits[pos["map"]] = self.memory.visits.get(pos["map"], 0) + 1
            self.came_from, self.last_map = self.last_map, pos["map"]
            self.memory.visit_order.append(pos["map"])
            here = place_label(self.rom_path, *pos["map"])
            # a heard place has been reached: it is no longer a place someone asked us to go
            self.memory.heard = [h for h in self.memory.heard if h not in here]
            self.strength_map = None  # Strength ends when the player leaves a map
            if self.memory.goal and self.memory.goal[0] in here:
                # reached; what is said here sets the next one
                self.memory.__dict__["reached_goal"], self.memory.goal = self.memory.goal, None
        step = self.memory.__dict__.get("step")
        if step and "회복한다" in step[2] and B.read_battle(self.emu) is None and self.party_full():
            healed = self.memory.__dict__.setdefault("healed_steps", [])
            if step[2] not in healed:  # the step's healing is done (HP and PP full)
                healed.append(step[2])
        if self._naming_screen():
            # fixed rule, not a decision: an empty name takes the game's default (the rival
            # becomes 실버): DOWN five times to the bottom row, RIGHT to 결정, A (START does not
            # move the cursor on this edition's screen: the rival's naming stood 2 to 6 game minutes
            # until the watchdog; tested on nametest's save)
            for _ in range(3):
                self.emu.step(30)
                for key in ["down"] * 5 + ["right", "a"]:
                    self.emu.press(key, hold=6, after=20)
                self.emu.step(60)
                if not self._naming_screen():
                    break
            self.memory.actions.append("(이름 입력: 기본 이름)")
            return "naming"
        teach = getattr(self, "_teach", None)
        b = B.read_battle(self.emu)
        pending = getattr(self, "_pending_talk", None)
        if b is not None and pending:  # the one spoken to started a battle
            self.memory.__dict__.setdefault("talk_battles", set()).add((pending[0], pending[1]))
            self._talk_battled = (pending[0], pending[1])
        if b is None:
            self.failed_items = set()  # a new battle may allow them again
            self._item_pending = None
            self.no_switch = False
            self.since_switch = 99
            self.refused_moves = set()
            self.refused_once = set()
            self._move_pending = None
            self.run_tries = 0
            self.stuck_actions, self._battle_trail = set(), []
            self.already_out = set()
            self.battle_failed = []
        if b is not None:
            screen = B.screen_state(self.emu)
            if screen == "main":
                self.battle_decision(b)
                return "battle"
            if screen == "fight":
                self.emu.press("b")
                return "back"
        pages: list[str] = []
        r = advance(self.emu, pages)
        if any("괴력" in p and ("발휘" in p or "밀 수 있게" in p or "사용했" in p) for p in pages):
            self.strength_map = ram.position(self.emu)["map"]
        if any("돌아오게 할 수 없" in p for p in pages):
            self.no_switch = True  # a switch the game refused; recorded as a fact of this battle
            self.memory.battle_pages.append("(교체할 수 없다)")
        plan = getattr(self, "buy_plan", None)
        here_now = ram.position(self.emu)["map"]
        if plan and plan.get("map", here_now) != here_now:  # out of the shop: the plan is over (a stale
            plan = self.buy_plan = None  # plan read a battle's "PP가 부족" as no money for Poké Balls)
        if plan and any("모자" in p or "부족" in p for p in pages):  # the money is short: not offered
            self.memory.__dict__.setdefault("unaffordable", set()).add(plan["item"])  # until money grows
            self.memory.__dict__["unaffordable_at"] = ram.money(self.emu)
            self.memory.__dict__["unaffordable_map"] = here_now
            self.buy_plan = None
        elif plan and any("감사" in p for p in pages):  # bought (or the clerk thanked us for looking)
            self.buy_plan = None
        if self.memory.__dict__.get("unaffordable") and (
                ram.money(self.emu) > self.memory.__dict__.get("unaffordable_at", 0)
                or tuple(self.memory.__dict__.get("unaffordable_map", here_now)) != tuple(here_now)):
            self.memory.__dict__["unaffordable"] = set()  # more money since, or another visit: worth a look again
        if any("눈앞이 깜깜" in p for p in pages):  # a lost battle, in the history the next requests show
            foe = getattr(self, "_last_foe", None)  # (owner, 2026-10-01: say what did not work; final602
            levels = "/".join(str(m["level"]) for m in ram.party(self.emu) if not m["egg"])  # went back
            self.note_failure(f"{foe or '상대'}에게 졌다 (파티 레벨 {levels})")  # to Jasmine ten times)
        if b is not None:
            self._last_foe = f"{b['foe']['name']} Lv{b['foe']['level']}" + (" (트레이너)" if b["mode"] != "wild" else "")
        if b is not None or B.read_battle(self.emu) is not None:
            self.memory.battle_pages.extend(pages)
            self.note_move_effects(pages)
            events = self.memory.__dict__.setdefault("events", [])
            for page in pages:  # a trainer beaten is evidence for a walkthrough step, kept like items,
                if "이겼다" in page:  # with where: three grunts in the well are three wins, not one
                    events.append(f"{page} ({place_label(self.rom_path, *ram.position(self.emu)['map'])})")
                if "이겼다" in page:  # and where: "모두 이긴다" looks at who is left there
                    self.memory.__dict__["win_count"] = self.memory.__dict__.get("win_count", 0) + 1
                    here_map = ram.position(self.emu)["map"]  # after a win, people here may have
                    self.memory.talked = {k: v for k, v in self.memory.talked.items() if k[0] != here_map}
                    self.memory.blocked = {k: v for k, v in self.memory.blocked.items() if k[0] != here_map}
                    self.memory.__dict__["transient_tries"] = {k: v for k, v in self.memory.__dict__.get(
                        "transient_tries", {}).items() if k[0] != here_map}  # and doors may be open (the
                    # Elite Four's: tried before the win, then set aside as failed)
                    # something new to say (the Dance Theater's gentleman gives Surf once all five
                    # dancers are beaten; final77 had set him aside as repeating himself)
                    wins = self.memory.__dict__.setdefault("wins", [])
                    wins.append((ram.position(self.emu)["map"], page))
                    del wins[:-60]
            del events[:-12]
            before = len(self.memory.pages)
        else:
            before = len(self.memory.pages)
            self.memory.pages.extend(pages)
            import re as _re

            events = self.memory.__dict__.setdefault("events", [])
            for page in pages:  # the game's own lines about items and badges changing hands
                if _re.search(r"(받았다|전해주었다|얻었다|맡았다|손에 넣었다|돌려주었다)", page) and page not in events[-3:]:
                    events.append(page)
            del events[:-12]
            last = self.memory.actions[-1] if self.memory.actions else ""
            if "살펴본다" not in last:  # a sign names its own place; only people count as telling
                heard_before = set(self.memory.heard_where)
                # who is speaking, as the screen shows it: the caller's name at the top during
                # a phone call, "이름『" at the start of a speech, else the person talked to
                pending = getattr(self, "_pending_talk", None)
                speaker = (f"{r['caller']}(전화)" if r.get("caller")
                           else pending[1].split("에게 말을 건다")[0] if pending and "에게 말을 건다" in pending[1]
                           else None)
                spoken = []
                for page in pages:
                    if "『" in page:
                        speaker = page.split("『")[0].strip() or speaker
                    spoken.append((page, speaker))
                self._note_places(spoken)
                if self.walkthrough:
                    story = [p for p in pages if not any(x in p for x in ROUTINE_PHRASES)]
                    if story and " ".join(story) not in self.__dict__.setdefault("_goal_asked", set()):
                        self._goal_asked.add(" ".join(story))
                        self.ask_step()
                    new_goal = False
                else:
                    new_goal = self._ask_goal(spoken)
                if new_goal or set(self.memory.heard_where) - heard_before:
                    self.memory.dest_blocked = {}  # a new goal or place: blocked ways may be open now
                    self.memory.talked = {}  # and people may have something new to say
                    self.memory.blocked = {}
            if pages:
                self.intent = None  # the story spoke: ask again
        pending = getattr(self, "_pending_talk", None)
        if pending:
            where, label, _, pos = (tuple(pending) + (None,))[:4]
            if "쪽에서" in label and pos is not None:
                side = next((d for d, w in SIDE_WORD.items() if f": {w}쪽에서" in label), None)
                now = [(q.x, q.y) for q in read_map(self.emu).people if person_label(q.sprite) == "포켓몬"]
                if side and now:
                    self.memory.__dict__.setdefault("herd", {})[(where, pos, side)] = now[0]
            said = " ".join(self.memory.pages[before:]) or "(대답 없음)"
            prev = self.memory.talked.get((where, label))
            # count only repeats: a person who says something new, or who stood somewhere else
            # (a Pokémon that runs off when spoken to), has not been exhausted
            same = prev and prev[1] == said and (len(prev) < 3 or prev[2] == pos)
            times = prev[0] + 1 if same else 1
            self.memory.talked[(where, label)] = [times, said, pos]
            said_count = self.memory.__dict__.setdefault("said_count", {})  # the same words, wherever
            said_count[(where, label, said)] = said_count.get((where, label, said), 0) + 1  # it stood
            battled = getattr(self, "_talk_battled", None) == (where, label)
            self._talk_battled = None
            if battled:  # the same words, and a battle again: a leader who beat us, still to beat (fin02
                self.memory.talked[(where, label)] = [1, said, pos]  # lost to Whitney 4 times and was
                # kept from her as one who repeats herself, Bobcat's top action at 0.8-0.9, 500 decisions)
            elif times >= 2:  # the same words again and no battle: a trainer already beaten talks like
                # anyone now (final86 talked to the hideout's beaten Rockets 160 times, exempt as
                # talks that start a battle)
                self.memory.__dict__.get("talk_battles", set()).discard((where, label))
            if "의 물건을 살펴본다" in label:
                self.memory.__dict__.setdefault("sign_bag", {})[(where, label)] = self.bag_snapshot()
                lock = any(w in said for w in ("닫혀", "잠겨", "패스워드", "암호", "열리지"))
                (self.memory.__dict__.setdefault("locked_signs", {}).__setitem__((where, label), len(self.memory.pages))
                 if lock else self.memory.__dict__.setdefault("locked_signs", {}).pop((where, label), None))
                self._last_sign = (where, label)  # a question it asks is kept with what it said
                if r["stop"] == "menu":  # it asked something: a switch, a machine
                    self.memory.__dict__.setdefault("interactive", set()).add((where, label))
            self._pending_talk = None
        if r["stop"] == "menu":
            self.emu.step(8)  # a menu takes input a few frames after it is drawn
            m = r["menus"][0]
            if m["options"][:2] == ["예", "아니오"]:
                text = " ".join(r.get("text", []))
                if ("이름" in text or "닉네임" in text or "별명" in text) and ("붙이" in text or "지어" in text):
                    # fixed rule: never nickname
                    yes = False
                elif getattr(self, "buy_plan", None) and ("구입하시겠습니까" in text or "원" in text):
                    yes = True  # the purchase Bobcat chose in the list
                elif "잊게하겠습니까" in text.replace(" ", "") or "그만두겠습니까" in text:
                    yes = self.learn_move_answer(text)
                elif getattr(self, "_toss", None) and ("버리" in text or "버려" in text):
                    yes = True  # the item Bobcat chose to throw away
                    self._toss = None
                elif getattr(self, "_teach", None) and "가르치" in text:
                    yes = True  # the HM Bobcat chose to teach
                else:
                    self._yes_no_cursor = m.get("selected", 0)
                    switch = getattr(self, "_last_sign", None) in self.memory.__dict__.get("interactive", set())
                    # (read before ask_yes_no, which clears _last_sign: the switch exemption never held, and
                    # final892's switch answers were flipped 157 times)
                    yes = self.ask_yes_no(r.get("text", []))
                    history = self.__dict__.setdefault("yes_no_history", [])
                    field_move = any(w in text for w in ("파도타기", "폭포오르기", "괴력", "풀베기", "바다 회오리", "소용돌이"))
                    if sum(1 for h in history[-30:] if h == (text, yes)) >= 5 and not (field_move and yes) \
                            and not switch:  # (nor a switch's: the Goldenrod switch room's third 예 was
                        # flipped four times in final762, the shutter stayed shut, and it walked out)
                        # (a field move's yes is never flipped: Route 27 and Tohjo Falls ask to Surf and
                        # to climb each time, and shadow102e had its sixth climb answered no; its no
                        # still is: final172 declined to Surf on Route 42 640 times)
                        # fixed safety rule: the same prompt answered the same way 5 times lately
                        # (in a row, or in turn with another prompt: a quiz retried from its first
                        # question) loops; take the other answer (published rule)
                        yes = not yes
                        history[:] = [h for h in history if h[0] != text]
                        self.memory.actions.append("(같은 질문 반복: 반대 답)")
                    history.append((text, yes))
                    del history[:-30]
                    self.last_yes_no = (text, "예" if yes else "아니오")
                target = 0 if yes else 1
                if yes and "폭포오르기" in text:  # a waterfall climbed on this visit (see overworld_decision)
                    here = tuple(ram.position(self.emu)["map"])
                    self.memory.__dict__["climbed"] = (here, self.memory.visits.get(here, 0))
                self._move_cursor(m, target)
                self._confirm(dict(m, _target=target))
                return "yes_no"
            # the battle mode byte is set during the opening transition, so read it again here
            if B.read_battle(self.emu) is not None and B.screen_state(self.emu) in ("main", "fight"):
                return "battle_menu"
            text_now = " ".join(r.get("text", []))
            move_order = "이동하겠습니까" in text_now.replace(" ", "") or any(
                "이동하겠습니까" in o.replace(" ", "") or "위력" in o for o in m["options"])
            if move_order or ({"가방", "레포트"} <= set(m["options"]) and not getattr(self, "_teach", None)):
                # the START menu or a move-order screen nobody chose: close it (a move-order
                # screen is never part of teaching an HM, so it ends that attempt too)
                for _ in range(4):
                    self.emu.press("b", hold=6, after=30)
                if move_order and getattr(self, "_teach", None):
                    self._teach = None
                self.memory.actions.append("(열지 않은 메뉴를 닫음)")
                return "menu_closed"
            if m["options"] and m["options"][0] == "스스로 결정하다":  # fixed rule: a preset name
                presets = m["options"][1:]
                state = self.short_state() + "\n[질문] " + " ".join(r.get("text", []))
                label = self.ask("name", state, "이름 후보 가운데 하나를 고른다.", {o: "" for o in presets})
                target = m["options"].index(label)
                self._move_cursor(m, target)
                self._confirm(dict(m, _target=target))
                return "name"
            plan = getattr(self, "learn_plan", None)
            forget = plan.get("forget") if plan else None
            match = next((i for i, o in enumerate(m["options"]) if forget and o and (forget.startswith(o) or o.startswith(forget))), None)
            if match is not None:
                # the "which move to forget" list (names can be cut short on screen): the
                # choice was made with the learn question
                target = match
                self._move_cursor(m, target)
                self._confirm(dict(m, _target=target))
                return "forget"
            move_names = set(B.move_names(self.rom_path))
            if plan and m["options"] and all(o in move_names for o in m["options"] if o):
                # a forget list the plan does not match: the game will not let an HM move go, so
                # those are not offered; three misses in a row and learning is given up (B)
                hm = {B.move_names(self.rom_path)[x - 1] for x in ram.HM_MOVES.values()}
                self._forget_misses = getattr(self, "_forget_misses", 0) + 1
                if self._forget_misses > 3 or all(o in hm for o in m["options"] if o):
                    self._forget_misses = 0
                    self.emu.press("b", hold=6, after=30)
                    return "forget_back"
                m = dict(m, options=[o for o in m["options"] if o not in hm])
            if PC_MENU_LINES & set(m["options"]) or {"맡기다", "능력을 보다"} <= set(m["options"]):
                # fixed rule: a PC's menus are worked only by the deposit action (컴퓨터에 포켓몬 한 마리를
                # 맡긴다); one left open is switched off, not answered line by line (final558 answered
                # 맡기다 until its whole party was in the box and a Lv6 Rattata was left at six badges)
                self.leave_menus()
                self.memory.actions.append("(컴퓨터를 껐다)")
                return "pc_closed"
            unaffordable = self.memory.__dict__.get("unaffordable", set())
            if "사러 오다" in m["options"] and getattr(self, "shop_goods", None) and set(self.shop_goods) <= unaffordable:
                m = dict(m, options=[o for o in m["options"] if o != "사러 오다"] or m["options"])
            if "팔러 오다" in m["options"]:  # fixed rule: selling is not carried out by the harness, so
                m = dict(m, options=[o for o in m["options"] if o != "팔러 오다"] or m["options"])  # not offered
            if "사러 오다" in m["options"]:  # fixed rule: three times in the shop list without buying
                here_map = ram.position(self.emu)["map"]  # anything: buying is not offered here again
                tries = self.memory.__dict__.setdefault("shop_tries", {})  # (the Mahogany shop, 1,100
                last = getattr(self, "_shop_money", None)  # decisions of picking and declining)
                if last is not None and last[0] == here_map:
                    tries[here_map] = 0 if ram.money(self.emu) != last[1] else tries.get(here_map, 0) + 1
                if tries.get(here_map, 0) >= 3:  # for a while: final511 declined three times, then had
                    until = self.memory.__dict__.setdefault("shop_until", {})  # no balls and no way to
                    until.setdefault(here_map, self.clock + 150)  # buy them for 40 minutes
                    if self.clock >= until[here_map]:
                        tries[here_map] = 0
                        del until[here_map]
                    else:
                        m = dict(m, options=[o for o in m["options"] if o != "사러 오다"] or m["options"])
                self._shop_money = (here_map, ram.money(self.emu))
            self._menus_in_row = getattr(self, "_menus_in_row", 0) + 1
            if self._menus_in_row > 20:  # fixed rule: 20 menus in a row with nothing else (a PC's
                self._menus_in_row, self._teach, self._toss = 0, None, None  # menus, in turn): back out
                for _ in range(3):
                    self.emu.press("b", hold=6, after=30)
                self.leave_menus()
                self.memory.actions.append("(메뉴 반복: 빠져나옴)")
                return "menu_back"
            key = tuple(m["options"])
            streak = self.__dict__.get("_menu_streak", (None, 0))
            streak = (key, streak[1] + 1) if streak[0] == key else (key, 1)
            self._menu_streak = streak
            if streak[1] > 10:  # fixed rule: the same menu 10 times in a row is a loop; back out with B
                self._menu_streak, self._teach, self._toss = (None, 0), None, None  # (final82: 7,000
                for _ in range(3):  # times "그만두다" after teaching Whirlpool)
                    self.emu.press("b", hold=6, after=30)
                self.leave_menus()
                self.memory.actions.append("(같은 메뉴 반복: 빠져나옴)")
                return "menu_back"
            if getattr(self, "_teach", None) and "사용하다" in m["options"] and "그만두다" in m["options"]:
                label = "사용하다"  # the HM Bobcat chose to teach: carried out, not a new question
            else:
                lines = list(m["options"])
                if lines and lines[0] == "지하층" and all(o == "층" for o in lines[1:]):
                    # an elevator's panel: the floor digits are not in the font table and read as "층"
                    # alike (final899 took 지하층 290 times in the Dept Store's elevator)
                    lines = ["지하 1층"] + [f"{i}층" for i in range(1, len(lines))]
                elif all(o == "층" for o in lines):
                    lines = [f"{i}층" for i in range(1, len(lines) + 1)]
                seen_line: dict = {}
                for i, o in enumerate(lines):  # any other lines that read alike: numbered, not merged
                    seen_line[o] = seen_line.get(o, 0) + 1
                    if lines.count(o) > 1:
                        lines[i] = f"{o} ({seen_line[o]}번째)"
                state = self.short_state() + "\n[메뉴] " + " / ".join(lines)
                offered = list(dict.fromkeys(lines))
                if getattr(self, "_teach", None):  # a teach's list of moves to forget: no HM move (the
                    hm_names = {B.move_names(self.rom_path)[x - 1] for x in ram.HM_MOVES.values()}  # game
                    offered = [o for o in offered if o not in hm_names] or offered  # refuses; c748b picked Cut 10 times)
                label = self.ask("menu", state, "메뉴에서 하나를 고른다.",
                                 {o: MENU_NOTES.get(o, "") for o in offered})
            screen_options = r["menus"][0]["options"]
            target = lines.index(label) if "lines" in locals() and label in lines else screen_options.index(label)
            self._move_cursor(m, target)
            self._confirm(dict(r["menus"][0], _target=target))
            return "menu"
        teach = getattr(self, "_teach", None)
        if teach and any("배울 수 없" in p for p in pages):  # the game says it cannot learn it
            import re as _re

            # the game names who it was ("꼬렛과(와) 파도타기는(은) 상성이 좋지 않았다"): the cursor can
            # land on another Pokémon than the one chosen, and final113's Slowpoke was marked as
            # unable to learn Surf for a Rattata's refusal
            named = next((m.group(1) for p in self.memory.pages[-6:] + list(pages)
                          if (m := _re.match(r"([가-힣]+)[과와]\(와\) ", p))), None)
            species = teach["species"]
            if named:
                species = next((m["species"] for m in ram.party(self.emu)
                                if species_name(self.rom, m["species"]) == named), species)
            self.memory.__dict__.setdefault("cannot_learn", set()).add((teach["hm"], species))
            counts = self.memory.__dict__.setdefault("teach_count", {})  # a refusal rules that one out
            at = (teach["hm"], tuple(self.memory.__dict__.get("step") or ()))  # and does not count
            counts[at] = max(0, counts.get(at, 0) - 1)  # toward the five tries (shadow160a picked three
            # who could not learn Waterfall before its Poliwag)
            self._teach = teach = None
            for _ in range(4):  # back out of the bag and the START menu
                self.emu.press("b", hold=6, after=30)
            return "teach_failed"
        if r["stop"] == "cursor" and teach and B.read_battle(self.emu) is None:
            from demos.pokemon.screen import cursor_cells

            self.emu.step(10)
            teach["ticks"] = teach.get("ticks", 0) + 1
            if cursor_cells(self.emu, cols=range(0, 1)) and (teach.get("picked") or teach["ticks"] > 12):
                # the party screen again after the Pokémon was picked (a submenu came instead of
                # teaching, or the game refused): this try is over; after three such tries it is
                # not tried again (one miss marked final113's Slowpoke as unable to learn Surf, and
                # chapter 4 could not go on)
                tries = self.memory.__dict__.setdefault("teach_tries", {})
                key = (teach["hm"], teach["species"])
                tries[key] = tries.get(key, 0) + 1
                if tries[key] >= 3:
                    self.memory.__dict__.setdefault("cannot_learn", set()).add(key)
                self._teach = None
                for _ in range(5):
                    self.emu.press("b", hold=6, after=30)
                return "teach_failed"
            if cursor_cells(self.emu, cols=range(0, 1)):  # the party screen: the chosen Pokémon
                B.pick_party_slot(self.emu, teach["slot"])
                teach["picked"] = True
                return "teach"
            if teach.get("picked") and B._bag_cursor_row(self.emu) is not None:
                self._teach = None  # back in the bag: taught (or not); close it
                self.memory.closed = set()  # a field move may open ways found closed
                for _ in range(3):
                    self.emu.press("b", hold=6, after=30)
                return "teach_done"
        if r["stop"] == "cursor":
            from demos.pokemon.screen import list_menu

            self.emu.step(10)  # let a menu finish drawing
            if B.read_battle(self.emu) is not None and B.screen_state(self.emu) in ("main", "fight"):
                return "battle_menu"
            if menus(self.emu):
                return "wait"  # a framed menu: the next tick reads it through advance()
            lm = list_menu(self.emu)
            party_names = {species_name(self.rom, m["species"]) for m in ram.party(self.emu)}
            names_only = [o for o in (lm or {}).get("options", []) if "만두다" not in o]
            party_screen = bool(names_only) and all(any(o.startswith(n) or n.startswith(o) for n in party_names)
                                                    for o in names_only)
            in_battle = B.read_battle(self.emu) is not None  # in battle the only such list is the party
            from demos.pokemon.labels import map_constant

            if not in_battle and not teach and B._bag_cursor_row(self.emu) is not None \
                    and not map_constant(*ram.position(self.emu)["map"]).endswith("MART"):
                for _ in range(4):  # the bag open in the field with nothing chosen: close it
                    self.emu.press("b", hold=6, after=30)
                return "bag_closed"
            if lm and in_battle:
                return self.battle_party_choice()  # who goes out (also the screen after a faint)
            if lm and party_screen and not getattr(self, "_teach", None):
                for _ in range(2):  # a party screen outside battle that no choice opened: close it
                    self.emu.press("b", hold=6, after=30)
                return "party_closed"
            if lm:
                return self.list_decision(lm)
            return "wait"
        if r["stop"] == "free" and b is None:
            self.overworld_decision()
            return "overworld"
        self.emu.step(30)
        return "wait"

    def summary(self) -> dict:
        tokens = sum(d.tokens for d in self.decisions)
        return {"decisions": len(self.decisions), "tokens": tokens, "continued": self.continued,
                "recoveries": getattr(self, "recoveries", 0),
                "api_usd": round(tokens * API_USD_PER_MTOK / 1e6, 6),
                "failed": sum(1 for d in self.decisions if d.status != 200),
                "by_kind": {k: sum(1 for d in self.decisions if d.kind == k)
                            for k in sorted({d.kind for d in self.decisions})}}

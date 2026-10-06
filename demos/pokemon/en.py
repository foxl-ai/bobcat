"""English for the dashboard (`video_tui --lang en`): the Korean option strings, places, people
and names of a decision row as short English phrases, for viewers who do not read Korean.

Bobcat's requests and the game's dialog are not translated: they are what Bobcat read and what
the game said. `to_english(text)` never raises; with no template or name that fits it gives the
text back unchanged, and a Korean word it does not know stays Korean inside the English phrase.
Species and moves come from the English already in the options ("블레이범(Typhlosion)"), the
rows' facts (party, foe) and, when the ROM is given, its own name tables (items too).
"""

from __future__ import annotations

import re

HANGUL = re.compile(r"[가-힣]")

# the landmark names of the Korean ROM (maps.place_name), as the English game names them
TOWNS = {
    "연두마을": "New Bark Town", "무궁시티": "Cherrygrove City", "도라지시티": "Violet City",
    "고동마을": "Azalea Town", "금빛시티": "Goldenrod City", "인주시티": "Ecruteak City",
    "담청시티": "Olivine City", "진청시티": "Cianwood City", "황토마을": "Mahogany Town",
    "검은먹시티": "Blackthorn City", "모다피의 탑": "Sprout Tower", "알프의 유적": "Ruins of Alph",
    "연결동굴": "Union Cave", "야돈 우물": "Slowpoke Well", "너도밤나무 숲": "Ilex Forest",
    "라디오타워": "Radio Tower", "라디오 타워": "Radio Tower", "자연 공원": "National Park",
    "방울탑": "Tin Tower", "불탄 탑": "Burned Tower", "담청등대": "Olivine Lighthouse",
    "소용돌이 섬": "Whirl Islands", "소용돌이섬": "Whirl Islands", "절구산": "Mt. Mortar",
    "분노의 호수": "Lake of Rage", "얼음샛길": "Ice Path", "용의 굴": "Dragon's Den",
    "어둠의 동굴": "Dark Cave", "동성폭포": "Tohjo Falls", "챔피언 로드": "Victory Road",
    "석영고원": "Indigo Plateau", "은빛산": "Mt. Silver", "은빛동굴": "Silver Cave",
    "태초마을": "Pallet Town", "상록시티": "Viridian City", "회색시티": "Pewter City",
    "달맞이산": "Mt. Moon", "블루시티": "Cerulean City", "갈색시티": "Vermilion City",
    "디그다굴": "Diglett's Cave", "디그다의 굴": "Diglett's Cave", "돌산터널": "Rock Tunnel",
    "무인발전소": "Power Plant", "발전소": "Power Plant", "보라타운": "Lavender Town",
    "무지개시티": "Celadon City", "노랑시티": "Saffron City", "연분홍시티": "Fuchsia City",
    "쌍둥이섬": "Seafoam Islands", "홍련섬": "Cinnabar Island", "홍련마을": "Cinnabar Island",
    "아쿠아호": "S.S. Aqua", "고속선": "S.S. Aqua", "???": "???",
}
# the parts of a place label after the town (labels.SPECIAL_MAPS, BUILDING_PATTERNS, PLACE_ALIASES)
BUILDINGS = {
    "포켓몬 할아버지 집": "Mr. Pokémon's House", "포켓몬 할아버지": "Mr. Pokémon",
    "공박사 연구소": "Elm's Lab", "공박사 집": "Elm's House", "공박사": "Prof. Elm", "연구소": "Lab",
    "오박사 연구소": "Oak's Lab", "기념품 가게": "Souvenir Shop", "춤 극장": "Dance Theater",
    "스위치 방": "Switch Room", "지하 창고": "Warehouse", "지하 통로": "Underground",
    "항구 통로": "Port Passage", "항구": "Port", "포켓몬 애호가 클럽": "Pokémon Fan Club",
    "흉내쟁이 집": "Copycat's House", "북쪽 객실": "North Cabins", "서쪽 객실": "West Cabins",
    "객실과 선장실": "Cabins and Captain's Cabin", "카페": "Cafe", "공방 할아버지 집": "Kurt's House",
    "회복의 집": "Heal House", "일목의 방": "Will's Room", "독수의 방": "Koga's Room",
    "시바의 방": "Bruno's Room", "카렌의 방": "Karen's Room", "목호의 방": "Lance's Room",
    "사천왕의 방": "Elite Four Room", "챔피언의 방": "Champion's Room", "전당": "Hall of Fame",
    "이웃집": "Neighbor's House", "꽃집": "Flower Shop", "자전거 가게": "Bike Shop", "자전거": "Bike Shop",
    "게임 코너": "Game Corner", "자기부상열차 역": "Magnet Train Station", "키우미집": "Day-Care",
    "키우미": "Day-Care", "약국": "Pharmacy", "로켓단 아지트": "Rocket Hideout", "포켓몬센터": "Pokémon Center",
    "백화점": "Dept. Store", "동굴": "Cave", "프렌들리숍": "Poké Mart", "체육관": "Gym",
    "우리 집": "Home", "관문": "Gate", "집": "House", "옥상": "Roof", "등대": "Lighthouse", "라디오": "Radio Tower",
}
# people and things by their labels (labels.SPRITE_KR, person_label) and the terrain to examine
PEOPLE = {
    "엄마": "Mom", "공박사": "Prof. Elm", "오박사": "Prof. Oak", "빨간 머리 소년": "red-haired boy",
    "간호사": "nurse", "점원": "clerk", "안내원": "receptionist", "통신 안내원": "link receptionist",
    "체육관 안내인": "gym guide", "연구원": "scientist", "반바지 소년": "youngster", "짧은치마 소녀": "lass",
    "곤충채집 소년": "bug catcher", "쌍둥이": "twin", "선생님": "teacher", "아가씨": "beauty",
    "괴짜": "super nerd", "로커": "rocker", "포켓몬 애호가": "Pokéfan", "할아버지": "old man",
    "할머니": "old woman", "수영하는 남자": "swimmer", "수영하는 여자": "swimmer", "로켓단원": "Rocket grunt",
    "낚시꾼": "fisher", "낚시 명인": "fishing guru", "기모노 소녀": "kimono girl", "스님": "sage",
    "신사": "gentleman", "태권왕": "black belt", "경찰관": "officer", "선장": "captain", "선원": "sailor",
    "폭주족": "biker", "약사": "pharmacist", "엘리트 트레이너": "cooltrainer", "게임하는 소년": "Game Boy kid",
    "장로": "elder", "공방 할아버지": "Kurt", "이수재": "Bill", "몬스터볼": "Poké Ball",
    "포켓몬 도감": "Pokédex", "종이": "paper", "깰 수 있는 바위": "breakable rock", "밀 수 있는 바위": "boulder",
    "나무열매 나무": "berry tree", "이상한 나무": "odd tree", "트로피": "trophy", "게임기": "game console",
    "인형": "doll", "큰 인형": "big doll", "포켓몬": "Pokémon", "야돈": "Slowpoke", "잠만보": "Snorlax",
    "라프라스": "Lapras", "롱스톤": "Onix", "찌리리공": "Voltorb", "갸라도스": "Gyarados", "루기아": "Lugia",
    "칠색조": "Ho-Oh", "체육관 관장": "gym leader", "사천왕": "Elite Four member", "트레이너": "trainer",
    "사람": "person", "자를 수 있을 것 같은 나무": "a tree that looks cuttable", "물": "water",
    "소용돌이": "whirlpool", "폭포": "waterfall",
}
# items by the ROM's Korean names (agent.HEAL_ITEMS, BALL_NOTES and the logs); the ROM, when given, has all
ITEMS = {
    "상처약": "Potion", "좋은 상처약": "Super Potion", "고급 상처약": "Hyper Potion", "풀 회복약": "Max Potion",
    "회복약": "Full Restore", "맛있는 물": "Fresh Water", "미네랄 사이다": "Soda Pop", "후르츠 밀크": "Lemonade",
    "모모오 밀크": "Moomoo Milk", "나무열매": "Berry", "마스터볼": "Master Ball", "하이퍼볼": "Ultra Ball",
    "수퍼볼": "Great Ball", "몬스터볼": "Poké Ball", "힘의 가루": "Energypowder", "힘의 뿌리": "Energy Root",
    "만능가루": "Heal Powder", "부활초": "Revival Herb", "만병통치제": "Full Heal", "해독제": "Antidote",
    "마비 치료제": "Parlyz Heal", "화상 치료제": "Burn Heal", "얼음 상태 치료제": "Ice Heal",
    "잠깨는 약": "Awakening", "동굴탈출 로프": "Escape Rope", "목탄": "Charcoal",
    "분노의 호두과자": "RageCandyBar", "스페셜 업": "X Special", "달맞이 돌": "Moon Stone",
    "기력의 조각": "Revive", "기력의 덩어리": "Max Revive", "이상한 사탕": "Rare Candy",
}
# HM moves: the 비전머신 options name them in Korean only
MOVES = {"풀베기": "Cut", "공중날기": "Fly", "파도타기": "Surf", "괴력": "Strength", "플래시": "Flash",
         "바다 회오리": "Whirlpool", "폭포오르기": "Waterfall"}
# whole option strings, menu lines and fixed labels
FIXED = {
    "풀숲을 걸으며 야생 포켓몬을 만난다": "walk the grass for wild Pokémon",
    "물 위를 돌아다니며 야생 포켓몬을 만난다": "surf for wild Pokémon",
    "이 곳을 걸어 다니며 야생 포켓몬을 만난다": "walk around here for wild Pokémon",
    "이 곳의 아직 못 본 쪽으로 걸어간다": "walk to the part not seen yet",
    "여기서 지금 할 일을 한다": "do the step here", "이 근처를 둘러본다": "look around",
    "포켓몬센터에 가서 회복한다": "heal at a Pokémon Center", "여기서 레벨을 올린다": "level up here",
    "가방의 도구 하나를 버린다": "toss an item from the bag",
    "컴퓨터에 포켓몬 한 마리를 맡긴다": "leave a Pokémon in the PC",
    "도망친다": "run", "예": "yes", "아니오": "no", "그렇다": "yes", "끝냈다": "done", "아직": "not yet",
    "바꾸지 않는다": "keep the one out", "지금 순서 그대로 둔다": "keep the order",
    "가르친다": "teach it", "가르치지 않는다": "don't teach", "잡는다": "catch it", "잡지 않는다": "don't catch",
    "그만둔다": "quit", "그만두다": "quit", "가라는 곳 없음": "no place named", "지금 목표를 그대로 둔다": "keep the goal",
    "사러 오다": "buy", "팔러 오다": "sell", "아무것도 아닙니다": "nothing", "이수재의 컴퓨터": "Bill's PC",
    "골드의 컴퓨터": "Gold's PC", "오박사의 컴퓨터": "Prof. Oak's PC", "스위치를 끄다": "turn off",
    "도구를 꺼내다": "withdraw item", "도구를 맡기다": "deposit item", "도구를 버리다": "toss item",
    "접속을 끊다": "log off", "포켓몬을 맡기다": "deposit Pokémon", "포켓몬을 데려오다": "withdraw Pokémon",
    "박스를 바꾸다": "change box", "메일박스": "mailbox", "사용하다": "use", "닫다": "close",
    "돌아가다": "go back", "캔슬": "cancel", "싸우다": "fight", "가방": "bag", "도망치다": "run",
    "포켓몬 피리 방송": "Poké Flute channel", "새 게임을 시작한다": "start a new game",
}
SIDES = {"북쪽": "north", "남쪽": "south", "서쪽": "west", "동쪽": "east"}
PUSH = {"위": "up", "아래": "down", "왼": "left", "오른": "right"}
FROM = {"위": "from above", "아래": "from below", "왼": "from the left", "오른": "from the right"}

LEARNED: dict[str, str] = {}  # species and moves seen with their English (rows, ROM)


def _bare(s: str) -> str:
    return s.replace(" ", "")


_INDEX: dict[int, tuple[int, dict]] = {}  # each table by its names without spaces (rebuilt when it grows)


def _lookup(table: dict, s: str) -> str | None:
    """A name in a table, or the same name spaced differently ("좋은상처약" for "좋은 상처약")."""
    if s in table:
        return table[s]
    index = _INDEX.get(id(table))
    if index is None or index[0] != len(table):
        index = _INDEX[id(table)] = (len(table), {_bare(k): v for k, v in reversed(table.items())})
    return index[1].get(_bare(s)) if s.strip() else None


def learn(ko, en) -> None:
    """Remember that a Korean name is this English one (from a row or the ROM)."""
    if isinstance(ko, str) and isinstance(en, str) and HANGUL.search(ko) and en.strip() \
            and not HANGUL.search(en) and en.strip() != "?":
        LEARNED.setdefault(ko.strip(), en.strip())


PAIR = re.compile(r"^([가-힣][가-힣 ]*?)\(([A-Za-z][A-Za-z0-9 .'\-♀♂é]*)\)")


def learn_rows(rows: list[dict]) -> None:
    """The names a run's rows carry in both languages: the party and the foe in each row's facts,
    and the options that start with a name and its English ("몸통박치기(Tackle)을(를) 쓴다")."""
    for row in rows:
        try:
            facts = row.get("facts") or {}
            for member in facts.get("party") or []:
                learn(member[0], member[1])
            battle = facts.get("battle") or {}
            learn(battle.get("foe"), battle.get("foe_en"))
            probs = row.get("probs") or {}
            texts = [row.get("chosen") or ""] + list(probs)
            texts += [k for v in probs.values() if isinstance(v, dict) for k in v]
            for text in texts:
                m = PAIR.match(text) if isinstance(text, str) else None
                if m:
                    learn(m.group(1), m.group(2))
        except Exception:  # noqa: BLE001 - a row of another shape adds nothing
            continue


def load_rom(path: str) -> bool:
    """Every species, move and item name of the Korean ROM beside its English identifier."""
    try:
        from pathlib import Path

        from demos.pokemon import battle as B
        from demos.pokemon.labels import item_en, move_en, species_en
        from demos.pokemon.text import species_name, string_list

        rom = Path(path).read_bytes()
        for i in range(1, 252):
            learn(species_name(rom, i), species_en(i))
        for i, ko in enumerate(B.move_names(path), 1):
            learn(ko, move_en(i))
        for i, ko in enumerate(string_list(rom, 0x1B0000, 255)[0], 1):  # (agent.item_names)
            learn(ko, item_en(i).replace("Poke ", "Poké "))
        return True
    except Exception:  # noqa: BLE001 - without the ROM the tables above and the rows still serve
        return False


def _rest(rest: str) -> str:
    return re.sub(r"\((\d+)번째\)", r"(#\1)", rest)


def name(s: str) -> str:
    """A species, move, item or person: "블레이범(Typhlosion) Lv46" -> "Typhlosion Lv46"."""
    s = s.strip()
    m = re.match(r"^(?P<ko>[^()]+?)\((?P<en>[A-Za-z][^()]*)\)(?P<rest>.*)$", s)
    if m:
        return m["en"] + _rest(m["rest"])
    m = re.match(r"^(?P<base>.+?)(?P<rest>(?: Lv\d+)?(?: \(\d+번째\))?)$", s)
    base, rest = (m["base"], m["rest"]) if m else (s, "")
    for table in (LEARNED, ITEMS, MOVES, PEOPLE):
        got = _lookup(table, base)
        if got:
            return got + _rest(rest)
    return s


def person(s: str) -> str:
    return _lookup(PEOPLE, s.strip()) or name(s)


def _place_part(p: str) -> str | None:
    got = _lookup(TOWNS, p) or _lookup(BUILDINGS, p)
    if got:
        return got
    for pattern, out in ((r"^(\d+)번 ?(?:도로|수로)$", "Route {}"), (r"^지하 ?(\d+)층$", "B{}F"),
                         (r"^(\d+)층$", "{}F"), (r"^(\d+)$", "{}")):
        m = re.match(pattern, p)
        if m:
            return out.format(m.group(1))
    return None


def place(s: str) -> str:
    """A place label (town, then building and floor) part by part, longest known part first:
    "30번 도로 포켓몬 할아버지 집" -> "Route 30 Mr. Pokémon's House". Unknown words stay."""
    words = s.strip().split(" ")
    out, i = [], 0
    while i < len(words):
        for j in range(len(words), i, -1):
            got = _place_part(" ".join(words[i:j]))
            if got is not None:
                out.append(got)
                i = j
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(w for w in out if w)


POSSESSIVE = {"BILLS", "BLUES", "BRUNOS", "CAPTAINS", "COPYCATS", "DELETERS", "DIGLETTS", "DRAGONS", "EARLS",
              "ELMS", "EMYS", "FAMILYS", "FUJIS", "GENTS", "KARENS", "KOGAS", "KURTS", "KYLES", "LANCES",
              "MANIAS", "NEIGHBORS", "OAKS", "PLAYERS", "POKEMONS", "PSYCHICS", "REDS", "SISTERS", "TIMS",
              "WARDENS", "WILLS"}
WORDS = {"POKECENTER": "Pokémon Center", "POKEMON": "Pokémon", "POKEMONS": "Pokémon's", "MART": "Poké Mart",
         "DEPT": "Dept.", "MOUNT": "Mt.", "MR": "Mr.", "LAV": "Lavender", "PP": "PP", "OF": "of", "SS": "S.S.",
         "NE": "NE", "NW": "NW", "SE": "SE", "SW": "SW", "NNE": "NNE", "NNW": "NNW", "SSE": "SSE", "SSW": "SSW"}
MAP_NAMES = {"MAHOGANY_MART_1F": "Mahogany Souvenir Shop", "SILPH_CO_1F": "Silph Co. 1F"}


def map_name(group, number) -> str:
    """The English name of a map from its constant: ROUTE_32 -> "Route 32", ELMS_LAB -> "Elm's Lab"."""
    try:
        from demos.pokemon.labels import map_constant

        const = map_constant(int(group), int(number))
        if not const:
            return ""
        if const in MAP_NAMES:
            return MAP_NAMES[const]
        const = const.replace("FAST_SHIP", "SS_AQUA").replace("HO_OH", "HO-OH")
        out = []
        for t in const.split("_"):
            if t in ("BETA", "SPEECH"):
                continue
            if re.fullmatch(r"B?\d+F", t):
                out.append(t)
            elif t in WORDS:
                out.append(WORDS[t])
            elif t in POSSESSIVE:
                out.append(t[:-1].title() + "'s")
            else:
                out.append(t.title())
        return " ".join(out)
    except Exception:  # noqa: BLE001 - the Korean label is shown instead
        return ""


def keys(s: str) -> str:
    """The buttons column (already shortened by video_tui): its few Korean words."""
    try:
        s = s.replace("가방에서 고른다", "Bag").replace("가방", "Bag").replace("제자리", "stay")
        s = re.sub(r"기술 (\d)번째", r"move \1", s)
        s = re.sub(r"(\d+)번째 포켓몬", r"#\1", s)
        return re.sub(r"\((\d+)번\)", r"(\1)", s)
    except Exception:  # noqa: BLE001
        return s


TEMPLATES = [
    (r"^(?P<n>\d+)단계 끝$", lambda m: f"step {m['n']} done"),
    (r"^(?P<n>\d+)단계 아직$", lambda m: f"step {m['n']} not yet"),
    (r"^(?P<side>북쪽|남쪽|서쪽|동쪽) 길로 (?P<p>.+?)에 간다$", lambda m: f"{SIDES[m['side']]} to {place(m['p'])}"),
    (r"^이곳의 다른 곳\((?P<x>\d+),(?P<y>\d+)\)으로 간다$", lambda m: f"another part of here ({m['x']},{m['y']})"),
    (r"^\((?P<x>\d+),(?P<y>\d+)\)의 물건을 살펴본다$", lambda m: f"examine the thing at ({m['x']},{m['y']})"),
    (r"^바위\((?P<x>\d+),(?P<y>\d+)\)를 (?P<d>위|아래|왼|오른)쪽으로 민다$",
     lambda m: f"push the boulder at ({m['x']},{m['y']}) {PUSH[m['d']]}"),
    (r"^비전머신(?P<n>\d+)\((?P<mv>[^()]+)\)을\(를\) 포켓몬에게 가르친다$",
     lambda m: f"teach HM{m['n']} ({name(m['mv'])}) to a Pokémon"),
    (r"^포켓기어 라디오를 (?P<f>[\d.]+)\((?P<what>[^()]+)\)에 맞춘다$",
     lambda m: f"tune the Pokégear radio to {m['f']} ({FIXED.get(m['what'], m['what'])})"),
    (r"^(?P<who>.+?)에게 말을 건다(?P<n> \(\d+\))?(?:: (?P<side>위|아래|왼|오른)쪽에서)?$",
     lambda m: f"talk to {person(m['who'])}{m['n'] or ''}" + (f" {FROM[m['side']]}" if m["side"] else "")),
    (r"^(?P<a>.+?)을\(를\) (?P<b>.+?)에게 쓴다$", lambda m: f"use {name(m['a'])} on {name(m['b'])}"),
    (r"^(?P<a>.+?)을\(를\) 배우고 (?P<b>.+?)을\(를\) 잊는다$", lambda m: f"learn {name(m['a'])}, forget {name(m['b'])}"),
    (r"^(?P<a>.+?)을\(를\) 배우지 않는다$", lambda m: f"don't learn {name(m['a'])}"),
    (r"^(?P<a>.+?)에게 가르친다$", lambda m: f"teach {name(m['a'])}"),
    (r"^(?P<a>.+?)을\(를\) 살펴본다$", lambda m: f"examine {person(m['a'])}"),
    (r"^(?P<a>.+?)을\(를\) 쓴다$", lambda m: f"use {name(m['a'])}"),
    (r"^(?P<a>.+?)을\(를\) 던진다$", lambda m: f"throw {name(m['a'])}"),
    (r"^(?P<a>.+?)을\(를\) 버린다$", lambda m: f"toss {name(m['a'])}"),
    (r"^(?P<a>.+?)을\(를\) 맡긴다$", lambda m: f"leave {name(m['a'])} in the PC"),
    (r"^(?P<a>.+?)을\(를\) 맨 앞에 세운다$", lambda m: f"put {name(m['a'])} in front"),
    (r"^(?P<a>.+?)\(으\)로 교체한다$", lambda m: f"switch to {name(m['a'])}"),
    (r"^(?P<a>.+?)\(으\)로 바꾼다$", lambda m: f"send out {name(m['a'])}"),
    (r"^(?P<p>.+?)\(으\)로 간다$", lambda m: f"go to {place(m['p'])}"),
    (r"^(?P<p>.+?)에 간다$", lambda m: f"go to {place(m['p'])}"),
    (r"^목표를 바꾼다: (?P<p>.+)$", lambda m: f"change goal: {place(m['p'])}"),
    (r"^목표를 그대로 둔다\((?P<p>.+)\)$", lambda m: f"keep goal ({place(m['p'])})"),
]
TEMPLATES = [(re.compile(p), f) for p, f in TEMPLATES]
SUFFIX = re.compile(r"^(?P<core>.*?)(?P<suffix>(?: \((?:\d+번째 길|여러 맵|\d+)\))+)$")


def _suffix(text: str) -> str:
    out = []
    for part in re.findall(r"\(([^()]*)\)", text):
        m = re.fullmatch(r"(\d+)번째 길", part)
        out.append(f"(way {m.group(1)})" if m else "(several maps)" if part == "여러 맵" else f"({part})")
    return "".join(" " + p for p in out)


def _translate(text: str) -> str | None:
    s = text.strip()
    if s in FIXED:
        return FIXED[s]
    m = SUFFIX.match(s)
    core, suffix = (m["core"], _suffix(m["suffix"])) if m else (s, "")
    if core in FIXED:
        return FIXED[core] + suffix
    for pattern, render in TEMPLATES:
        m = pattern.match(core)
        if m:
            return render(m) + suffix
    got = name(core)  # a bare name: a list's item, a menu's move, a species
    if got != core:
        return got + suffix
    got = place(core)  # a bare place, when every part of it is known
    if not HANGUL.search(got):
        return got + suffix
    return None


def to_english(text) -> str:
    """The option or label in English; the text itself when nothing fits. Never raises."""
    try:
        if not isinstance(text, str) or not HANGUL.search(text):
            return text
        return _translate(text) or text
    except Exception:  # noqa: BLE001 - the dashboard shows the Korean rather than stop
        return text

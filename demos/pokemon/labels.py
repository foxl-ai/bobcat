"""Names for things on screen, so decision options read like a player would say them.

Korean names of species, moves, items, types and places come from the ROM (text.py, maps.py).
This file adds the English identifiers (names_en.json, from pret's constant names) for
identification, and short Korean labels for people (sprite) and buildings (map constant).
No label says what anything is good for.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent

SPRITE_KR = {
    "MOM": "엄마", "ELM": "공박사", "OAK": "오박사", "RIVAL": "빨간 머리 소년", "NURSE": "간호사",
    "CLERK": "점원", "RECEPTIONIST": "안내원", "LINK_RECEPTIONIST": "통신 안내원",
    "OLD_LINK_RECEPTIONIST": "통신 안내원", "GYM_GUIDE": "체육관 안내인", "SCIENTIST": "연구원",
    "YOUNGSTER": "반바지 소년", "LASS": "짧은치마 소녀", "BUG_CATCHER": "곤충채집 소년",
    "TWIN": "쌍둥이", "TEACHER": "선생님", "BEAUTY": "아가씨", "SUPER_NERD": "괴짜",
    "ROCKER": "로커", "POKEFAN_M": "포켓몬 애호가", "POKEFAN_F": "포켓몬 애호가",
    "GRAMPS": "할아버지", "GRANNY": "할머니", "SWIMMER_GUY": "수영하는 남자",
    "SWIMMER_GIRL": "수영하는 여자", "ROCKET": "로켓단원", "ROCKET_GIRL": "로켓단원",
    "FISHER": "낚시꾼", "FISHING_GURU": "낚시 명인", "KIMONO_GIRL": "기모노 소녀", "SAGE": "스님",
    "GENTLEMAN": "신사", "BLACK_BELT": "태권왕", "OFFICER": "경찰관", "CAPTAIN": "선장",
    "SAILOR": "선원", "BIKER": "폭주족", "PHARMACIST": "약사", "COOLTRAINER_M": "엘리트 트레이너",
    "COOLTRAINER_F": "엘리트 트레이너", "GAMEBOY_KID": "게임하는 소년", "ELDER": "장로",
    "KURT": "공방 할아버지", "BILL": "이수재", "POKE_BALL": "몬스터볼", "POKEDEX": "포켓몬 도감",
    "PAPER": "종이", "ROCK": "깰 수 있는 바위", "BOULDER": "밀 수 있는 바위",
    "FRUIT_TREE": "나무열매 나무", "SUDOWOODO": "이상한 나무", "WEIRD_TREE": "이상한 나무",
    "GOLD_TROPHY": "트로피", "SILVER_TROPHY": "트로피", "N64": "게임기", "SNES": "게임기",
    "FAMICOM": "게임기", "VIRTUAL_BOY": "게임기", "CONSOLE": "게임기", "N64": "게임기", "DOLL_1": "인형",
    "DOLL_2": "인형", "BIG_DOLL": "큰 인형", "OLIVINE_RIVAL": "빨간 머리 소년",
    "AZALEA_ROCKET": "로켓단원", "MONSTER": "포켓몬", "FAIRY": "포켓몬", "BIRD": "포켓몬",
    "DRAGON": "포켓몬", "SLOWPOKE": "야돈", "BIG_SNORLAX": "잠만보", "BIG_LAPRAS": "라프라스",
    "BIG_ONIX": "롱스톤", "VOLTORB": "찌리리공", "LAPRAS": "라프라스", "GYARADOS": "갸라도스",
    "LUGIA": "루기아", "HO_OH": "칠색조",
}
GYM_LEADERS = {"FALKNER", "BUGSY", "WHITNEY", "MORTY", "CHUCK", "JASMINE", "PRYCE", "CLAIR",
               "BROCK", "MISTY", "SURGE", "ERIKA", "JANINE", "SABRINA", "BLAINE", "BLUE"}
ELITE = {"WILL", "KOGA", "BRUNO", "KAREN", "LANCE", "RED"}


@lru_cache(maxsize=1)
def english() -> dict:
    return json.loads((HERE / "names_en.json").read_text())


def species_en(species: int) -> str:
    return english()["species"].get(str(species), "?").replace("_", " ").title()


def move_en(move: int) -> str:
    return english()["moves"].get(str(move), "?").replace("_", " ").title()


def item_en(item: int) -> str:
    return english()["items"].get(str(item), "?").replace("_", " ").title()


def person_label(sprite: int) -> str:
    name = english()["sprites"].get(f"{sprite:02X}", "")
    key = name.removeprefix("SPRITE_")
    if key in GYM_LEADERS:
        return "체육관 관장"
    if key in ELITE:
        return "사천왕" if key != "RED" else "트레이너"
    return SPRITE_KR.get(key, "사람")


def map_constant(group: int, number: int) -> str:
    return english()["maps"].get(f"{group},{number}", "")


# story places by their map constant (the game's own names for the maps)
SPECIAL_MAPS = {
    "MR_POKEMONS_HOUSE": "포켓몬 할아버지 집", "ELMS_LAB": "공박사 연구소", "ELMS_HOUSE": "공박사 집",
    "MAHOGANY_MART_1F": "기념품 가게", "DANCE_THEATER": "춤 극장",
    "GOLDENROD_UNDERGROUND_SWITCH_ROOM_ENTRANCES": "스위치 방",
    "GOLDENROD_UNDERGROUND_WAREHOUSE": "지하 창고", "OLIVINE_PORT": "항구", "VERMILION_PORT": "항구",
    "OLIVINE_PORT_PASSAGE": "항구 통로", "VERMILION_PORT_PASSAGE": "항구 통로",
    "POKEMON_FAN_CLUB": "포켓몬 애호가 클럽", "COPYCATS_HOUSE_1F": "흉내쟁이 집 1층",
    "COPYCATS_HOUSE_2F": "흉내쟁이 집 2층", "FAST_SHIP_CABINS_NNW_NNE_NE": "북쪽 객실",
    "FAST_SHIP_CABINS_SW_SSW_NW": "서쪽 객실", "FAST_SHIP_CABINS_SE_SSE_CAPTAINS_CABIN": "객실과 선장실",
    "OLIVINE_CAFE": "카페", "KURTS_HOUSE": "공방 할아버지 집", "ROUTE_26_HEAL_HOUSE": "회복의 집", "WILLS_ROOM": "일목의 방", "KOGAS_ROOM": "독수의 방",
    "BRUNOS_ROOM": "시바의 방", "KARENS_ROOM": "카렌의 방", "LANCES_ROOM": "목호의 방", "HALL_OF_FAME": "전당",
    "PLAYERS_NEIGHBORS_HOUSE": "이웃집", "GOLDENROD_FLOWER_SHOP": "꽃집",
    "GOLDENROD_BIKE_SHOP": "자전거 가게", "GOLDENROD_GAME_CORNER": "게임 코너",
    "GOLDENROD_MAGNET_TRAIN_STATION": "자기부상열차 역", "GOLDENROD_UNDERGROUND": "지하 통로",
    "DAY_CARE": "키우미집", "CIANWOOD_PHARMACY": "약국", "OAKS_LAB": "오박사 연구소",
    "HALL_OF_FAME": "전당", "WILLS_ROOM": "사천왕의 방", "KOGAS_ROOM": "사천왕의 방",
    "BRUNOS_ROOM": "사천왕의 방", "KARENS_ROOM": "사천왕의 방", "LANCES_ROOM": "챔피언의 방",
}
# short words people use in dialog for those places
PLACE_ALIASES = {"연구소": "공박사 연구소", "포켓몬 할아버지": "포켓몬 할아버지 집", "꽃집": "꽃집",
                 "자전거": "자전거 가게", "키우미": "키우미집", "약국": "약국", "라디오": "라디오타워"}
BUILDING_PATTERNS = [
    (r"^TEAM_ROCKET_BASE_B(\d)F$", r"로켓단 아지트 지하 \1층"), (r"^RADIO_TOWER_(\d)F$", r"\1층"),
    (r"^GOLDENROD_UNDERGROUND", "지하 통로"),
    (r"_POKECENTER_1F$", "포켓몬센터"), (r"_POKECENTER_2F$", "포켓몬센터 2층"),
    (r"_DEPT_STORE_B(\d)F$", r"백화점 지하 \1층"), (r"_DEPT_STORE_(\d)F$", r"백화점 \1층"),
    (r"^SILVER_CAVE_ROOM_(\d)$", r"동굴 \1"), (r"_MART$", "프렌들리숍"), (r"_GYM$", "체육관"), (r"_GYM_(\d)F$", r"체육관 \1층"), (r"^ELMS_LAB$", "공박사 연구소"),
    (r"^PLAYERS_HOUSE_1F$", "우리 집 1층"), (r"^PLAYERS_HOUSE_2F$", "우리 집 2층"),
    (r"_GATE$", "관문"), (r"_HOUSE|_SPEECH|_CAFE|_ROOM", "집"), (r"_B(\d)F$", r"지하 \1층"), (r"_B(\d)F_", r"지하 \1층"),
    (r"_(\d)F$", r"\1층"), (r"_ROOF$", "옥상"), (r"_DEPT_STORE", "백화점"),
]


def building_label(group: int, number: int) -> str:
    const = map_constant(group, number)
    if const in SPECIAL_MAPS:
        return SPECIAL_MAPS[const]
    for pattern, label in BUILDING_PATTERNS:
        m = re.search(pattern, const)
        if m:
            return m.expand(label) if "\\" in label else label
    return ""


def place_label(rom_path: str, group: int, number: int) -> str:
    from demos.pokemon.maps import place_name

    town = place_name(rom_path, group, number)
    building = building_label(group, number)
    return f"{town} {building}".strip()

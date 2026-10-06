"""The numbers of a run, from its own files: what was decided and by whom, what it cost, and
when each badge came.

    python -m demos.pokemon.ledger --run artifacts/demos/pokemon/final50-... [--states] [--out ledger.json]

`--states` reads the saved dNNNNNN.state files (every 100 decisions) for the badge count and
the place, so badge times are known to within one save. Nothing here is estimated: counts are
counted, tokens are the server's own input-token counts. The dollar figure is those tokens at
Jev's published list price, a reference point, not what the run cost (that is GPU rental).
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

JEV_LIST = 0.042  # USD per million input tokens: Jev's published list price, a reference only
# the end of the story, by the game's own map names: the first decision logged in each room
MILESTONES = {"WILLS_ROOM": "Elite Four", "LANCES_ROOM": "Champion", "HALL_OF_FAME": "Hall of Fame",
              "FAST_SHIP_1F": "The ship to Kanto", "SILVER_CAVE_ROOM_3": "Red", "TIN_TOWER_ROOF": "Ho-Oh"}


def load(run: Path, walks: bool = False) -> list[dict]:
    """The decision rows. The harness's own "journey" rows (an exit taken without asking, walking
    on to a destination on another map that Bobcat chose) are not decisions: left out unless
    `walks`."""
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines() if line.strip()]
    return rows if walks else [r for r in rows if r.get("kind") != "journey"]


# what the harness did in Bobcat's place outside the overworld tally, as it wrote it into the
# action history (agent.py); the history is saved whole with every save (dNNNNNN.memory.pkl)
OVERRIDES = {
    "(같은 질문 반복: 반대 답)": "yes_no_flipped",
    "(같은 답 반복: 빠져나옴)": "same_answer_backed_out",
    "(메뉴 반복: 빠져나옴)": "menu_run_backed_out",
    "(같은 메뉴 반복: 빠져나옴)": "same_menu_backed_out",
    "(화면에서 빠져나옴)": "watchdog_backed_out",
    "(열지 않은 메뉴를 닫음)": "unopened_menu_closed",
    "(이름 입력: 기본 이름)": "default_name",
}


def overrides(run: Path, limit: int = 0) -> dict | None:
    import pickle

    saves = sorted(run.glob("d0*.memory.pkl"))
    if limit:
        saves = [p for p in saves if int(p.name[1:7]) <= limit]
    if not saves:
        return None
    memory = pickle.loads(saves[-1].read_bytes())
    counts = collections.Counter(OVERRIDES[a] for a in memory.actions if a in OVERRIDES)
    return {"as_of_decision": int(saves[-1].name[1:7]), **{v: counts.get(v, 0) for v in OVERRIDES.values()}}


def ms_by_kind(rows: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("ms"):  # Noul looks (step, catch) are not timed and log 0
            by[r["kind"]].append(r["ms"])
    return {k: {"n": len(v), "p50": round(statistics.median(v), 1), "p95": round(statistics.quantiles(v, n=20)[18] if len(v) > 1 else v[0], 1)}
            for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))}


def room_entries(rows: list[dict]) -> dict:
    """How many times the run walked into the first Elite Four room and into the Champion's room."""
    from demos.pokemon.labels import map_constant

    out, last = {"WILLS_ROOM": 0, "LANCES_ROOM": 0, "HALL_OF_FAME": 0}, None
    for r in rows:
        if not r.get("map"):
            continue
        c = map_constant(*r["map"])
        if c != last and c in out:
            out[c] += 1
        last = c
    return {"eliteFour": out["WILLS_ROOM"], "champion": out["LANCES_ROOM"], "hallOfFame": out["HALL_OF_FAME"]}


def milestones(rows: list[dict]) -> list[dict]:
    from demos.pokemon.labels import map_constant

    out, seen = [], set()
    for n, r in enumerate(rows, 1):
        name = MILESTONES.get(map_constant(*r["map"])) if r.get("map") else None
        if name and name not in seen:
            seen.add(name)
            out.append({"name": name, "by_decision": n, "hours": round((r["t"] - rows[0]["t"]) / 3600, 2),
                        "frames": r.get("frames")})
    return out


def ledger(run: Path, states: bool = False, limit: int = 0) -> dict:
    rows = load(run)
    walked = sum(1 for r in load(run, walks=True) if r.get("kind") == "journey")
    if limit:  # a part of a game continued at a later commit from this part's save at decision `limit`
        rows = rows[:limit]
    tokens = sum(r.get("tokens") or 0 for r in rows)
    by_kind = collections.Counter(r["kind"] for r in rows)
    overworld = [r for r in rows if r["kind"] == "overworld"]
    decided = collections.Counter(r.get("decided") or "?" for r in overworld)
    failed = sum(1 for r in rows if (r.get("status") or 200) != 200)
    seconds = (rows[-1]["t"] - rows[0]["t"]) if rows else 0
    maps = {tuple(r["map"]) for r in rows if r.get("map")}
    out = {
        "run": run.name,
        "decisions": len(rows),
        "by_kind": dict(by_kind.most_common()),
        "overworld_decided": dict(decided.most_common()),
        "overworld_share_bobcat": round(sum(v for k, v in decided.items() if k.startswith("bobcat")) / max(1, len(overworld)), 4),
        "input_tokens": tokens,
        "at_jev_list_usd": round(tokens * JEV_LIST / 1e6, 4),
        "failed_requests": failed,
        "wall_seconds": round(seconds, 1),
        "distinct_maps": len(maps),
        "catch_questions": sum(1 for r in rows if r["kind"] == "catch"),
        # exits the harness took without asking, walking on to a destination Bobcat chose (not decisions)
        "journey_steps": None if limit else walked,
        "milestones": milestones(rows),
        "room_entries": room_entries(rows),
        # the client's own request times (ms), same host as the server: median and 95th percentile by kind
        "ms_by_kind": ms_by_kind(rows),
        "overrides": overrides(run, limit),
        # an exit, talk or sign choice carried out again without asking after a battle or a dialog cut
        # it short (up to 5 times; agent.py overworld_decision); in summary.json when the run ended
        "intent_resumes": None if limit or not (run / "summary.json").exists()
        else json.loads((run / "summary.json").read_text()).get("continued"),
        "model_seconds": round(sum(r.get("ms") or 0 for r in rows) / 1000, 1),
        # the watchdog's back-outs of a screen the loop did not know (agent.py tick); each saved a state
        "watchdog_backouts": None if limit else len(list(run.glob("recovery*.state"))),
    }
    if states:
        from demos.pokemon import ram
        from demos.pokemon.emu import Emu
        from demos.pokemon.labels import place_label

        emu, badges, timeline = Emu(), 0, []
        for path in sorted(run.glob("d0*.state")):
            if limit and int(path.stem[1:]) > limit:
                break
            emu.load_file(path)
            emu.step(1)
            n, b = int(path.stem[1:]), ram.badges(emu)
            if b != badges:
                row = rows[min(n, len(rows)) - 1]
                timeline.append({"badges": b, "by_decision": n, "hours": round((row["t"] - rows[0]["t"]) / 3600, 2),
                                 "input_tokens": sum(r.get("tokens") or 0 for r in rows[:n]),
                                 "place": place_label(str(emu.path), *ram.position(emu)["map"])})
                badges = b
        out["badges"] = badges
        out["badge_timeline"] = timeline
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--states", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="count only the first N decisions (a part of a game)")
    args = parser.parse_args(argv)
    result = ledger(args.run, args.states, args.limit)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

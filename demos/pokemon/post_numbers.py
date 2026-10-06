"""The numbers of the foxl.ai post, written from the runs' ledgers (ledger.py --states), so
the post and its figures never carry a hand-typed number.

    python -m demos.pokemon.post_numbers --final ledger-final.json [--final ledger-part2.json] \
        --control ledger-random.json --commit <sha> --gpu-usd-per-hour 2.0769 --out numbers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RULES = {
    "bobcat_top_action": ("Bobcat's top action", True),
    "bobcat_destination": ("Bobcat's top action for where it chose to go", True),
    "rule_repeated_action": ("Loop rule: the same action 4 times in 50", False),
    "rule_repeat_person_or_sign": ("Loop rule: someone who repeats themselves", False),
    "rule_blocked_exit": ("Loop rule: an exit that failed twice", False),
    "rule_all_set_aside_least_used": ("Loop rule: all set aside, least used", False),
    "rule_no_action_serves_destination": ("Loop rule: nothing serves the destination", False),
}


def merge(parts: list[dict]) -> dict:
    """A run continued from a saved game at a new commit is one game: decisions, tokens and
    the rule tally add up, and badge times count from the start of the first part."""
    out = {"decisions": 0, "input_tokens": 0, "wall_seconds": 0.0, "overworld_decided": {}, "by_kind": {},
           "badge_timeline": [], "failed_requests": 0, "model_seconds": 0.0, "milestones": [], "parts": []}
    for part in parts:
        base_d, base_h, base_t = out["decisions"], out["wall_seconds"] / 3600, out["input_tokens"]
        have = max([t["badges"] for t in out["badge_timeline"]] or [0])
        for t in part.get("badge_timeline", []):
            if t["badges"] > have:  # a continued part's first save shows the badges it started with
                out["badge_timeline"].append({**t, "by_decision": t["by_decision"] + base_d,
                                              "hours": round(t["hours"] + base_h, 2),
                                              "input_tokens": t["input_tokens"] + base_t})
        for m in part.get("milestones", []):
            out["milestones"].append({**m, "by_decision": m["by_decision"] + base_d, "hours": round(m["hours"] + base_h, 2)})
        out["parts"].append({"run": part["run"], "from": base_d + 1, "to": base_d + part["decisions"]})
        out["decisions"] += part["decisions"]
        out["input_tokens"] += part["input_tokens"]
        out["wall_seconds"] += part["wall_seconds"]
        out["model_seconds"] += part.get("model_seconds", 0)
        out["failed_requests"] += part.get("failed_requests", 0)
        if part.get("watchdog_backouts") is not None:
            out["watchdog_backouts"] = out.get("watchdog_backouts", 0) + part["watchdog_backouts"]
        out["ms_by_kind"] = part.get("ms_by_kind")
        for k, v in (part.get("room_entries") or {}).items():
            out.setdefault("room_entries", {})[k] = out.get("room_entries", {}).get(k, 0) + v
        out["overrides"], out["intent_resumes"] = part.get("overrides"), part.get("intent_resumes")
        for key in ("overworld_decided", "by_kind"):
            for k, v in part[key].items():
                out[key][k] = out[key].get(k, 0) + v
    out["badges"] = max([t["badges"] for t in out["badge_timeline"]] or [0])
    return out


def example(spec: str) -> dict:
    """One overworld decision of the final run as it was logged (RUN_DIR:N): the destinations with
    Bobcat's probabilities and the harness's notes, the actions, and what was carried out."""
    import os

    path, _, n = spec.rpartition(":")
    row = json.loads((Path(path) / "decisions.jsonl").read_text().splitlines()[int(n) - 1])
    assert row["kind"] == "overworld", row["kind"]
    place = ""
    if os.environ.get("POKEMON_ROM"):
        from demos.pokemon.labels import place_label

        place = place_label(os.environ["POKEMON_ROM"], *row["map"])
    where = sorted(row["where_probs"].items(), key=lambda kv: -kv[1])[:5]
    return {"decision": int(n), "place": place, "where": row["where"],
            "whereProbs": [{"dest": d, "p": round(p, 3), "why": row["dests"].get(d, "")} for d, p in where],
            "actions": [{"p": round(p, 3), "action": a} for p, a in row["top3"]],
            "chosen": row["chosen"], "decided": row["decided"], "options": row["n_options"]}


def attempts(folder: Path) -> list[dict]:
    """The earlier frozen attempts from a new game, each stopped at a gap in the harness: how far each got."""
    out = []
    for path in folder.glob("final*.json"):
        name = path.stem  # finalN-<sha>
        led = json.loads(path.read_text())
        out.append({"n": int(name[5:].split("-")[0]), "commit": name.split("-")[1], "decisions": led["decisions"],
                    "badges": led.get("badges", 0), "hours": round(led["wall_seconds"] / 3600, 2),
                    "hallOfFame": any(m["name"] == "Hall of Fame" for m in led.get("milestones", []))})
    return sorted(out, key=lambda a: a["n"])


def buttons(run: Path) -> dict:
    """The button control (control.py): Bobcat presses one of the eight buttons from a text grid."""
    from demos.pokemon.labels import map_constant

    rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines() if line.strip()]
    maps = {map_constant(*r["map"]) for r in rows if r.get("map")}
    return {"run": run.name, "presses": len(rows), "maps": sorted(maps),
            "leftHouse": any(not m.startswith("PLAYERS_HOUSE") for m in maps)}


def party(state: Path) -> list[dict]:
    """The party in a saved game of the final run: species (in English) and level."""
    import os

    from demos.pokemon import ram
    from demos.pokemon.emu import Emu
    from demos.pokemon.labels import species_en

    emu = Emu(Path(os.environ["POKEMON_ROM"]))
    emu.load_file(state)
    return [{"species": species_en(m["species"]), "level": m["level"]} for m in ram.party(emu)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", type=Path, action="append", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--commit", action="append", required=True)
    parser.add_argument("--gpu-usd-per-hour", type=float, required=True)
    parser.add_argument("--buttons", type=Path, action="append", default=[], help="a button-control run")
    parser.add_argument("--attempts", type=Path, help="a directory of ledgers of the earlier frozen attempts, finalN-<sha>.json")
    parser.add_argument("--continued", type=int, nargs=2, metavar=("ATTEMPT", "COMMITS"),
                        help="an earlier attempt that was continued from its saves at later commits")
    parser.add_argument("--example", help="RUN_DIR:N, an overworld decision of the final run to show")
    parser.add_argument("--reclaimed", help="the attempts that ended with the host's reclaim, as text ('190, 193 and 195')")
    parser.add_argument("--frames", type=int, help="the emulator frame count at the last decision, for the game time")
    parser.add_argument("--party", type=Path, help="the final run's last save, for the party it ended with")
    parser.add_argument("--extras", type=Path, help="counts read from the run's pages (chain_stats.py): blackouts, wins, Red, Ho-Oh")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    final = merge([json.loads(p.read_text()) for p in args.final])
    control = json.loads(args.control.read_text())
    hours = final["wall_seconds"] / 3600
    # the Hall of Fame room has no decision in it (its scene is waited through): a Kanto badge,
    # which comes only after it, says it was entered too
    hall_of_fame = any(m["name"] == "Hall of Fame" for m in final["milestones"]) or final["badges"] > 8
    import re

    number = int(re.match(r"\D*(\d+)", final["parts"][0]["run"]).group(1))  # finalN-<sha>, recN-<sha>
    every = attempts(args.attempts) if args.attempts else []
    commit = args.commit[0]
    # the attempts at the final run's own commit, run side by side from a new game: all of them
    # are reported, the final run being the first of them to reach the Hall of Fame
    batch = [a for a in every if a["commit"] == commit and a["n"] != number] + [
        {"n": number, "commit": commit, "decisions": final["decisions"], "badges": final["badges"],
         "hours": round(hours, 2), "hallOfFame": hall_of_fame}]
    earlier = [a for a in every if a["commit"] != commit]  # every other attempt, before or after
    if len(args.commit) != len(final["parts"]):
        parser.error("one --commit per --final part")
    progress_b = [{"decision": 0, "badges": 0}] + [{"decision": t["by_decision"], "badges": t["badges"]}
                                                   for t in final["badge_timeline"]]
    if hall_of_fame and final["badges"] <= 8:
        progress_b.append({"decision": next(m["by_decision"] for m in final["milestones"] if m["name"] == "Hall of Fame"),
                           "badges": 9})
    else:  # the line goes on to where the run ended
        progress_b.append({"decision": final["decisions"], "badges": final["badges"]})
    progress_r = [{"decision": 0, "badges": 0}] + [{"decision": t["by_decision"], "badges": t["badges"]}
                                                   for t in control.get("badge_timeline", [])]
    progress_r.append({"decision": control["decisions"], "badges": control.get("badges", 0)})
    top = final["decisions"]  # the random line is drawn to the same length (its own count is in the footnote)
    progress_r = [q for q in progress_r if q["decision"] <= top] + [{"decision": top, "badges": control.get("badges", 0)}]
    step = 10000 if top > 30000 else 5000
    ticks = list(range(0, top + step, step))
    decided = final["overworld_decided"]
    rows = [{"label": RULES.get(k, (k, k.startswith("bobcat")))[0], "n": v, "bobcat": RULES.get(k, (k, k.startswith("bobcat")))[1]}
            for k, v in sorted(decided.items(), key=lambda kv: -kv[1])]
    overworld = sum(decided.values())
    bobcat_share = sum(v for k, v in decided.items() if k.startswith("bobcat")) / max(1, overworld)
    numbers = {
        "pending": False,
        "commit": args.commit,
        "decisions": final["decisions"],
        "byKind": final["by_kind"],
        "badges": final["badges"],
        "hallOfFame": hall_of_fame,
        "milestones": final["milestones"],
        "roomEntries": final.get("room_entries"),
        "parts": [{**part, "commit": c} for part, c in zip(final["parts"], args.commit, strict=True)],
        "gameHours": round(args.frames / 59.7275 / 3600, 1) if args.frames else None,
        "hours": round(hours, 2),
        "inputTokens": final["input_tokens"],
        "gpuUsd": round(hours * args.gpu_usd_per_hour, 2),
        "gpuUsdPerHour": args.gpu_usd_per_hour,
        "atJevListUsd": round(final["input_tokens"] * 0.042 / 1e6, 2),
        "failedRequests": final["failed_requests"],
        "watchdogBackouts": final.get("watchdog_backouts"),
        "msByKind": final.get("ms_by_kind") if len(final["parts"]) == 1 else None,
        "overrides": final.get("overrides") if len(final["parts"]) == 1 else None,
        "intentResumes": final.get("intent_resumes") if len(final["parts"]) == 1 else None,
        "modelShare": round(100 * final["model_seconds"] / max(1, final["wall_seconds"]), 1),
        "continued": {"attempt": args.continued[0], "commits": args.continued[1]} if args.continued else None,
        "bobcatShare": round(100 * bobcat_share, 1),
        "badgeTimeline": final["badge_timeline"],
        "party": party(args.party) if args.party else None,
        "control": {"decisions": control["decisions"], "badges": control.get("badges", 0),
                    "distinctMaps": control.get("distinct_maps"), "run": control["run"],
                    "milestones": control.get("milestones", [])},
        "buttons": [buttons(b) for b in args.buttons],
        "example": example(args.example) if args.example else None,
        "attempts": earlier,
        "attemptNumber": number,
        "batch": batch,
        "batchHallOfFame": sum(1 for a in batch if a["hallOfFame"]),
        "attemptsFigure": {
            "title": "How far each frozen attempt got",
            "dek": (f"{len(earlier)} other attempts, each from a new game at one commit, stopped where the harness "
                    f"met something it did not yet model; the fix became the next attempts' commit. "
                    + (f"{len(batch)} attempts ran side by side at the final commit; "
                       + (f"{sum(1 for a in batch if a['hallOfFame'])} reached the Hall of Fame."
                          if any(a['hallOfFame'] for a in batch) else
                          f"the furthest, attempt {number}, reached the {final['milestones'][-1]['name']}"
                          f"{chr(39)}s room." if final["milestones"] else "none reached the Hall of Fame.")
                       if len(batch) > 1 else f"Attempt {number} is the final run.")),
            "footnote": ("Each earlier attempt was stopped by hand, when it stalled on a gap or when a development run "
                         "had found a gap ahead of it. Badges are read from its last save."
                         + (f" Attempts {args.reclaimed} were still running when the GPU host they shared was "
                            "reclaimed by the cloud; they ended there, not at a gap in the harness." if args.reclaimed else "")
                         + (f" Attempt {args.continued[0]} was then continued from its saves across {args.continued[1]} "
                            "later commits to the credits; it is not counted as a result, and its bar shows its "
                            "first commit only." if args.continued else "")),
        },
        "extras": json.loads(args.extras.read_text()) if args.extras else None,
        "progress": {
            "title": "Badges against decisions",
            "footnote": ((f"Bobcat: one game from a new game, continued from its saves at {len(args.commit) - 1} later commits. "
                          f"Random: every Choice drawn uniformly at the first part's commit, {control['decisions']:,} decisions.")
                         if len(args.commit) > 1 else
                         f"Same harness commit for both. Bobcat: one run from a new game. Random: every Choice drawn "
                         f"uniformly, {control['decisions']:,} decisions."),
            "maxDecision": ticks[-1], "xTicks": ticks, "bobcat": progress_b, "random": progress_r,
            "endLabel": (f"{final['badges']} badges, Red" + (" and Ho-Oh" if any(m["name"] == "Ho-Oh" for m in final["milestones"]) else "")
                         if final["badges"] > 8 else "Hall of Fame") if hall_of_fame else (
                f"{final['badges']} badges, then {final['room_entries']['champion']} losses to the Champion"
                if (final.get("room_entries") or {}).get("champion") else f"{final['badges']} badges"),
        },
        "tally": {
            "title": "Who chose each overworld action",
            "dek": f"{overworld:,} overworld actions in the game; {100 * bobcat_share:.1f}% were Bobcat's own top choice.",
            "footnote": "A loop rule is counted when it set Bobcat's top action aside; the action taken is then Bobcat's "
                        "most probable remaining one or, when every action was set aside, the one done least lately. "
                        "The harness's other fixed rules are listed in the post and counted in the log.",
            "rows": rows,
        },
    }
    args.out.write_text(json.dumps(numbers, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: numbers[k] for k in ("decisions", "badges", "hours", "inputTokens", "gpuUsd", "bobcatShare")}))


if __name__ == "__main__":
    main()

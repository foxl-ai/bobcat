"""Run Bobcat on Korean Pokémon Gold from a saved state.

    POKEMON_ROM=... python -m demos.pokemon.run --start bedroom.state --policy bobcat \
        --decisions 200 --out artifacts/demos/pokemon/run1

Writes decisions.jsonl (one line per question), summary.json and periodic save states, and
prints progress: place, party, decisions, billed tokens and their API-price cost.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from demos.pokemon import battle as B, ram
from demos.pokemon.agent import Agent
from demos.pokemon.emu import Emu
from demos.pokemon.labels import place_label

HERE = Path(__file__).resolve().parent
HALL_OF_FAME = (16, 8)


def make_policy(name: str, model: str):
    from demos.pokemon import policy

    if name == "bobcat":
        return policy.BobcatPolicy(model=model)
    if name == "gpu-split":  # the Bobcat server: 1.1 for overworld and prompts, Flash for battles
        return policy.SplitPolicy(policy.BobcatPolicy(model="bobcat-1.1"),
                                  policy.BobcatPolicy(model="bobcat-flash-1.1"))
    if name == "split":
        return policy.SplitPolicy(policy.SpacePolicy(model="bobcat-1.1", space="sanghwa-na/bobcat"),
                                  policy.SpacePolicy(model="bobcat-flash-1.1", space="sanghwa-na/bobcat-flash"))
    if name == "space":
        return policy.SpacePolicy(model=model,
                                  space="sanghwa-na/bobcat-flash" if "flash" in model else "sanghwa-na/bobcat")
    if name == "random":  # control: same harness, random answers
        return policy.RandomPolicy()
    return policy.StubPolicy()


def resumed_clock(memory, save: Path) -> int:
    """The decision clock a saved game was made at: kept in the memory since the clock was added,
    else the save's own number (dNNNNNN), else, for a copy made from a run's last state, the latest
    decision number the memory holds (a set-aside's end, a shop's, the last look at the guide)."""
    m = memory.__dict__
    if isinstance(m.get("clock_at_save"), int):
        return m["clock_at_save"]
    digits = save.stem[1:] if save.stem[:1] == "d" else ""
    if digits.isdigit() and int(digits) != 99999:
        return int(digits)
    seen = [v for v in (m.get("shop_until") or {}).values() if isinstance(v, int)]
    seen += [v[1] for v in (m.get("ping_pong") or {}).values() if isinstance(v, tuple) and isinstance(v[1], int)]
    seen += [x for x in ((m.get("step_looked") or (0,))[0], m.get("step_since")) if isinstance(x, int)]
    return max(seen, default=0)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--step", type=int, help="development only: start at this walkthrough step of the chapter")
    parser.add_argument("--record", type=Path, help="save a frame every 60 frames here (for the video)")
    parser.add_argument("--walkthrough", type=Path, help="a strategy guide text, one chapter per badge count")
    parser.add_argument("--policy", choices=("bobcat", "space", "split", "gpu-split", "stub", "random"), default="stub")
    parser.add_argument("--model", default="bobcat-flash-1.1")
    parser.add_argument("--decisions", type=int, default=100)
    parser.add_argument("--ticks", type=int, default=100000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--memory", type=Path, help="development only: visits from a memory.json")
    parser.add_argument("--resume", type=Path, help="a saved dNNNNNN.state whose .memory.pkl is beside it: the "
                        "same game goes on with everything the harness remembered (a harness change mid-run)")
    parser.add_argument("--frames-start", type=int, default=0,
                        help="with --resume: the frame count the resumed run had reached (recorded frames keep their names)")
    parser.add_argument("--hall-of-fame-frames", type=int, default=36000,
                        help="after entering the Hall of Fame, run this many frames (the credits), then stop; "
                             "0: go on after it (Kanto's eight badges and Red come after the credits)")
    parser.add_argument("--stop-at-event", type=int, default=0,
                        help="stop once this event flag is set and no battle is on (791: Ho-Oh fought)")
    parser.add_argument("--stop-at-badges", type=int, default=0,
                        help="stop once the badge count reaches this and no battle is on (a shadow test of one chapter)")
    parser.add_argument("--stop-after-win", default="",
                        help="stop when a battle's win line names this (레드: Red on Mt. Silver, the game's last battle)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    emu = Emu()
    emu.load_file(args.resume or args.start)
    emu.frames = args.frames_start
    emu.step(2)
    guide = Path(os.environ.get("POKEMON_GUIDE") or HERE / "guide.ko.txt").read_text().strip()  # (an ablation arm's)
    if args.record:
        args.record.mkdir(parents=True, exist_ok=True)
        emu.record_dir = args.record
    walkthrough = args.walkthrough.read_text() if args.walkthrough else None
    agent = Agent(emu, make_policy(args.policy, args.model), guide, args.out / "decisions.jsonl",
                  walkthrough=walkthrough)
    if args.step and agent.walkthrough:  # development: a saved state mid-chapter, its step given
        lines = [x for x in agent.guide_chapter().splitlines() if x.strip()]
        agent.memory.step = (ram.badges(emu), args.step - 1, lines[args.step - 1])
    if args.resume:
        import pickle

        agent.memory = pickle.loads(args.resume.with_suffix(".memory.pkl").read_bytes())
        agent.last_map = ram.position(emu)["map"]
        for key in ("dest_reached", "stay_count", "recent_actions"):  # loop counters start afresh with
            agent.memory.__dict__.pop(key, None)  # the new harness (the actions it counts can differ)
        agent.memory.blocked, agent.memory.dest_blocked, agent.memory.talked = {}, {}, {}
        agent.memory.__dict__["clock_base"] = resumed_clock(agent.memory, args.resume)
        step = agent.memory.__dict__.get("step")
        if step and agent.walkthrough:  # the same step, as the guide now reads
            lines = [x for x in agent.guide_chapter().splitlines() if x.strip()]
            if step[1] < len(lines):
                agent.memory.step = (step[0], step[1], lines[step[1]])
    if args.memory:  # development: the places the run that saved the state had visited
        saved = json.loads(args.memory.read_text())
        agent.memory.visits = {(g, n): c for g, n, c in saved.get("visits", [])}
    started = time.perf_counter()
    errors, hof = 0, None
    for tick in range(args.ticks):
        try:
            emu.deadline = time.monotonic() + 300  # a tick that never returns is recorded, not a stall
            agent.tick()
            emu.deadline = None
        except ConnectionError:
            raise  # the server is gone: stop rather than guess
        except Exception as error:  # noqa: BLE001 - a long run records a harness error and goes on
            emu.deadline = None
            errors += 1
            with (args.out / "errors.log").open("a") as f:
                import traceback
                f.write(f"--- tick {tick} decisions {len(agent.decisions)}\n{traceback.format_exc()}\n")
            emu.save_file(args.out / f"error{errors:03d}.state")
            emu.step(60)
            if errors >= 50:
                raise
        n = len(agent.decisions)
        if n != getattr(agent, "_seen_n", -1):
            agent._seen_n, agent._seen_frames = n, emu.frames
        elif emu.frames - agent._seen_frames > 36000:  # ten game minutes with no question asked: a screen
            # the harness does not read (final462 sat 23 minutes on a party screen); B out, and say so
            with (args.out / "errors.log").open("a") as f:
                f.write(f"--- tick {tick} decisions {n}: no question for 36000 frames; B x6\n")
            emu.save_file(args.out / f"stall{n:06d}.state")
            for _ in range(6):
                emu.press("b", hold=6, after=30)
            agent._seen_frames = emu.frames
        if n and n % args.save_every == 0 and agent.decisions[-1] is not getattr(agent, "_saved", None):
            agent._saved = agent.decisions[-1]
            agent.memory.__dict__["clock_at_save"] = agent.clock  # (the decision clock goes on across saves)
            emu.save_file(args.out / f"d{n:06d}.state")
            import pickle

            (args.out / f"d{n:06d}.memory.pkl").write_bytes(pickle.dumps(agent.memory))
            (args.out / "memory.json").write_text(json.dumps({
                "decisions": n, "heard": agent.memory.heard, "actions": agent.memory.actions[-30:],
                "goal": agent.memory.goal, "state": agent.base_state(),
                "pages": agent.memory.pages[-40:], "summary": agent.summary(),
                "visits": [[*m, c] for m, c in agent.memory.visits.items()]}, ensure_ascii=False, indent=1))
        if n and n % 10 == 0 and agent.decisions[-1] is not getattr(agent, "_printed", None):
            agent._printed = agent.decisions[-1]
            pos = ram.position(emu)
            party = ", ".join(f"{m['level']}:{m['hp']}/{m['max_hp']}" for m in ram.party(emu))
            s = agent.summary()
            print(f"[{time.perf_counter() - started:7.1f}s] d={n} {place_label(emu.path, *pos['map'])} "
                  f"({pos['x']},{pos['y']}) party[{party}] tokens={s['tokens']} ${s['api_usd']:.4f} "
                  f"last={agent.decisions[-1].chosen}", flush=True)
        if n >= args.decisions:
            break
        if args.stop_at_event and ram.badges(emu) >= 16 and ram.event_flag(emu, args.stop_at_event) \
                and B.read_battle(emu) is None:  # (with all sixteen: final455 met Ho-Oh at seven badges and stopped)
            emu.step(1200)  # the scene after the battle
            if B.read_battle(emu) is None:
                print(f"event {args.stop_at_event} at decision {n}", flush=True)
                break
        if args.stop_at_badges and ram.badges(emu) >= args.stop_at_badges and B.read_battle(emu) is None:
            emu.step(600)  # the scene after the badge
            print(f"badges {ram.badges(emu)} at decision {n}", flush=True)
            break
        if args.stop_after_win and any(args.stop_after_win in page for _, page in agent.memory.__dict__.get("wins", [])):
            emu.step(600)  # the scene after the battle
            print(f"won against {args.stop_after_win} at decision {n}", flush=True)
            break
        if ram.position(emu)["map"] == HALL_OF_FAME and args.hall_of_fame_frames:  # the champion is beaten
            hof = hof or emu.frames
            if emu.frames - hof >= args.hall_of_fame_frames:
                print(f"hall of fame at decision {n}; stopped {args.hall_of_fame_frames} frames later", flush=True)
                break
    emu.save_file(args.out / "end.state")
    if args.save_every:  # and a save to go on from, with its memory (owner, 2026-10-05: the goal is sixteen badges,
        # and runs stopped at the Champion had only a save up to 99 decisions before the win)
        import pickle

        agent.memory.__dict__["clock_at_save"] = agent.clock
        last = len(agent.decisions)
        emu.save_file(args.out / f"d{last:06d}.state")
        (args.out / f"d{last:06d}.memory.pkl").write_bytes(pickle.dumps(agent.memory))
    summary = {**agent.summary(), "frames": emu.frames, "seconds": time.perf_counter() - started,
               "position": ram.position(emu), "party": ram.party(emu),
               "memory_actions": agent.memory.actions[-50:], "pages": agent.memory.pages[-50:]}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("decisions", "tokens", "api_usd", "failed", "by_kind", "position")},
                     ensure_ascii=False, default=str))
    emu.close()


if __name__ == "__main__":
    main()

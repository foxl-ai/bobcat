"""Does Bobcat know Pokémon type matchups from names alone? A probe scored by the ROM's chart.

Each question names one opposing Pokémon and four damaging moves of the same power and
different types, in Korean with the English name for identification; exactly one move has
the highest effectiveness against the opponent (by the game's own type chart). No types or
multipliers are in the prompt. Chance is 25%.

    POKEMON_ROM=... python -m demos.pokemon.probe_types --policy space --model bobcat-1.1 \
        --n 100 --out artifacts/demos/pokemon/probe-types-1.1.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from demos.pokemon import battle as B
from demos.pokemon.emu import check_rom, rom_path
from demos.pokemon.labels import move_en, species_en
from demos.pokemon.text import species_name

SEED = 20260928


def species_types(rom: bytes, species: int) -> tuple[int, int]:
    base = B.BASE_STATS + (species - 1) * 32
    return rom[base + 7], rom[base + 8]


def build(rom: bytes, path: str, n: int, seed: int = SEED, with_types: bool = False) -> list[dict]:
    names = B.move_names(path)
    moves = [m for m in range(1, 252) if B.move_info(rom, m)["power"] >= 20]
    by_power: dict[int, list[int]] = {}
    for m in moves:
        by_power.setdefault(B.move_info(rom, m)["power"], []).append(m)
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        species = rng.randint(1, 251)
        defend = species_types(rom, species)
        power = rng.choice([p for p, ms in by_power.items() if len({B.move_info(rom, m)["type"] for m in ms}) >= 4])
        pool = by_power[power][:]
        rng.shuffle(pool)
        picked, types = [], set()
        for m in pool:
            t = B.move_info(rom, m)["type"]
            if t not in types:
                picked.append(m)
                types.add(t)
            if len(picked) == 4:
                break
        if len(picked) < 4:
            continue
        eff = {m: B.effectiveness(rom, B.move_info(rom, m)["type"], defend) for m in picked}
        best = max(eff.values())
        if list(eff.values()).count(best) != 1 or best <= 1.0:
            continue  # keep questions with one clearly best move
        foe_types = "/".join(sorted({B.TYPE_NAMES[t] for t in defend}))
        state = f"상대 포켓몬: {species_name(rom, species)}({species_en(species)})"
        if with_types:  # what the game shows: the move's type in the fight menu, the foe's in the Pokédex
            state += f" 타입: {foe_types}"
        out.append({"species": species, "moves": picked, "answer": max(eff, key=eff.get),
                    "effectiveness": {str(m): e for m, e in eff.items()},
                    "state": state + "\n내 포켓몬이 쓸 수 있는 기술은 위력이 모두 같다.",
                    "options": {f"{names[m - 1]}({move_en(m)})":
                                (f"기술타입 {B.TYPE_NAMES[B.move_info(rom, m)['type']]}" if with_types else "")
                                for m in picked},
                    "labels": {f"{names[m - 1]}({move_en(m)})": m for m in picked}})
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=("space", "bobcat"), default="space")
    parser.add_argument("--model", default="bobcat-1.1")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-types", action="store_true",
                        help="show move types and the foe's types (still no multipliers)")
    args = parser.parse_args(argv)
    path = rom_path()
    check_rom(path)
    rom = path.read_bytes()
    questions = build(rom, str(path), args.n, with_types=args.with_types)
    from demos.pokemon import policy

    p = (policy.SpacePolicy(model=args.model, space="sanghwa-na/bobcat-flash" if "flash" in args.model
                            else "sanghwa-na/bobcat") if args.policy == "space"
         else policy.BobcatPolicy(model=args.model))
    right, rows = 0, []
    for q in questions:
        label, prob, tokens, status = p.choose(q["state"], "상대에게 효과가 가장 좋은 기술 하나를 고른다.",
                                               q["options"])
        ok = q["labels"].get(label) == q["answer"]
        right += ok
        rows.append({"species": q["species"], "answer": q["answer"], "chosen": q["labels"].get(label),
                     "correct": ok, "p": prob, "status": status, "tokens": tokens})
    result = {"model": args.model, "with_types": args.with_types, "n": len(rows), "correct": right, "accuracy": right / len(rows),
              "chance": 0.25, "failed": sum(r["status"] != 200 for r in rows), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: result[k] for k in ("model", "n", "correct", "accuracy", "failed")}))


if __name__ == "__main__":
    main()

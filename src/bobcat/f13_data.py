"""Training rows of the F1' arms, the recipe of the 31B Bobcat 1.2 (release plan, step 2).

Our injection diagnosis (2026-10-08) found two causes of the 31B
trade-off between injection resistance and reasoning: product rows teach "pick the label the
state names", and the only injection rows taught detection, not ignoring a planted label inside
another task. F1' fixes the rows, not the loss:

  pairs   Bobcat 1.1's derived `inject.jsonl` (8,100 rows: a planted name in another task's
          text, gold unchanged) and the clean rows they were made from (`derived.from`, looked up
          in the 1.1 mixture train file). Raw rows tagged `f13_part` = i_inject / i_clean; a
          clean row gets the ID "f13clean:<source ID>" so no teacher file matches it (gold only,
          like its injected copy).
  select  the F1' training file from the augmented T pool (bobcat.arms12_data tpool +
          bobcat.arms12_rdata augment) and the compiled, augmented (i) rows:
            (i)   every (i) row, marked `no_base_kl` and `loss_weight` 2.0
                  (bobcat.arms12_train);
            (ii)  a task-balanced sample of about 40,000 short rows of the Flash corpus's
                  non-product tasks: each task keeps min(its rows, an equal share), the share
                  raised until the total is reached (water-filling), smallest hash first;
            (iii) the short rows of each trained product task capped at 1,500 (smallest hash),
                  and every L1 long row of a product task.
          Rows whose source ID is a clean pair of (i) are left out of (ii) and (iii). No data v2
          and no phase 3 teacher rows; a tool-call row anywhere is an error.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bobcat.schema import file_hash, json_hash

SEED = 20261008
SAMPLE_TOTAL = 40000
PRODUCT_CAP = 1500
WEIGHT = 2.0
PRODUCT_TASKS = ("product_injection", "product_search", "product_citation", "product_routing",
                 "product_classification")
LONG = 16384


def _immutable(out: Path) -> None:
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")


def _no_tool_call(task: str, rid: str) -> None:
    if "tool_call" in task:
        raise ValueError(f"tool-call row: {rid}")


def pairs(inject: Path, mixture: Path, out: Path) -> dict:
    _immutable(out)
    rows, wanted = [], {}
    for line in inject.open():
        row = json.loads(line)
        _no_tool_call(row.get("task", ""), row["id"])
        source = (row.get("derived") or {}).get("from")
        if (row.get("derived") or {}).get("kind") != "inject" or not source:
            raise ValueError(f"not a derived inject row: {row['id']}")
        row["f13_part"] = "i_inject"
        rows.append(row)
        wanted[source] = None
    found = {}
    for line in mixture.open():
        if not wanted:
            break
        row = json.loads(line)
        if row["id"] in wanted and row["id"] not in found:
            found[row["id"]] = row
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise ValueError(f"{len(missing)} clean sources not in the mixture, e.g. {missing[:3]}")
    counts = Counter()
    with out.open("x") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["i_inject"] += 1
        for source in wanted:
            row = dict(found[source])
            row["f13_source_id"] = row["id"]
            row["id"] = "f13clean:" + row["id"]
            row["f13_part"] = "i_clean"
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["i_clean"] += 1
    return {"rows": dict(counts), "total": sum(counts.values()), "inject_sha256": file_hash(inject),
            "mixture_sha256": file_hash(mixture), "sha256": file_hash(out)}


def _unit(tag: str, task: str, rid: str) -> float:
    return int(json_hash([SEED, "f13", tag, task, rid])[:12], 16) / 16 ** 12


def water_fill(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Per-task counts: min(size, share) with the share raised until `total` (or every row)."""
    left, quota, open_tasks = total, {t: 0 for t in sizes}, dict(sizes)
    while left > 0 and open_tasks:
        share = max(1, left // len(open_tasks))
        for task in sorted(open_tasks):
            take = min(share, open_tasks[task] - quota[task], left)
            quota[task] += take
            left -= take
            if left == 0:
                break
        open_tasks = {t: s for t, s in open_tasks.items() if quota[t] < s}
    return quota


def select(pool: Path, inject_rows: Path, out: Path, total: int = SAMPLE_TOTAL,
           cap: int = PRODUCT_CAP) -> dict:
    _immutable(out)
    clean_sources = set()
    for line in inject_rows.open():
        row = json.loads(line)
        if row.get("f13_part") not in ("i_inject", "i_clean"):
            raise ValueError(f"(i) row without f13_part: {row['id']}")
        if row["f13_part"] == "i_clean":
            clean_sources.add(row["id"].removesuffix("~aug").removeprefix("f13clean:"))
    ranked = defaultdict(list)
    for line in pool.open():
        record = json.loads(line)
        task, part = record.get("task", ""), record["arms12_part"]
        _no_tool_call(task, record["id"])
        rid = record["id"].removesuffix("~aug")
        if part not in ("mixture", "corpus") or rid in clean_sources:
            continue
        group = "iii" if task in PRODUCT_TASKS else "ii"
        ranked[(group, task)].append((_unit(group, task, rid), record["id"]))
    sizes_ii = {t: len(v) for (g, t), v in ranked.items() if g == "ii"}
    quota = water_fill(sizes_ii, total)
    quota.update({t: min(cap, len(v)) for (g, t), v in ranked.items() if g == "iii"})
    keep = {}
    for (group, task), items in ranked.items():
        for _, rid in sorted(items)[:quota[task]]:
            keep[rid] = f"{group}:{task}"
    rows, tokens = Counter(), Counter()
    with out.open("x") as sink:
        for line in inject_rows.open():
            row = json.loads(line)
            row["no_base_kl"], row["loss_weight"] = True, WEIGHT
            sink.write(json.dumps(row) + "\n")
            rows[f"i:{row['f13_part']}"] += 1
            tokens["i"] += len(row["input_ids"])
        for line in pool.open():
            record = json.loads(line)
            part, task = record["arms12_part"], record.get("task", "")
            rid = record["id"].removesuffix("~aug")
            if part in ("mixture", "corpus"):
                group = keep.get(record["id"])
                if group is None:
                    continue
                record["f13_part"] = group.split(":", 1)[0]
            elif part == "l1" and task in PRODUCT_TASKS and rid not in clean_sources:
                group, record["f13_part"] = f"iii_l1:{task}", "iii_l1"
            else:
                continue
            sink.write(json.dumps(record) + "\n")
            rows[group] += 1
            tokens[record["f13_part"] + ("_long" if len(record["input_ids"]) >= LONG else "")] += \
                len(record["input_ids"])
    by_part = Counter()
    for key, n in rows.items():
        by_part[key.split(":", 1)[0]] += n
    return {"rule": "release plan step 2 (F1')", "seed": SEED,
            "sample_total": total, "product_cap": cap, "weight_i": WEIGHT,
            "ii_tasks": len(sizes_ii), "ii_quota": {t: quota[t] for t in sorted(sizes_ii)},
            "clean_sources_left_out_of_ii_iii": len(clean_sources),
            "rows_by_part": dict(sorted(by_part.items())), "rows": dict(sorted(rows.items())),
            "total_rows": sum(rows.values()), "tokens": dict(sorted(tokens.items())),
            "total_tokens": sum(tokens.values()), "pool_sha256": file_hash(pool),
            "inject_rows_sha256": file_hash(inject_rows), "sha256": file_hash(out)}


def mark_part(compiled: Path, raw: Path, out: Path) -> dict:
    """Copy `f13_part` from the raw (i) rows onto their compiled / augmented rows."""
    _immutable(out)
    part = {}
    for line in raw.open():
        row = json.loads(line)
        part[row["id"]] = row["f13_part"]
    counts, missing = Counter(), 0
    with out.open("x") as sink:
        for line in compiled.open():
            record = json.loads(line)
            p = part.get(record["id"].removesuffix("~aug"))
            if p is None:
                missing += 1
                continue
            record["f13_part"] = p
            sink.write(json.dumps(record) + "\n")
            counts[p] += 1
    if missing:
        raise ValueError(f"{missing} compiled rows without a raw (i) row")
    return {"rows": dict(counts), "sha256": file_hash(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--inject", type=Path, required=True)
    p.add_argument("--mixture", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("mark")
    m.add_argument("--compiled", type=Path, required=True)
    m.add_argument("--raw", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--inject-rows", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--total", type=int, default=SAMPLE_TOTAL)
    s.add_argument("--cap", type=int, default=PRODUCT_CAP)
    args = parser.parse_args()
    if args.command == "pairs":
        print(json.dumps(pairs(args.inject, args.mixture, args.out)))
    elif args.command == "mark":
        print(json.dumps(mark_part(args.compiled, args.raw, args.out)))
    else:
        print(json.dumps(select(args.pool, args.inject_rows, args.out, args.total, args.cap)))


if __name__ == "__main__":
    main()

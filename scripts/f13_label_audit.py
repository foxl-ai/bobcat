"""Label sources of the F1' training rows (Bobcat 1.2, 31B; owner question 2026-10-09).

Every row of the F1' training file (bobcat.f13_data select, amendment 12) is traced to the row
it was made from, and to the teacher files the trainer read (bobcat.arms12_train matches a
teacher distribution by row ID):

  i_inject   Bobcat 1.1's derived inject.jsonl            (ID "inject:...")
  i_clean    the Bobcat 1.1 mixture row it was made from  (ID "f13clean:<source ID>")
  ii / iii   the Flash corpus v1 row                      (Flash corpus train.jsonl)
  iii_l1     the L1 long copy                             (l1-long.jsonl), and its corpus row

For each part it counts the source row's `supervision` (hard_label, teacher_only, score_mean, ...),
`label_basis`, `mixture_source` / `flash_source`, and whether a teacher distribution exists for
the row's ID in each teacher file. A row whose source is missing is counted, never guessed.
Reads files only; nothing is trained or served.

    python scripts/f13_label_audit.py --train train.F.compiled.jsonl --corpus corpus-train.jsonl \
        --l1 l1-long.jsonl --inject inject.jsonl --mixture mixture-train.jsonl \
        --teacher teacher12-train.jsonl --teacher teacher-l1.jsonl --teacher aug-teacher.jsonl \
        --out label-audit.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("supervision", "label_basis", "mixture_source", "flash_source", "language_origin")


def base_id(rid: str) -> str:
    return rid.removesuffix("~aug")


def index(path: Path, wanted: set[str]) -> dict[str, dict]:
    """ID -> the provenance fields of the rows whose ID is wanted."""
    found = {}
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            if row.get("id") in wanted:
                found[row["id"]] = {k: row.get(k) for k in (*FIELDS, "derived", "source_id")}
    return found


def teacher_ids(path: Path) -> set[str]:
    out = set()
    with path.open() as rows:
        for line in rows:
            out.add(json.loads(line)["id"])
    return out


def audit(train: Path, corpus: Path, l1: Path, inject: Path, mixture: Path,
          teachers: list[Path]) -> dict:
    parts, ids = defaultdict(list), set()
    with train.open() as rows:
        for line in rows:
            row = json.loads(line)
            part = row.get("f13_part") or row.get("arms12_part")
            parts[part].append({"id": row["id"], "task": row.get("task"),
                                "supervision": row.get("supervision")})
            ids.add(row["id"])
    sources = {
        "i_inject": (inject, lambda r: base_id(r)),
        "i_clean": (mixture, lambda r: base_id(r).removeprefix("f13clean:")),
        "ii": (corpus, base_id),
        "iii": (corpus, base_id),
        "iii_l1": (l1, base_id),
    }
    wanted = defaultdict(set)
    for part, rows in parts.items():
        path, key = sources.get(part, (None, None))
        if path is not None:
            wanted[path] |= {key(r["id"]) for r in rows}
    found = {path: index(path, keys) for path, keys in wanted.items()}
    tsets = {p.name: teacher_ids(p) for p in teachers}
    report = {}
    for part, rows in sorted(parts.items()):
        path, key = sources.get(part, (None, None))
        counts = {f: Counter() for f in (*FIELDS, "compiled_supervision")}
        teacher, missing, by_task = Counter(), 0, Counter()
        for r in rows:
            by_task[r["task"]] += 1
            counts["compiled_supervision"][str(r["supervision"])] += 1
            src = found.get(path, {}).get(key(r["id"])) if path else None
            if src is None:
                missing += 1
            else:
                for f in FIELDS:
                    counts[f][str(src.get(f))] += 1
            hits = [n for n, s in tsets.items() if r["id"] in s or base_id(r["id"]) in s]
            teacher["+".join(sorted(hits)) or "none"] += 1
        report[part] = {"rows": len(rows), "source_file": path.name if path else None,
                        "source_missing": missing,
                        "fields": {f: dict(c.most_common()) for f, c in counts.items()},
                        "teacher_distribution_in": dict(teacher.most_common()),
                        "tasks": dict(by_task.most_common())}
    totals = Counter()
    for rows in parts.values():
        for r in rows:
            hits = any(r["id"] in s or base_id(r["id"]) in s for s in tsets.values())
            totals["with_teacher" if hits else "gold_only"] += 1
    return {"train_rows": sum(len(v) for v in parts.values()), "totals": dict(totals),
            "teacher_files": {n: len(s) for n, s in tsets.items()}, "parts": report}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--l1", type=Path, required=True)
    p.add_argument("--inject", type=Path, required=True)
    p.add_argument("--mixture", type=Path, required=True)
    p.add_argument("--teacher", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.train, a.corpus, a.l1, a.inject, a.mixture, a.teacher)
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"train_rows": result["train_rows"], "totals": result["totals"]}))


if __name__ == "__main__":
    main()

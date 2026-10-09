"""Training rows of the Bobcat 1.2 R arms (plan section 3.3, amendment 3, 2026-10-05).

Starts from the A selection (bobcat.arms12_data select: scale 0.4, rows <= 32,768 tokens; the
same file on both hosts) and changes rows, never their number:

  augment       a seeded half of the Choice rows get a new candidate order, and a seeded half
                of the rows whose state is an object get a new top-level field order. Each
                changed row REPLACES its original (id + "~aug"), so prompt tokens do not grow
                beyond the re-tokenization of the reordered text (counted). Noul and Score
                candidates keep their order (fixed by the contract / ordinal). The target is
                re-indexed by label, soft targets and teacher logits are permuted with the
                candidates (aug-teacher.jsonl). A recompiled row that would exceed the cap
                keeps its original.
  attach-base   each compiled row gets `base_logits`: the frozen base model's candidate logits
                on that exact prompt (bobcat.flash_teacher with the base weights), for the
                KL-to-base term of bobcat.arms12_train.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from collections import Counter
from pathlib import Path

from bobcat.schema import file_hash, json_hash

SEED = 20261005
P_CANDIDATES = 0.5
P_FIELDS = 0.5
CAP = 32768


def coin(tag: str, row_id: str, p: float) -> bool:
    return int(json_hash([SEED, "arms12-r", tag, row_id])[:12], 16) / 16 ** 12 < p


def question_of(row: dict) -> tuple[str, dict]:
    (qid, spec), = row["request"]["questions"].items()
    return qid, spec


def augment_row(row: dict) -> tuple[dict | None, list[int] | None, list[str]]:
    """The changed raw row (or None), the permutation old->new candidate index, and what moved."""
    qid, spec = question_of(row)
    changed, order = [], None
    new = json.loads(json.dumps(row))
    if spec.get("type") == "choice" and isinstance(spec.get("criteria"), dict) \
            and len(spec["criteria"]) > 1 and coin("candidates", row["id"], P_CANDIDATES):
        labels = list(spec["criteria"])
        shuffled = labels[:]
        rng = random.Random(json_hash([SEED, "perm", row["id"]]))
        while shuffled == labels:
            rng.shuffle(shuffled)
        new["request"]["questions"][qid]["criteria"] = {k: spec["criteria"][k] for k in shuffled}
        if list(row["candidate_ids"]) != labels:
            return None, None, ["candidate_ids differ from criteria order"]
        new["candidate_ids"] = shuffled
        order = [labels.index(k) for k in shuffled]          # new position -> old index
        if row.get("soft_target") is not None:
            new["soft_target"] = [row["soft_target"][i] for i in order]
        changed.append("candidates")
    state = row["request"].get("state")
    if isinstance(state, dict) and len(state) > 1 and coin("fields", row["id"], P_FIELDS):
        keys = list(state)
        rng = random.Random(json_hash([SEED, "fields", row["id"]]))
        shuffled = keys[:]
        while shuffled == keys:
            rng.shuffle(shuffled)
        new["request"]["state"] = {k: state[k] for k in shuffled}
        changed.append("fields")
    if not changed:
        return None, None, []
    new["id"] = row["id"] + "~aug"
    new["augmented"] = {"from": row["id"], "changed": changed}
    return new, order, changed


def _compile(job):
    from bobcat import decision_curriculum_v2 as dcv2
    from bobcat import flash_data

    kind, line = job
    record = dcv2._compile_v2(line) if kind == "v2" else flash_data._compile(line)
    return record


def augment(selected: Path, raws_v2: list[Path], raws_flash: list[Path], teachers: list[Path],
            model_dir: Path, identifiers: Path, out_dir: Path, workers: int) -> dict:
    from bobcat import flash_data

    out_dir.mkdir(parents=True, exist_ok=True)
    sel = [json.loads(line) for line in selected.open()]
    wanted = {r["id"] for r in sel}
    raw, kind_of = {}, {}
    for kind, paths in (("v2", raws_v2), ("flash", raws_flash)):
        for path in paths:
            for line in path.open():
                row = json.loads(line)
                if row["id"] in wanted:
                    raw[row["id"]] = row
                    kind_of[row["id"]] = kind
    teacher = {}
    for path in teachers:
        for line in path.open():
            item = json.loads(line)
            if item["id"] in wanted:
                teacher[item["id"]] = item["logits"]
    jobs, plans, counts = [], {}, Counter()
    for rec in sel:
        row = raw.get(rec["id"])
        if row is None:
            counts["no_raw_row"] += 1
            continue
        new, order, changed = augment_row(row)
        if new is None:
            if changed:
                counts["skipped_" + changed[0]] += 1
            continue
        plans[rec["id"]] = (order, changed)
        jobs.append((kind_of[rec["id"]], json.dumps(new, ensure_ascii=False)))
        for c in changed:
            counts["changed_" + c] += 1
    compiled = {}
    with mp.get_context("fork").Pool(workers, initializer=flash_data._init,
                                      initargs=(str(model_dir), str(identifiers), CAP)) as pool:
        for record in pool.imap(_compile, jobs, chunksize=16):
            if "error" in record:
                counts["recompile_failed_kept_original"] += 1
                continue
            compiled[record["id"].removesuffix("~aug")] = record
    tokens_before = tokens_after = 0
    out_rows = out_dir / "train.R.compiled.jsonl"
    with out_rows.open("x") as sink, (out_dir / "aug-teacher.jsonl").open("x") as tsink:
        for rec in sel:
            new = compiled.get(rec["id"])
            if new is None:
                sink.write(json.dumps(rec) + "\n")
                continue
            order, changed = plans[rec["id"]]
            tokens_before += len(rec["input_ids"])
            tokens_after += len(new["input_ids"])
            new["augmented"] = changed
            if "arms12_part" in rec:
                new["arms12_part"] = rec["arms12_part"]
            sink.write(json.dumps(new) + "\n")
            counts["rows_replaced"] += 1
            t = teacher.get(rec["id"])
            if t is not None:
                tsink.write(json.dumps({"id": new["id"], "logits": [t[i] for i in order]
                                        if order else t}) + "\n")
                counts["teacher_rows_permuted"] += 1
    manifest = {"schema": "bobcat-arms12-r-train-v1", "seed": SEED, "p_candidates": P_CANDIDATES,
                "p_fields": P_FIELDS, "cap": CAP, "rows": len(sel), "counts": dict(counts),
                "replaced_tokens_before": tokens_before, "replaced_tokens_after": tokens_after,
                "selected": {"path": str(selected), "sha256": file_hash(selected)},
                "sha256": file_hash(out_rows),
                "aug_teacher_sha256": file_hash(out_dir / "aug-teacher.jsonl")}
    (out_dir / "train.R.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def attach_base(compiled: Path, base: list[Path], out: Path) -> dict:
    logits = {}
    for path in base:
        for line in path.open():
            item = json.loads(line)
            logits[item["id"]] = item["logits"]
    counts = Counter()
    with out.open("x") as sink:
        for line in compiled.open():
            rec = json.loads(line)
            z = logits.get(rec["id"])
            if z is not None and len(z) == len(rec["option_ids"]):
                rec["base_logits"] = z
                counts["with_base"] += 1
            else:
                counts["without_base"] += 1
            sink.write(json.dumps(rec) + "\n")
    return {"rows": sum(counts.values()), **counts, "sha256": file_hash(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("augment")
    a.add_argument("--selected", type=Path, required=True)
    a.add_argument("--raw-v2", type=Path, action="append", required=True,
                   help="decision curriculum v2 rows (compiled by decision_curriculum_v2)")
    a.add_argument("--raw-flash", type=Path, action="append", required=True,
                   help="Flash corpus / L1 rows (compiled by flash_data)")
    a.add_argument("--teacher", type=Path, action="append", default=[])
    a.add_argument("--model-dir", type=Path, required=True)
    a.add_argument("--identifiers", type=Path,
                   default=Path("reports/2026-09-22-glm-readout-preflight.json"))
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--workers", type=int, default=64)
    b = sub.add_parser("attach-base")
    b.add_argument("--compiled", type=Path, required=True)
    b.add_argument("--base", type=Path, action="append", required=True)
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "augment":
        m = augment(args.selected, args.raw_v2, args.raw_flash, args.teacher, args.model_dir,
                    args.identifiers, args.out_dir, args.workers)
        print(json.dumps({k: m[k] for k in ("rows", "counts", "replaced_tokens_before",
                                            "replaced_tokens_after")}))
    else:
        print(json.dumps(attach_base(args.compiled, args.base, args.out)))


if __name__ == "__main__":
    main()

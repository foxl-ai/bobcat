"""Bobcat Flash 1.2 training data, recipe R1 (2026-09-26).

Pre-registered in an internal file before any of it existed.
Long rows are part of training from the start (stage 1), not a continuation.

  filter       Flash corpus v1 train rows minus every row whose text keys meet an evaluation
               split or sealed final (eval v2 dev/calibration/final, fresh finals 1-3). The
               finals are read for their text keys only; no model sees them.
  build        L1: padded copies (student tokens) of corpus rows by a per-task plan over the
               whole corpus (teacher-mixture product tasks, public tasks, policy, requestion,
               generated workflow, English NLI). Each copy keeps its source's state unchanged
               beside passages from OTHER training components (bobcat.student_data_v11:
               KLUE MRC training contexts, BoolQ passages, HelpSteer2 responses; training pad
               keys and layouts, never the evaluation's), fitted to 0.9-1.0 x a level drawn
               per row from 2K-30K. The tool-call task never appears. `--avoid` puts rows
               already padded by another build last, so a second build (R2L) pads other rows
               first. Writes long.jsonl and manifest.json.
  stage2       compiled stage-2 rows: the corpus rows of the teacher mixture plus the long
               rows padded from them.
  q1set        the single-stage rows of the depth-pruned Qwen3.8 track (amendment 2): every
               mixture row, every long row and a seeded 20% of the other corpus rows.
  teacher-map  teacher logits for the long rows: each copy takes the teacher's distribution
               on its UNPADDED source question (same candidates, same order).
Audits reuse `bobcat.flash_longctx audit`. Nothing here reads model output except the
teacher logits it maps, and nothing reads Jev.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bobcat.schema import file_hash, json_hash

PLAN = {
    "product_search": 1000, "product_citation": 700, "product_injection": 800,
    "product_routing": 600, "product_classification": 300,
    "klue_ynat": 600, "kornli_multinli": 250, "kornli_snli_1": 100, "klue_nli": 250,
    "klue_sts": 100, "nsmc": 200, "boolq": 350, "banking77": 200, "massive_en-US": 200,
    "massive_ko-KR": 200, "helpsteer2": 100, "helpsteer3": 150, "arc_easy": 80,
    "arc_challenge": 40, "policy_*": 500, "flash_requestion": 500, "flash_workflow": 500,
    "flash_english_nli": 280,
}
LEVELS = (2048, 4096, 8192, 12288, 16384, 24576, 30720)
PASSES = 2
MIXTURE = "bobcat1_mixture"
FORBIDDEN_TASK_WORDS = ("tool_call", "tool-call", "toolcall")


def read_jsonl(path: Path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> None:
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def forbidden_keys(paths) -> set[str]:
    keys = set()
    for path in paths:
        for row in read_jsonl(Path(path)):
            keys.update(row.get("text_keys", []))
    return keys


def filter_corpus(corpus: Path, out: Path, forbidden: list[Path]) -> dict:
    """The corpus without rows meeting evaluation or final text (order kept)."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    keys = forbidden_keys(forbidden)
    kept, dropped = 0, Counter()
    with corpus.open() as source, out.open("x") as sink:
        for line in source:
            row = json.loads(line)
            if any(word in row["task"] for word in FORBIDDEN_TASK_WORDS):
                raise ValueError("The corpus holds tool-call rows; the task must stay held out.")
            if set(row.get("text_keys", [])) & keys:
                dropped[row.get("flash_source") or "unknown"] += 1
                continue
            sink.write(line if line.endswith("\n") else line + "\n")
            kept += 1
    return {"rows": kept, "dropped": dict(dropped), "dropped_total": sum(dropped.values()),
            "forbidden_text_keys": len(keys), "corpus_sha256": file_hash(corpus),
            "sha256": file_hash(out),
            "forbidden_files": {Path(p).name: file_hash(Path(p)) for p in forbidden}}


def plan_key(task: str, plan: dict) -> str | None:
    if task in plan:
        return task
    for key in plan:
        if key.endswith("*") and task.startswith(key[:-1]):
            return key
    return None


def choose(rows: list[dict], plan: dict, seed: int, avoid: set[str] = frozenset(),
           passes: int = PASSES) -> list[tuple[dict, int]]:
    """(row, pass) picks per plan key: rows in a seeded hash order (rows in `avoid` last);
    a key with fewer rows than its count takes a second pass over the same order."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = plan_key(row["task"], plan)
        if key is None or not isinstance(row["request"].get("state"), dict):
            continue
        groups.setdefault(key, []).append(row)
    picks = []
    for key, count in plan.items():
        ordered = sorted(groups.get(key, []), key=lambda r: (
            r["id"] in avoid, json_hash([seed, "flash12-l1", key, r["id"]])))
        taken = []
        for n in range(passes):
            for row in ordered:
                if len(taken) >= count:
                    break
                taken.append((row, n))
        picks += taken
    return picks


def level_of(seed: int, row_id: str, n: int, levels=LEVELS) -> int:
    return levels[int(json_hash([seed, "flash12-level", row_id, n])[:8], 16) % len(levels)]


def pad_copies(picks, seed: int, model_dir: Path, identifiers: Path, workers: int,
               pool_rows: list[dict], levels=LEVELS) -> list[dict]:
    """Fitted copies through bobcat.student_data_v11 (its padding, keys, layouts, fitting)."""
    import multiprocessing

    from bobcat import student_data_v11 as v11

    v11._Length.pools = v11.passage_pool(pool_rows)
    jobs = [(row, level_of(seed, row["id"], n, levels), seed, n) for row, n in picks]
    context = multiprocessing.get_context("fork")
    with context.Pool(workers, initializer=v11._Length.init,
                      initargs=(str(model_dir), str(identifiers), 2 * max(levels) + 64)) as pool:
        return pool.map(v11._Length.work, jobs, chunksize=4)


def build(corpus: Path, model_dir: Path, identifiers: Path, out: Path, *, seed: int,
          workers: int, plan: dict = PLAN, levels=LEVELS, forbidden: tuple = (),
          avoid: tuple = (), copier=pad_copies) -> dict:
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new directory.")
    rows = list(read_jsonl(corpus))
    if any(any(w in r["task"] for w in FORBIDDEN_TASK_WORDS) for r in rows):
        raise ValueError("The corpus holds tool-call rows; the task must stay held out.")
    keys = forbidden_keys(forbidden)
    meets = {r["id"] for r in rows if set(r.get("text_keys", [])) & keys}
    rows = [r for r in rows if r["id"] not in meets]
    avoided = {r["derived"]["from"] for path in avoid for r in read_jsonl(Path(path))}
    picks = choose(rows, plan, seed, avoided)
    results = copier(picks, seed, model_dir, identifiers, workers, rows, levels)
    by_source = {r["id"]: r for r in rows}
    copies, failed, meeting = [], Counter(), 0
    for (row, _n), copy in zip(picks, results, strict=True):
        key = plan_key(row["task"], plan)
        if copy is None:
            failed[key] += 1
            continue
        if set(copy.get("text_keys", [])) & keys:
            meeting += 1
            continue
        copy["flash_source"] = "long_context"
        copy["long_source"] = by_source[copy["derived"]["from"]].get("flash_source")
        copies.append(copy)
    ids = Counter(c["id"] for c in copies)
    if any(v > 1 for v in ids.values()):
        raise ValueError("Duplicate long-row IDs.")
    out.mkdir(parents=True)
    write_jsonl(out / "long.jsonl", copies)
    tokens = [c["derived"]["tokens"] for c in copies]
    manifest = {
        "schema": "bobcat-flash12-l1-v1", "seed": seed, "plan": plan, "levels": list(levels),
        "passes": PASSES, "planned": len(picks), "made": len(copies),
        "not_fitted_by_key": dict(failed), "padded_copies_meeting_forbidden_text": meeting,
        "forbidden": {"files": {Path(p).name: file_hash(Path(p)) for p in forbidden},
                      "text_keys": len(keys), "corpus_rows_left_out": len(meets)},
        "avoided_source_rows": len(avoided),
        "by_key": dict(Counter(plan_key(c["task"], plan) for c in copies)),
        "by_level": {str(k): v for k, v in sorted(Counter(c["derived"]["level"]
                                                          for c in copies).items())},
        "by_long_source": dict(Counter(c["long_source"] for c in copies)),
        "by_language": dict(Counter(c["language"] for c in copies)),
        "padding_language": dict(Counter(c["derived"]["language"] for c in copies)),
        "layout": dict(Counter(c["derived"]["layout"] for c in copies)),
        "second_pass_copies": sum(1 for c in copies if c["derived"].get("pass")),
        "tokens": {"sum": sum(tokens), "max": max(tokens, default=0),
                   "mean": sum(tokens) / len(tokens) if tokens else 0},
        "sha256": file_hash(out / "long.jsonl"), "corpus_sha256": file_hash(corpus),
        "tokenizer": json.loads((model_dir / "bobcat-download.json").read_text())["repo"]
        if (model_dir / "bobcat-download.json").exists() else None,
        "generator_sha256": file_hash(Path(__file__)),
        "held_out_task": "product_tool_call (never built)", "jev_outputs_used": False,
        "teacher": "Bobcat 1.1 r16semif on the unpadded source question (teacher-map)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def stage2(compiled: Path, long_compiled: list[Path], long_rows: list[Path], out: Path) -> dict:
    """Stage-2 rows: compiled corpus rows of the teacher mixture and the compiled long rows
    whose source row came from the mixture."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    from_mixture = {r["id"] for path in long_rows for r in read_jsonl(path)
                    if r.get("long_source") == MIXTURE}
    counts = Counter()
    with out.open("x") as sink:
        for line in compiled.open():
            if json.loads(line).get("source") == MIXTURE:
                sink.write(line if line.endswith("\n") else line + "\n")
                counts["mixture"] += 1
        for path in long_compiled:
            for line in path.open():
                if json.loads(line)["id"] in from_mixture:
                    sink.write(line if line.endswith("\n") else line + "\n")
                    counts["long_from_mixture"] += 1
    return {**counts, "rows": sum(counts.values()), "sha256": file_hash(out)}


def q1_set(compiled: Path, long_compiled: list[Path], out: Path, *, share: float,
           seed: int) -> dict:
    """The Q1 (depth-pruned Qwen3.8) single-stage rows: every teacher-mixture row, every
    long row, and a seeded `share` of the other corpus rows (row-ID hash)."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    counts = Counter()
    with out.open("x") as sink:
        for line in compiled.open():
            record = json.loads(line)
            if record.get("source") == MIXTURE:
                counts["mixture"] += 1
            elif int(json_hash([seed, "flash12-q1-share", record["id"]])[:12], 16) \
                    / 16 ** 12 < share:
                counts["other_sampled"] += 1
            else:
                counts["other_left_out"] += 1
                continue
            sink.write(line if line.endswith("\n") else line + "\n")
        for path in long_compiled:
            for line in path.open():
                sink.write(line if line.endswith("\n") else line + "\n")
                counts["long"] += 1
    rows = counts["mixture"] + counts["other_sampled"] + counts["long"]
    return {**counts, "rows": rows, "share": share, "seed": seed, "sha256": file_hash(out)}


def teacher_map(long_rows: Path, teacher: list[Path], out: Path) -> dict:
    wanted = {}
    for row in read_jsonl(long_rows):
        wanted[row["id"]] = (row["derived"]["from"], len(row["candidate_ids"]))
    sources = {source for source, _ in wanted.values()}
    logits = {}
    for path in teacher:
        for record in read_jsonl(path):
            if record["id"] in sources:
                logits[record["id"]] = record["logits"]
    written, missing = 0, 0
    with out.open("x") as sink:
        for row_id, (source, count) in wanted.items():
            value = logits.get(source)
            if value is None or len(value) != count:
                missing += 1
                continue
            sink.write(json.dumps({"id": row_id, "logits": value, "from": source}) + "\n")
            written += 1
    return {"rows": written, "long_rows_without_teacher": missing, "sha256": file_hash(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("filter")
    f.add_argument("--corpus", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--forbidden", type=Path, action="append", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpus", type=Path, required=True)
    b.add_argument("--model-dir", type=Path, required=True, help="student base (tokenizer)")
    b.add_argument("--identifiers", type=Path,
                   default=Path("reports/2026-09-22-glm-readout-preflight.json"))
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seed", type=int, default=2026092641)
    b.add_argument("--workers", type=int, default=64)
    b.add_argument("--forbidden", type=Path, action="append", default=[])
    b.add_argument("--avoid", type=Path, action="append", default=[],
                   help="long.jsonl of an earlier build: its source rows are padded last")
    s = sub.add_parser("stage2")
    s.add_argument("--compiled", type=Path, required=True)
    s.add_argument("--long-compiled", type=Path, action="append", required=True)
    s.add_argument("--long-rows", type=Path, action="append", required=True)
    s.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("q1set")
    q.add_argument("--compiled", type=Path, required=True)
    q.add_argument("--long-compiled", type=Path, action="append", required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--share", type=float, default=0.2)
    q.add_argument("--seed", type=int, default=20260927)
    t = sub.add_parser("teacher-map")
    t.add_argument("--long", type=Path, required=True)
    t.add_argument("--teacher", type=Path, action="append", required=True)
    t.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "filter":
        print(json.dumps(filter_corpus(args.corpus, args.out, args.forbidden)))
    elif args.command == "build":
        manifest = build(args.corpus, args.model_dir, args.identifiers, args.out,
                         seed=args.seed, workers=args.workers, forbidden=tuple(args.forbidden),
                         avoid=tuple(args.avoid))
        print(json.dumps({k: manifest[k] for k in ("planned", "made", "by_level", "tokens")}))
    elif args.command == "q1set":
        print(json.dumps(q1_set(args.compiled, args.long_compiled, args.out, share=args.share,
                                seed=args.seed)))
    elif args.command == "stage2":
        print(json.dumps(stage2(args.compiled, args.long_compiled, args.long_rows, args.out)))
    else:
        print(json.dumps(teacher_map(args.long, args.teacher, args.out)))


if __name__ == "__main__":
    main()

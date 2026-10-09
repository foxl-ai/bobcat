"""Training rows of the Bobcat 1.2 arms A26 / A31 (phase 4, 2026-10-05).

One compiled file, the same for both bases (Gemma-4-26B-A4B-it and Gemma-4-31B-it share
tokenizer.json, tokenizer_config.json and chat_template.jinja byte for byte). Pre-registered
in a pre-registration file before any arm or measurement existed.

Parts and their kept fractions (PLAN), each multiplied by one global --scale chosen by the
pre-registered throughput rule (the largest of SCALES whose estimated 31B training time fits
the budget; short and long rows timed by separate preflights), every fraction capped at 1:
  v2        decision curriculum v2 train (code gold, public labels; soft targets)      1.00
  v2_long   decision curriculum v2 train_long (8K-96K tokens)                           0.50
  mixture   Flash corpus v1 rows of the earlier mixture (gold + Bobcat 1.1 teacher)    1.00
  corpus    the other Flash corpus v1 rows (Bobcat 1.1 teacher, gold where it exists)   0.25
  l1        Flash 1.2 R1 long copies of corpus rows (2K-30K tokens, teacher-mapped)     0.50
A row is kept when the hash of (seed, part, row ID) falls under its fraction, so a smaller
scale keeps a subset of a larger one. The trainer shuffles; this file only selects.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bobcat.schema import file_hash, json_hash

PLAN = {"v2": 1.0, "v2_long": 0.5, "mixture": 1.0, "corpus": 0.25, "l1": 0.5}
SCALES = (1.0, 0.8, 0.6, 0.5, 0.4)
LONG = 16384                    # rows at least this long are timed by the long preflight
MIXTURE = "bobcat1_mixture"
SEED = 20261005


def kept(part: str, row_id: str, fraction: float, seed: int = SEED) -> bool:
    if fraction >= 1.0:
        return True
    return int(json_hash([seed, "arms12", part, row_id])[:12], 16) / 16 ** 12 < fraction


def part_of(name: str, record: dict) -> str:
    if name == "corpus":
        return "mixture" if record.get("source") == MIXTURE else "corpus"
    return name


def select(inputs: dict[str, Path], out: Path, scale: float, seed: int = SEED,
           max_tokens: int | None = None) -> dict:
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    fractions = {k: min(1.0, v * scale) for k, v in PLAN.items()}
    rows, tokens, dropped, too_long = Counter(), Counter(), Counter(), Counter()
    detail = defaultdict(Counter)
    longest = Counter()
    with out.open("x") as sink:
        for name, path in inputs.items():
            with path.open() as stream:
                for line in stream:
                    record = json.loads(line)
                    part = part_of(name, record)
                    if not kept(part, record["id"], fractions[part], seed):
                        dropped[part] += 1
                        continue
                    n = len(record["input_ids"])
                    if max_tokens and n > max_tokens:
                        too_long[part] += 1
                        continue
                    sink.write(line if line.endswith("\n") else line + "\n")
                    rows[part] += 1
                    tokens[part] += n
                    longest[part] = max(longest[part], n)
                    key = record.get("family") or record.get("task") or "unknown"
                    detail[part][key] += 1
                    if record.get("soft_target") is not None:
                        detail[part]["(soft_target)"] += 1
    return {"schema": "bobcat-arms12-train-v1", "seed": seed, "scale": scale,
            "plan": PLAN, "fractions": fractions, "rows": dict(rows), "tokens": dict(tokens),
            "total_rows": sum(rows.values()), "total_tokens": sum(tokens.values()),
            "dropped": dict(dropped), "longest": dict(longest), "max_tokens": max_tokens,
            "left_out_over_max_tokens": dict(too_long),
            "by_family_or_task": {k: dict(v) for k, v in detail.items()},
            "inputs": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in inputs.items()},
            "sha256": file_hash(out)}


T_POOL = {"v2": 1.0, "v2_long": 0.5, "mixture": 1.0, "corpus": 1.0, "l1": 0.2}
T_SCALES = (1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.1, 0.0)


def t_pool(inputs: dict[str, Path], out: Path, max_tokens: int, seed: int = SEED) -> dict:
    """T-arm candidate rows (amendment 4b): the whole Flash 1.1 product corpus (mixture and the
    other corpus rows at their full counts), L1 at the R fraction (0.2), and data v2 / v2_long at
    their largest T fraction; each row tagged with its part. tselect then scales data v2 only."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    counts, tokens = Counter(), Counter()
    with out.open("x") as sink:
        for name, path in inputs.items():
            for line in path.open():
                record = json.loads(line)
                part = part_of(name, record)
                n = len(record["input_ids"])
                if n > max_tokens or not kept(part, record["id"], T_POOL[part], seed):
                    continue
                record["arms12_part"] = part
                sink.write(json.dumps(record) + "\n")
                counts[part] += 1
                tokens[part] += n
    return {"pool": T_POOL, "rows": dict(counts), "tokens": dict(tokens),
            "max_tokens": max_tokens, "sha256": file_hash(out)}


def t_keep(record: dict, scale: float, seed: int = SEED) -> bool:
    part = record["arms12_part"]
    rid = record["id"].removesuffix("~aug")
    if part in ("mixture", "corpus", "l1"):
        return True                                   # product rows are never scaled
    return kept(part, rid, PLAN[part] * scale, seed)  # v2 1.0 x s, v2_long 0.5 x s


def t_tokens(pool: Path, seed: int = SEED) -> dict:
    totals = {s: {"short": 0, "long": 0} for s in T_SCALES}
    for line in pool.open():
        record = json.loads(line)
        side = "short" if len(record["input_ids"]) < LONG else "long"
        for s in T_SCALES:
            if t_keep(record, s, seed):
                totals[s][side] += len(record["input_ids"])
    return {str(s): t for s, t in totals.items()}


def t_select(pool: Path, out: Path, scale: float, seed: int = SEED) -> dict:
    counts, tokens = Counter(), Counter()
    with out.open("x") as sink:
        for line in pool.open():
            record = json.loads(line)
            if t_keep(record, scale, seed):
                sink.write(line if line.endswith("\n") else line + "\n")
                counts[record["arms12_part"]] += 1
                tokens[record["arms12_part"]] += len(record["input_ids"])
    return {"scale_v2": scale, "rows": dict(counts), "tokens": dict(tokens),
            "total_tokens": sum(tokens.values()), "sha256": file_hash(out)}


J_INJECTION = "product_injection"
J_SAMPLED = ("product_search", "product_citation", "product_routing", "product_classification")
J_PER_TASK = 5000
J_SEED = 20261007


def j_select(pool: Path, out: Path, per_task: int = J_PER_TASK, seed: int = J_SEED) -> dict:
    """J arms (plan section 4, 2026-10-07) from the augmented T pool: every short product
    injection row (external-document inspection), the `per_task` short rows of each other
    trained product task with the smallest hash (fewer if a task has fewer), and every L1 long
    row of a product task. No data v2, no phase 3 teacher rows; tool-call review never appears."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    product = (J_INJECTION, *J_SAMPLED)

    def unit(record: dict) -> float:
        rid = record["id"].removesuffix("~aug")
        return int(json_hash([seed, "j12", record["task"], rid])[:12], 16) / 16 ** 12

    ranked = defaultdict(list)
    for line in pool.open():
        record = json.loads(line)
        task = record.get("task", "")
        if "tool_call" in task:
            raise ValueError(f"tool-call row in the pool: {record['id']}")
        if record["arms12_part"] in ("mixture", "corpus") and task in J_SAMPLED:
            ranked[task].append((unit(record), record["id"]))
    sampled = {rid for task, items in ranked.items() for _, rid in sorted(items)[:per_task]}
    rows, tokens = Counter(), Counter()
    with out.open("x") as sink:
        for line in pool.open():
            record = json.loads(line)
            part, task = record["arms12_part"], record.get("task", "")
            if part in ("mixture", "corpus"):
                keep = task == J_INJECTION or record["id"] in sampled
                group = f"short:{task}"
            elif part == "l1":
                keep, group = task in product, f"l1:{task}"
            else:
                keep = False
            if keep:
                sink.write(line if line.endswith("\n") else line + "\n")
                rows[group] += 1
                tokens["long" if len(record["input_ids"]) >= LONG else "short"] += \
                    len(record["input_ids"])
    return {"rule": "plan section 4 (J arms)", "seed": seed, "per_task": per_task,
            "candidates": {t: len(v) for t, v in sorted(ranked.items())},
            "rows": dict(sorted(rows.items())), "total_rows": sum(rows.values()),
            "tokens": dict(tokens), "total_tokens": sum(tokens.values()),
            "pool_sha256": file_hash(pool), "sha256": file_hash(out)}


NOUL_KINDS = ("boolean", "noul")


def j_noul(train: Path, out: Path) -> dict:
    """J1n rows (plan section 4.2, 2026-10-07): the J rows with every Noul row except product
    injection (external-document inspection) marked `kl_only`, so its loss is the base-KL term
    alone (no gold, teacher or soft-target term) and Noul judgement stays at the base."""
    if out.exists():
        raise ValueError("Outputs are immutable; choose a new path.")
    census, marked = Counter(), Counter()
    with out.open("x") as sink:
        for line in train.open():
            record = json.loads(line)
            key = f"{record.get('task')}:{record.get('kind')}"
            census[key] += 1
            if record.get("kind") in NOUL_KINDS and record.get("task") != J_INJECTION:
                if record.get("base_logits") is None:
                    raise ValueError(f"kl_only row without base_logits: {record['id']}")
                record["kl_only"] = True
                marked[key] += 1
            sink.write(json.dumps(record) + "\n")
    return {"rule": "plan section 4.2 (J1n)", "rows_by_task_kind": dict(sorted(census.items())),
            "kl_only": dict(sorted(marked.items())), "kl_only_rows": sum(marked.values()),
            "train_sha256": file_hash(train), "sha256": file_hash(out)}


def plan_tokens(inputs: dict[str, Path], seed: int = SEED, max_tokens: int | None = None) -> dict:
    """Tokens each scale would keep, rows shorter / not shorter than LONG (the rule's input)."""
    totals = {s: {"short": 0, "long": 0} for s in SCALES}
    for name, path in inputs.items():
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                part = part_of(name, record)
                n = len(record["input_ids"])
                if max_tokens and n > max_tokens:
                    continue
                side = "short" if n < LONG else "long"
                for s in SCALES:
                    if kept(part, record["id"], min(1.0, PLAN[part] * s), seed):
                        totals[s][side] += n
    return {str(s): t for s, t in totals.items()}


def choose_scale(plan: dict, short_tps: float, long_tps: float, seconds: float) -> dict:
    """The pre-registered rule: the largest scale whose estimated training time (short tokens
    at the short preflight's tokens/s plus long tokens at the long one's) fits `seconds`."""
    estimates = {s: plan[str(s)]["short"] / short_tps + plan[str(s)]["long"] / long_tps
                 for s in SCALES}
    chosen = next((s for s in SCALES if estimates[s] <= seconds), SCALES[-1])
    return {"scale": chosen, "estimated_seconds": estimates, "seconds_budget": seconds,
            "short_tokens_per_second": short_tps, "long_tokens_per_second": long_tps}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--v2", type=Path, required=True)
        p.add_argument("--v2-long", type=Path, required=True)
        p.add_argument("--corpus", type=Path, required=True, help="Gemma-compiled Flash corpus")
        p.add_argument("--l1", type=Path, required=True, help="Gemma-compiled L1 long rows")
        p.add_argument("--seed", type=int, default=SEED)
        p.add_argument("--max-tokens", type=int, help="leave out longer rows (memory fallback)")
        if name == "select":
            p.add_argument("--scale", type=float, required=True)
            p.add_argument("--out", type=Path, required=True)
    tp = sub.add_parser("tpool")
    for flag in ("--v2", "--v2-long", "--corpus", "--l1"):
        tp.add_argument(flag, type=Path, required=True)
    tp.add_argument("--max-tokens", type=int, default=32768)
    tp.add_argument("--out", type=Path, required=True)
    tt = sub.add_parser("ttokens")
    tt.add_argument("--pool", type=Path, required=True)
    ts = sub.add_parser("tselect")
    ts.add_argument("--pool", type=Path, required=True)
    ts.add_argument("--scale", type=float, required=True)
    ts.add_argument("--out", type=Path, required=True)
    js = sub.add_parser("jselect")
    js.add_argument("--pool", type=Path, required=True)
    js.add_argument("--per-task", type=int, default=J_PER_TASK)
    js.add_argument("--out", type=Path, required=True)
    jn = sub.add_parser("jnoul")
    jn.add_argument("--train", type=Path, required=True)
    jn.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("choose")
    c.add_argument("--plan", type=Path, required=True)
    c.add_argument("--short-tokens-per-second", type=float, required=True)
    c.add_argument("--long-tokens-per-second", type=float, required=True)
    c.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    if args.command == "tpool":
        print(json.dumps(t_pool({"v2": args.v2, "v2_long": args.v2_long, "corpus": args.corpus,
                                 "l1": args.l1}, args.out, args.max_tokens)))
        return
    if args.command == "ttokens":
        print(json.dumps(t_tokens(args.pool)))
        return
    if args.command == "tselect":
        print(json.dumps(t_select(args.pool, args.out, args.scale)))
        return
    if args.command == "jselect":
        print(json.dumps(j_select(args.pool, args.out, args.per_task)))
        return
    if args.command == "jnoul":
        print(json.dumps(j_noul(args.train, args.out)))
        return
    if args.command == "choose":
        plan = json.loads(args.plan.read_text())
        print(json.dumps({**choose_scale(plan, args.short_tokens_per_second,
                                         args.long_tokens_per_second, args.seconds),
                          "plan": plan}))
        return
    inputs = {"v2": args.v2, "v2_long": args.v2_long, "corpus": args.corpus, "l1": args.l1}
    if args.command == "plan":
        print(json.dumps(plan_tokens(inputs, args.seed, args.max_tokens)))
    else:
        manifest = select(inputs, args.out, args.scale, args.seed, args.max_tokens)
        args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        print(json.dumps({k: manifest[k] for k in ("scale", "rows", "tokens", "total_tokens")}))


if __name__ == "__main__":
    main()

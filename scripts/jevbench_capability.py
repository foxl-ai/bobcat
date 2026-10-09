"""JevBench public-231 scores for one harness run (Bobcat 1.2 plan, phase 1, 2026-10-05).

Reads the harness's own task files and the per-item `results.jsonl` that
`python -m jevbench.cli run` wrote, and reports three things side by side:

  harness  `jevbench.summarize.summarize` exactly as `jevbench.cli summarize` computes it
           (accuracy, Brier, top-label ECE, latency p50/p95, per family / split).
  v13      the scorer functions that ship in the harness repository at bb05a33
           (`jevbench.composite_v13.intelligence` and `.calibration`), applied to the public
           tiers: per-tier chance from the public items' option counts, Calibration from the
           hard tier's top-label ECE and the TVD to the exact gold distributions (`gold_probs`)
           of the probability items.
  v16      a reconstruction of the v1.6.0 headline method restricted to the public 231
           (METHOD-v1.5.md, the equal-type headline amendment and addendum B / scorer O1S as the
           v1.6.0 page describes them). The official `score_v16.py` is not public; this is NOT
           an official score: no sealed half, no public-vs-sealed gap penalty, no judge tier.
             Intelligence  per request type x tier: Choice 100(acc - c)/(1 - c), c = mean
                           1/options; Noul P(yes) >= 0.8 is Yes, <= 0.2 is No, between is an
                           abstention (wrong), 100(acc - 0.5)/0.5; Score 100(1 - mean nMAE /
                           mean nMAE_chance), prediction = expected level, chance = always the
                           mid-scale level (v1.5 random-level baseline when every gold of the cell
                           is mid-scale). Tier weights easy 0.1, standard 0.2, hard 0.4 (judge 0.3
                           has no public items, renormalised); each type clipped at 0; types 1/3.
                           Failed or invalid answers are wrong (Score: the largest error).
             Calibration   valid distributions only. Choice: mean of 100(1 - ECE/0.5) (top
                           label, 10 bins) and 100(1 - mean TVD) to the exact gold distribution of
                           the probability items; Noul: 100(1 - ECE/0.5) with ECE on P(yes)
                           (Brier reported); Score: mean of 100(1 - mean nRPS) and 100(1 -
                           top-label ECE/0.5). Types 1/3, tiers pooled.
             Capability    mean(Intelligence, Calibration), the v1.6.0 headline.

    python scripts/jevbench_capability.py --jevbench ../ext/jevbench \
        --results artifacts/jevbase/jb/flash/results.jsonl --out flash-scores.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TIER_FILES = {"easy": "easy", "original": "standard", "hard": "hard"}
TIER_WEIGHTS = {"easy": 0.1, "standard": 0.2, "judge": 0.3, "hard": 0.4}
TYPES = ("choice", "noul", "score")
NOUL_YES, NOUL_NO = 0.80, 0.20


def ece(pairs, bins=10):
    """(confidence, outcome in {0,1}) -> expected calibration error over equal-width bins."""
    if not pairs:
        return None
    acc = defaultdict(lambda: [0, 0.0, 0.0])
    for conf, hit in pairs:
        conf = min(max(float(conf), 0.0), 1.0)
        b = acc[min(int(conf * bins), bins - 1)]
        b[0] += 1
        b[1] += conf
        b[2] += float(hit)
    n = sum(b[0] for b in acc.values())
    return sum(b[0] / n * abs(b[2] / b[0] - b[1] / b[0]) for b in acc.values())


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


class Item:
    def __init__(self, task, tier, record):
        self.task, self.tier, self.rec = task, tier, record
        self.type = task.question["type"]
        self.labels = [str(x) for x in task.labels]
        self.gold = str(task.expected)
        self.probs = record.get("probs") if record and record.get("valid") else None

    # ---- Intelligence parts
    def choice_correct(self):
        return bool(self.rec and self.rec.get("valid") and self.rec.get("correct"))

    def noul_decided_correct(self):
        if self.probs is None:
            return False
        p = float(self.probs["yes"])
        return (p >= NOUL_YES and self.gold == "yes") or (p <= NOUL_NO and self.gold == "no")

    def noul_decided(self):
        if self.probs is None:
            return False
        return self.probs["yes"] >= NOUL_YES or self.probs["yes"] <= NOUL_NO

    def score_nmae(self):
        k, g = len(self.labels), int(self.gold)
        if self.probs is None:
            return max(g, k - 1 - g) / (k - 1)
        ev = sum(int(lab) * float(p) for lab, p in self.probs.items())
        return abs(ev - g) / (k - 1)

    def score_chance_mid(self):
        k, g = len(self.labels), int(self.gold)
        return abs((k - 1) / 2 - g) / (k - 1)

    def score_chance_uniform(self):
        k, g = len(self.labels), int(self.gold)
        return statistics.fmean(abs(level - g) for level in range(k)) / (k - 1)


def cell_cc(items, kind, score_baseline="mid"):
    """Chance-corrected competence of one type over `items` (all of that type)."""
    if not items:
        return None
    if kind == "choice":
        acc = mean(i.choice_correct() for i in items)
        chance = mean(1 / len(i.labels) for i in items)
        return 100 * (acc - chance) / (1 - chance)
    if kind == "noul":
        return 100 * (mean(i.noul_decided_correct() for i in items) - 0.5) / 0.5
    err = mean(i.score_nmae() for i in items)
    base = mean(i.score_chance_mid() for i in items) if score_baseline == "mid" else 0.0
    if not base:
        base = mean(i.score_chance_uniform() for i in items)
    return 100 * (1 - err / base)


def type_competence(items, kind, *, clip=True, score_baseline="mid"):
    per_tier = {}
    for tier in TIER_WEIGHTS:
        cell = [i for i in items if i.tier == tier and i.type == kind]
        if cell:
            per_tier[tier] = {"cc": cell_cc(cell, kind, score_baseline), "n": len(cell)}
    if not per_tier:
        return None, per_tier
    w = sum(TIER_WEIGHTS[t] for t in per_tier)
    value = sum(TIER_WEIGHTS[t] * v["cc"] for t, v in per_tier.items()) / w
    return (max(0.0, value) if clip else value), per_tier


def intelligence(items, *, clip=True, score_baseline="mid"):
    parts, cells = {}, {}
    for kind in TYPES:
        parts[kind], cells[kind] = type_competence(items, kind, clip=clip,
                                                   score_baseline=score_baseline)
    present = [v for v in parts.values() if v is not None]
    return (sum(present) / len(present) if present else None), parts, cells


def pooled_competence(items, score_baseline="mid"):
    """Category view of the v1.6 page: per type the competence cell over these items (tiers
    pooled), then the mean over the types present; unclipped."""
    vals = {}
    for kind in TYPES:
        cell = [i for i in items if i.type == kind]
        if cell:
            vals[kind] = {"cc": cell_cc(cell, kind, score_baseline), "n": len(cell)}
    return (mean(v["cc"] for v in vals.values()) if vals else None), vals


def calibration(items):
    valid = [i for i in items if i.probs is not None]
    out = {}
    ch = [i for i in valid if i.type == "choice"]
    if ch:
        top = [(max(i.probs.values()), max(i.labels, key=lambda lab: i.probs[lab]) == i.gold)
               for i in ch]
        e = ece(top)
        tv = [0.5 * sum(abs(i.probs[lab] - float(i.task.provenance["gold_probs"].get(lab, 0.0)))
                        for lab in i.labels)
              for i in ch if i.task.provenance.get("gold_probs")]
        parts = [100 * max(0.0, 1 - e / 0.5)]
        if tv:
            parts.append(100 * (1 - mean(tv)))
        out["choice"] = {"score": mean(parts), "ece": e, "mean_tvd_gold_probs": mean(tv),
                         "n": len(ch), "n_tvd": len(tv)}
    no = [i for i in valid if i.type == "noul"]
    if no:
        e = ece([(i.probs["yes"], i.gold == "yes") for i in no])
        brier = mean(2 * (i.probs["yes"] - (1.0 if i.gold == "yes" else 0.0)) ** 2 for i in no)
        out["noul"] = {"score": 100 * max(0.0, 1 - e / 0.5), "ece_p_yes": e, "brier_2class": brier,
                       "n": len(no)}
    sc = [i for i in valid if i.type == "score"]
    if sc:
        rps = []
        for i in sc:
            k, g = len(i.labels), int(i.gold)
            cdf, total = [], 0.0
            for lab in range(k - 1):
                total += float(i.probs[str(lab)])
                cdf.append(total)
            rps.append(sum((cdf[j] - (1.0 if j >= g else 0.0)) ** 2
                           for j in range(k - 1)) / (k - 1))
        e = ece([(max(i.probs.values()), max(i.labels, key=lambda lab: i.probs[lab]) == i.gold)
                 for i in sc])
        out["score"] = {"score": mean([100 * (1 - mean(rps)), 100 * max(0.0, 1 - e / 0.5)]),
                        "mean_nrps": mean(rps), "ece_top": e, "n": len(sc)}
    present = [v["score"] for v in out.values()]
    return (mean(present) if present else None), out


def v13_scores(items, composite_v13, metrics_mod):
    """The harness repo's v1.3 scorer functions over the public tiers."""
    tiers, counts = {}, defaultdict(lambda: defaultdict(int))
    for tier in ("easy", "standard", "hard"):
        cell = [i for i in items if i.tier == tier]
        tiers[tier] = mean(bool(i.rec and i.rec.get("correct")) for i in cell)
        for i in cell:
            counts[tier][len(i.labels)] += 1
    chances = {t: composite_v13.chance_from_option_counts(dict(c)) for t, c in counts.items()}
    intel = composite_v13.intelligence(tiers, chances)
    hard = [i for i in items if i.tier == "hard" and i.probs is not None]
    pairs = [(max(i.probs.values()), max(i.labels, key=lambda lab: i.probs[lab]) == i.gold)
             for i in hard]
    ece_hard = metrics_mod.ece_top_label(pairs)["ece"] if pairs else None
    tv = [composite_v13.tvd(i.probs, i.task.provenance["gold_probs"], i.labels)
          for i in items if i.probs is not None and i.task.provenance.get("gold_probs")]
    cal = composite_v13.calibration(ece_hard, mean(tv))
    return {"intelligence": intel, "calibration": cal,
            "capability_mean": (intel + cal) / 2 if None not in (intel, cal) else None,
            "tier_accuracy": tiers, "tier_chance": chances, "hard_ece": ece_hard,
            "mean_tvd_probability_items": mean(tv), "n_tvd": len(tv),
            "note": "judge tier has no public items; composite_v13 renormalises the tier weights"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jevbench", type=Path, required=True, help="harness checkout")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.jevbench.resolve()))
    from jevbench import composite_v13
    from jevbench import metrics as metrics_mod
    from jevbench.summarize import summarize
    from jevbench.tasks import load_jsonl

    tasks, tier_of = [], {}
    for name, tier in TIER_FILES.items():
        for t in load_jsonl(str(args.jevbench / "datasets/public" / f"{name}.jsonl")):
            tasks.append(t)
            tier_of[t.id] = tier
    records = [json.loads(line) for line in args.results.open() if line.strip()]
    by_id = {r["task_id"]: r for r in records}
    items = [Item(t, tier_of[t.id], by_id.get(t.id)) for t in tasks]

    harness = summarize(tasks, records, None)
    intel, parts, cells = intelligence(items)
    intel_unclipped, _, _ = intelligence(items, clip=False)
    intel_v15score, parts_v15, _ = intelligence(items, score_baseline="uniform")
    cal, cal_parts = calibration(items)
    per_tier = {}
    for tier in ("easy", "standard", "hard"):
        sub = [i for i in items if i.tier == tier]
        cc, by_type = pooled_competence(sub)
        per_tier[tier] = {"competence": cc, "by_type": by_type, "n": len(sub),
                          "accuracy": mean(bool(i.rec and i.rec.get("correct")) for i in sub)}
    per_family = {}
    for fam in sorted({i.task.family for i in items}):
        sub = [i for i in items if i.task.family == fam]
        cc, by_type = pooled_competence(sub)
        per_family[fam] = {"competence": cc, "by_type": by_type, "n": len(sub),
                           "accuracy_harness": harness["per_family"][fam]["accuracy"],
                           "n_failed": sum(1 for i in sub if not (i.rec and i.rec.get("ok")))}
    noul = [i for i in items if i.type == "noul"]
    failures = [{"task_id": r["task_id"], "family": r["family"],
                 "status_code": r.get("status_code"),
                 "error": (r.get("error") or "")[:300], "schema_error": r.get("schema_error")}
                for r in records if not r.get("ok") or not r.get("valid")]
    lat = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    out = {
        "label": args.label or args.results.parent.name,
        "items": len(tasks), "records": len(records),
        "v16_public_reconstruction": {
            "intelligence": intel, "calibration": cal,
            "capability": (intel + cal) / 2 if None not in (intel, cal) else None,
            "intelligence_by_type": parts, "intelligence_cells": cells,
            "calibration_by_type": cal_parts,
            "sensitivity": {"intelligence_unclipped": intel_unclipped,
                            "intelligence_score_uniform_baseline_v15": intel_v15score,
                            "by_type_score_uniform_baseline_v15": parts_v15},
            "per_tier": per_tier, "per_family": per_family,
            "noul_decisiveness": {"n": len(noul),
                                  "decided_share": mean(i.noul_decided() for i in noul),
                                  "accuracy_when_decided": mean(
                                      i.noul_decided_correct() for i in noul if i.noul_decided()),
                                  "argmax_accuracy": mean(i.choice_correct() for i in noul)},
            "not_official": "public 231 only; no sealed half, no gap penalty, no judge tier; "
                            "official score_v16.py is not public",
        },
        "v13_harness_scorer": v13_scores(items, composite_v13, metrics_mod),
        "harness_summary": harness,
        "latency_raw_s": {"p50": metrics_mod.percentile(lat, 0.5),
                          "p95": metrics_mod.percentile(lat, 0.95),
                          "max": max(lat) if lat else None, "n": len(lat)},
        "failures": failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    v = out["v16_public_reconstruction"]
    print(json.dumps({"label": out["label"], "I": round(v["intelligence"], 1),
                      "C": round(v["calibration"], 1), "Capability": round(v["capability"], 1),
                      "acc": round(harness["accuracy"], 4), "failed": len(failures),
                      "p50": out["latency_raw_s"]["p50"], "p95": out["latency_raw_s"]["p95"]}))


if __name__ == "__main__":
    main()

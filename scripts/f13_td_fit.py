"""Per-type temperatures of a 31B Bobcat 1.2 arm on the typed-decisions test (step 2, 2026-10-08).

LocalLLaMA/typed-decisions (Apache-2.0, never trained on). The arm is served at one known
temperature per type (T=1 for the F1' arms); logits are recovered from the reply's
probabilities (z = T_served * log p). Even IDs fit, odd IDs score:
  choice, score  the T with the lowest even-ID NLL (grid 0.2 .. 20, log-spaced);
  noul           among grid values whose even-ID abstain rate (0.2 < P(yes) < 0.8) is <= 5%,
                 the one with the lowest even-ID NLL (plan step 2).
Reported per type on odd IDs, at the served and the fitted T: ECE (top-label, 10 bins; Noul:
P(yes) against the outcome), NLL, and for Noul the abstain rate and accuracy when decided.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pyarrow.parquet as pq

GRID = np.exp(np.linspace(math.log(0.2), math.log(20.0), 300))
ABSTAIN_MAX = 0.05


def load(parquet: str, replies: str, served: dict) -> dict:
    gold = {r["id"]: json.loads(r["gold"]) for r in pq.read_table(parquet).to_pylist()}
    items = {"choice": [], "noul": [], "score": []}
    for line in open(replies):
        reply = json.loads(line)
        g = gold.get(reply["id"])
        answers = (reply.get("reply") or {}).get("answers") or {}
        if not g:
            continue
        index = int(reply["id"].rsplit("_", 1)[-1])
        for qid, answer in answers.items():
            gq, kind = g.get(qid), answer.get("type")
            if not gq or kind not in items:
                continue
            if kind == "noul":
                p = min(max(answer["noul"], 1e-300), 1 - 1e-16)
                z = np.array([served["noul"] * math.log(p / (1 - p))])
                y = 1 if str(gq.get("label")).lower() in ("true", "yes", "1") else 0
            else:
                keys = list(answer["probabilities"])
                p = np.clip(np.array([answer["probabilities"][k] for k in keys]), 1e-300, 1)
                z, y = served[kind] * np.log(p), keys.index(str(gq.get("label")))
            items[kind].append((index, z, y))
    return items


def probs(z, t, kind):
    if kind == "noul":
        return 1 / (1 + np.exp(-z[0] / t))
    e = np.exp((z - z.max()) / t)
    return e / e.sum()


def nll(rows, t, kind):
    total = 0.0
    for _, z, y in rows:
        p = probs(z, t, kind)
        q = (p if y == 1 else 1 - p) if kind == "noul" else p[y]
        total -= math.log(max(q, 1e-300))
    return total / len(rows)


def ece(rows, t, kind, bins=10):
    conf, corr = [], []
    for _, z, y in rows:
        p = probs(z, t, kind)
        if kind == "noul":
            conf.append(p)
            corr.append(y)
        else:
            conf.append(p.max())
            corr.append(int(p.argmax() == y))
    conf, corr = np.array(conf), np.array(corr)
    total = 0.0
    for b in range(bins):
        m = (conf >= b / bins) & ((conf < (b + 1) / bins) | (b == bins - 1))
        if m.any():
            total += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(total)


def noul_decisions(rows, t):
    p = np.array([probs(z, t, "noul") for _, z, _ in rows])
    y = np.array([y for _, _, y in rows])
    decided = (p >= 0.8) | (p <= 0.2)
    acc = float(((p[decided] >= 0.5) == y[decided]).mean()) if decided.any() else None
    return float(1 - decided.mean()), acc


def fit(items: dict, served: dict) -> dict:
    out = {}
    for kind, rows in items.items():
        even = [r for r in rows if r[0] % 2 == 0]
        odd = [r for r in rows if r[0] % 2 == 1]
        if kind == "noul":
            ok = [t for t in GRID if noul_decisions(even, t)[0] <= ABSTAIN_MAX]
            fitted = min(ok or GRID, key=lambda t: nll(even, t, kind))
        else:
            fitted = min(GRID, key=lambda t: nll(even, t, kind))
        entry = {"n": len(rows), "n_even": len(even), "n_odd": len(odd),
                 "fitted_t": float(fitted), "served_t": served[kind]}
        for name, t in (("served", served[kind]), ("fitted", fitted)):
            entry[name] = {"t": float(t), "odd_ece": ece(odd, t, kind),
                           "odd_nll": nll(odd, t, kind)}
            if kind == "noul":
                abstain, acc = noul_decisions(odd, t)
                entry[name].update({"odd_abstain": abstain, "odd_accuracy_when_decided": acc})
            else:
                entry[name]["odd_accuracy"] = float(np.mean(
                    [int(probs(z, t, kind).argmax() == y) for _, z, y in odd]))
        out[kind] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", required=True, help="typed-decisions all/test parquet")
    parser.add_argument("--replies", required=True, help="scripts/ub_bench.py run output")
    parser.add_argument("--served", default="choice=1,noul=1,score=1")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    served = {k: float(v) for k, v in (part.split("=") for part in args.served.split(","))}
    result = {"label": args.label, "rule": __doc__.split("\n\n")[1].strip(),
              "types": fit(load(args.test, args.replies, served), served)}
    result["temperatures"] = {k: v["fitted_t"] for k, v in result["types"].items()}
    with open(args.out, "w") as sink:
        json.dump(result, sink, indent=1)
    print(json.dumps({"label": args.label, "temperatures": result["temperatures"]}))


if __name__ == "__main__":
    main()

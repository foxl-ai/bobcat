"""Overlap audit for decision curriculum v2 (Bobcat 1.2, 2026-10-05).

Every candidate row (state strings, instructions, candidate names and descriptions; padding
passages included) is compared with:
  jevbench   JevBench public 231 (state + instructions + criteria): normalized exact strings
             (>= 5 tokens) and word 8-gram containment. Any shared 8-gram drops the row.
  eval       evaluation v2 dev / calibration / final and the sealed finals 2-3: the rows'
             text keys plus the text key of every string (>= 16 chars) in their requests.
  typesafe   the TypeSafe workflow cases (JS case files and the request set) and the SemIf
             request sets: exact strings and 8-grams, as for JevBench.
Normalization: NFKC, casefold, tokens = runs of letters/digits, with every Han / kana
character its own token (Hangul words stay words). Gram hashes are 64-bit BLAKE2b.
The audit never prints reference text; it reports counts only.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from bobcat.product_eval import text_key

N = 8
TOKEN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]|[^\W_]+")
JS_STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'|`((?:[^`\\]|\\.)*)`', re.S)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def gram_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def grams(toks: list[str], n: int = N) -> set[int]:
    return {gram_hash(" ".join(toks[i:i + n])) for i in range(len(toks) - n + 1)}


def strings_of(value, out: list | None = None) -> list[str]:
    """Every string value, recursing into JSON-encoded strings."""
    out = [] if out is None else out
    if isinstance(value, str):
        out.append(value)
        stripped = value.strip()
        if stripped[:1] in "{[" and len(stripped) > 2:
            try:
                strings_of(json.loads(stripped), out)
            except json.JSONDecodeError:
                pass
    elif isinstance(value, dict):
        for item in value.values():
            strings_of(item, out)
    elif isinstance(value, list):
        for item in value:
            strings_of(item, out)
    return out


def request_strings(request: dict) -> list[str]:
    found = strings_of(request.get("state"))
    for question in (request.get("questions") or {}).values():
        if isinstance(question.get("instructions"), (str, dict, list)):
            strings_of(question["instructions"], found)
        criteria = question.get("criteria")
        if isinstance(criteria, dict):
            found += list(criteria)
            strings_of(list(criteria.values()), found)
        elif isinstance(criteria, list):
            strings_of(criteria, found)
    return found


def jev_strings(item: dict) -> list[str]:
    q = item.get("question") or {}
    found = strings_of(item.get("state"))
    strings_of(q.get("instructions"), found)
    criteria = q.get("criteria")
    strings_of(list(criteria.values()) if isinstance(criteria, dict) else criteria, found)
    return found


def js_strings(text: str) -> list[str]:
    found = []
    for match in JS_STRING.finditer(text):
        value = next(g for g in match.groups() if g is not None)
        found.append(value.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'"))
    return found


class Reference:
    def __init__(self):
        self.jev_grams: set[int] = set()
        self.jev_exact: set[str] = set()
        self.jev_items: dict[str, set[int]] = {}
        self.eval_keys: set[str] = set()
        self.ts_grams: set[int] = set()
        self.ts_exact: set[str] = set()
        self.files: dict[str, dict] = {}

    @staticmethod
    def _exact(texts) -> set[str]:
        out = set()
        for text in texts:
            toks = tokens(text)
            if len(toks) >= 5:
                out.add(" ".join(toks))
        return out

    def add_jevbench(self, paths: list[Path]) -> None:
        for path in paths:
            count = 0
            for line in path.open():
                if not line.strip():
                    continue
                item = json.loads(line)
                texts = jev_strings(item)
                item_grams = set()
                for text in texts:
                    item_grams |= grams(tokens(text))
                self.jev_items[str(item.get("id"))] = item_grams
                self.jev_grams |= item_grams
                self.jev_exact |= self._exact(texts)
                count += 1
            self.files[f"jevbench:{path.name}"] = {"items": count, "sha256": sha256(path)}

    def add_eval(self, paths: list[Path]) -> None:
        for path in paths:
            count = 0
            for line in path.open():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.eval_keys.update(k for k in row.get("text_keys", []) if k.startswith("text:"))
                for text in request_strings(row.get("request") or {}):
                    if len(text) >= 16:
                        self.eval_keys.add(text_key(text))
                count += 1
            self.files[f"eval:{path.parent.name}/{path.name}"] = {"rows": count,
                                                                  "sha256": sha256(path)}

    def add_typesafe(self, paths: list[Path]) -> None:
        for path in paths:
            if path.suffix == ".js":
                texts = js_strings(path.read_text())
            else:
                texts = []
                for line in path.open():
                    if line.strip():
                        record = json.loads(line)
                        texts += request_strings(record.get("request", record)) \
                            if isinstance(record, dict) else strings_of(record)
            for text in texts:
                self.ts_grams |= grams(tokens(text))
            self.ts_exact |= self._exact(texts)
            self.files[f"typesafe:{path.name}"] = {"strings": len(texts), "sha256": sha256(path)}

    def summary(self) -> dict:
        return {"jevbench_items": len(self.jev_items), "jevbench_8grams": len(self.jev_grams),
                "jevbench_exact_strings": len(self.jev_exact), "eval_text_keys": len(self.eval_keys),
                "typesafe_8grams": len(self.ts_grams), "typesafe_exact_strings": len(self.ts_exact),
                "files": self.files}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_row(row: dict, ref: Reference) -> dict:
    texts = request_strings(row["request"])
    keys = {text_key(t) for t in texts if len(t) >= 16} | \
        {k for k in row.get("text_keys", []) if k.startswith("text:")}
    row_grams: set[int] = set()
    exact = set()
    for text in texts:
        toks = tokens(text)
        row_grams |= grams(toks)
        if len(toks) >= 5:
            exact.add(" ".join(toks))
    jev_shared = row_grams & ref.jev_grams
    result = {
        "eval_keys": len(keys & ref.eval_keys),
        "jev_exact": len(exact & ref.jev_exact),
        "jev_8grams": len(jev_shared),
        "jev_containment": len(jev_shared) / len(row_grams) if row_grams else 0.0,
        "ts_exact": len(exact & ref.ts_exact),
        "ts_8grams": len(row_grams & ref.ts_grams),
        "grams": len(row_grams),
    }
    if jev_shared:
        result["jev_item_cover_max"] = max(
            (len(jev_shared & g) / len(g) for g in ref.jev_items.values() if g), default=0.0)
    result["drop"] = any(result[k] for k in ("eval_keys", "jev_exact", "jev_8grams", "ts_exact",
                                             "ts_8grams"))
    return result


_REF: Reference | None = None


def _work(line: str):
    row = json.loads(line)
    result = audit_row(row, _REF)
    return row["id"], row.get("split"), row.get("family"), row.get("mixture_source"), \
        bool(row.get("long")), result


def audit_files(paths: list[Path], ref: Reference, workers: int = 8):
    """Yields (id, split, family, source, long, result) for every row of the files."""
    import multiprocessing as mp

    global _REF
    _REF = ref
    context = mp.get_context("fork")
    with context.Pool(workers) as pool:
        for path in paths:
            with path.open() as stream:
                yield from pool.imap(_work, stream, chunksize=32)


def tally(results) -> tuple[dict, set[str]]:
    totals, dropped_ids = Counter(), set()
    by_cell = Counter()
    worst = {"jev_containment": 0.0, "jev_item_cover_max": 0.0}
    for row_id, split, family, source, long, res in results:
        cell = f"{split}|{family}|{source}|{'long' if long else 'short'}"
        totals["rows"] += 1
        by_cell[cell + "|rows"] += 1
        for key in ("eval_keys", "jev_exact", "jev_8grams", "ts_exact", "ts_8grams"):
            if res[key]:
                totals[f"rows_with_{key}"] += 1
                by_cell[f"{cell}|{key}"] += 1
        worst["jev_containment"] = max(worst["jev_containment"], res["jev_containment"])
        worst["jev_item_cover_max"] = max(worst["jev_item_cover_max"],
                                          res.get("jev_item_cover_max", 0.0))
        if res["drop"]:
            totals["dropped"] += 1
            dropped_ids.add(row_id)
    return {"totals": dict(totals), "by_cell": dict(sorted(by_cell.items())),
            "worst": worst}, dropped_ids

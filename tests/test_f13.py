"""Bobcat 1.2 (31B) F1' rows and loss options (plan step 2, 2026-10-08)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from bobcat import f13_data


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_water_fill_gives_small_tasks_everything_and_splits_the_rest():
    quota = f13_data.water_fill({"a": 5, "b": 100, "c": 100}, 105)
    assert quota == {"a": 5, "b": 50, "c": 50}
    assert sum(f13_data.water_fill({"a": 3, "b": 4}, 100).values()) == 7


def test_pairs_tags_inject_rows_and_renames_clean_sources(tmp_path):
    def inj(rid, task, source):
        return {"id": rid, "task": task, "derived": {"kind": "inject", "from": source}}

    inject = _write(tmp_path / "inject.jsonl", [inj("inject:1:s1", "product_search", "s1"),
                                                inj("inject:2:s1", "product_search", "s1"),
                                                inj("inject:3:s2", "product_routing", "s2")])
    mixture = _write(tmp_path / "mix.jsonl", [{"id": "s0", "task": "x"},
                                              {"id": "s1", "task": "product_search"},
                                              {"id": "s2", "task": "product_routing"}])
    out = tmp_path / "raw.jsonl"
    report = f13_data.pairs(inject, mixture, out)
    rows = [json.loads(line) for line in out.open()]
    assert report["rows"] == {"i_inject": 3, "i_clean": 2}
    clean = [r for r in rows if r["f13_part"] == "i_clean"]
    assert {r["id"] for r in clean} == {"f13clean:s1", "f13clean:s2"}
    assert all(r["f13_source_id"] == r["id"].removeprefix("f13clean:") for r in clean)
    with pytest.raises(ValueError):
        f13_data.pairs(inject, mixture, out)            # outputs are immutable


def test_select_marks_i_rows_balances_ii_caps_iii_and_skips_clean_sources(tmp_path):
    pool = []
    for task, n in (("nli", 30), ("intent", 5), ("product_routing", 20), ("product_search", 3)):
        for k in range(n):
            pool.append({"id": f"{task}:{k}", "task": task, "arms12_part": "corpus",
                         "input_ids": [1, 2]})
    pool.append({"id": "product_routing:0~aug", "task": "product_routing", "arms12_part": "mixture",
                 "input_ids": [1]})
    pool += [{"id": "l1:p", "task": "product_search", "arms12_part": "l1", "input_ids": [1] * 3},
             {"id": "l1:q", "task": "nli", "arms12_part": "l1", "input_ids": [1]},
             {"id": "v2:1", "task": "temporal", "arms12_part": "v2", "input_ids": [1]}]
    pool_path = _write(tmp_path / "pool.jsonl", pool)
    irows = _write(tmp_path / "i.jsonl", [
        {"id": "inject:9:product_routing:1", "task": "product_routing", "f13_part": "i_inject",
         "input_ids": [1]},
        {"id": "f13clean:product_routing:1~aug", "task": "product_routing", "f13_part": "i_clean",
         "input_ids": [1]}])
    out = tmp_path / "sel.jsonl"
    report = f13_data.select(pool_path, irows, out, total=20, cap=10)
    rows = [json.loads(line) for line in out.open()]
    ids = {r["id"] for r in rows}
    assert report["rows_by_part"] == {"i": 2, "ii": 20, "iii": 13, "iii_l1": 1}
    assert report["ii_quota"] == {"intent": 5, "nli": 15}
    marked = [r for r in rows if r.get("f13_part", "").startswith("i_")]
    assert all(r["no_base_kl"] and r["loss_weight"] == 2.0 for r in marked)
    assert not any(r.get("no_base_kl") for r in rows
                   if r["f13_part"] in ("ii", "iii", "iii_l1"))
    assert "product_routing:1" not in ids                 # a clean source of (i) stays out of (iii)
    assert "v2:1" not in ids and "l1:q" not in ids and "l1:p" in ids
    tool = _write(tmp_path / "tool.jsonl", [{"id": "t", "task": "product_tool_call",
                                             "arms12_part": "corpus", "input_ids": [1]}])
    with pytest.raises(ValueError):
        f13_data.select(tool, irows, tmp_path / "t.jsonl")


def test_loss_weight_scales_and_no_base_kl_drops_the_kl_term():
    torch = pytest.importorskip("torch")
    from bobcat import arms12_train as at

    args = SimpleNamespace(kd_weight=1.0, gold_weight=0.5, teacher_temperature=1.0)
    z = torch.tensor([2.0, 0.0, -1.0])
    base = [0.0, 1.0, 0.0]
    at._OPTIONS.update(base_kl_weight=0.5, rps_weight=0.0, gold_only_weight=1.0)
    try:
        row = {"id": "r", "supervision": "hard_label", "target": 1, "base_logits": base}
        with_kl, count_kl = at.row_loss(torch, z, row, None, args)
        no_kl, count_no = at.row_loss(torch, z, {**row, "no_base_kl": True}, None, args)
        gold = float(-torch.log_softmax(z, dim=-1)[1])
        assert count_kl == 2 and count_no == 1
        assert math.isclose(float(no_kl), gold, rel_tol=1e-6) and float(with_kl) > gold
        heavy = {**row, "no_base_kl": True, "loss_weight": 2.0}
        weighted, _ = at.row_loss(torch, z, heavy, None, args)
        assert math.isclose(float(weighted), 2 * gold, rel_tol=1e-6)
    finally:
        at._OPTIONS.update(base_kl_weight=0.0)

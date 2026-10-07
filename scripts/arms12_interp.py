"""Merge arms of the Bobcat 1.2 phase 4 (amendment 6, 2026-10-06): W = a W_A + (1 - a) W_B.

Both inputs are merged BF16 checkpoints of the same base (bobcat.student_merge output: base +
LoRA delta), so a W_A + (1 - a) W_B = W0 + a dA + (1 - a) dB exactly. Each tensor is combined in
float32 and stored in its BF16 dtype; tensors equal in both inputs (the weights no adapter
touched) are copied unchanged. Config, tokenizer and template files come from input A.

    python scripts/arms12_interp.py --a merged-T26 --b merged-flash11 --alpha 0.7 \
        --out merged-M26-0.7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Output exists; choose a new folder.")
    tmp = args.out.with_name(args.out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shards_a = sorted(args.a.glob("*.safetensors"))
    where_b = {}                                  # B may be sharded differently (a base download)
    for shard in sorted(args.b.glob("*.safetensors")):
        with safe_open(shard, "pt") as fb:
            for name in fb.keys():
                where_b[name] = shard
    names_a = set()
    changed = same = 0
    for shard in shards_a:
        out = {}
        with safe_open(shard, "pt") as fa:
            names_a |= set(fa.keys())
            for name in fa.keys():
                if name not in where_b:
                    raise SystemExit(f"{name}: missing in B")
                ta = fa.get_tensor(name)
                with safe_open(where_b[name], "pt") as fb:
                    tb = fb.get_tensor(name)
                if ta.shape != tb.shape or ta.dtype != tb.dtype:
                    raise SystemExit(f"{name}: shape or dtype differs")
                if torch.equal(ta, tb):
                    out[name] = ta
                    same += 1
                else:
                    mixed = args.alpha * ta.float() + (1 - args.alpha) * tb.float()
                    out[name] = mixed.to(ta.dtype)
                    changed += 1
            metadata = fa.metadata()
        save_file(out, tmp / shard.name, metadata=metadata)
    if names_a != set(where_b):
        raise SystemExit(f"tensor names differ: {len(names_a ^ set(where_b))}")
    for f in args.a.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name != "bobcat-merge.json":
            shutil.copy2(f, tmp / f.name)
    receipt = {"schema": "bobcat-arms12-interp-v1", "a": str(args.a), "b": str(args.b),
               "alpha": args.alpha, "rule": "a * W_a + (1 - a) * W_b, float32, stored BF16",
               "tensors_combined": changed, "tensors_equal_copied": same,
               "a_merge": json.loads((args.a / "bobcat-merge.json").read_text())
               if (args.a / "bobcat-merge.json").exists() else None,
               "b_merge": json.loads((args.b / "bobcat-merge.json").read_text())
               if (args.b / "bobcat-merge.json").exists() else None,
               "shards": {p.name: sha256(p) for p in sorted(tmp.glob("*.safetensors"))}}
    (tmp / "bobcat-merge.json").write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.rename(args.out)
    print(json.dumps({k: receipt[k] for k in ("alpha", "tensors_combined",
                                              "tensors_equal_copied")}))


if __name__ == "__main__":
    main()

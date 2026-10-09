"""bobcat.flash_train with rank-aligned length buckets (Flash 1.2, amendment 3).

flash_train gives every rank its own rows and micro-batches, so with long rows (up to 30K
tokens) in the mix most optimizer steps wait for whichever rank drew a long micro-batch (the
Gemma R1 arms ran 20-30 s per step on B300, most of it waiting). This wrapper keeps the same
rows, losses, optimizer, schedule, checkpoints and evaluation, and changes only which of a
rank's micro-batches run at which step during training:

  1. each rank builds its micro-batches exactly as flash_train does (same budget, windows,
     seed and epoch);
  2. batches are put in length buckets by their longest row (BUCKETS token bounds);
  3. all ranks agree (all_reduce MIN) on how many batches of each bucket every rank runs;
  4. one seeded shuffle, shared by all ranks, orders the bucket labels, and each rank fills a
     label with its next batch of that bucket (the rank's own batches are also shuffled).
So at every step all ranks run batches of the same length class, and the order stays random.
Batches beyond a bucket's minimum are dropped (flash_train already drops each rank's batches
beyond the minimum count); the number dropped is logged. Evaluation is unchanged.
"""

from __future__ import annotations

import random

from bobcat import flash_train as ft

BUCKETS = (1024, 2048, 4096, 8192, 16384)   # upper bounds; longer rows form the last bucket
_ORIGINAL = ft.micro_batches
_STATE = {"active": False, "dropped": []}


def bucket_of(length: int) -> int:
    for index, bound in enumerate(BUCKETS):
        if length <= bound:
            return index
    return len(BUCKETS)


def aligned_order(batches: list[list[int]], lengths: list[int], minimum: list[int],
                  seed: int, epoch: int) -> tuple[list[list[int]], int]:
    """The rank's batches in the shared bucket order; `minimum[b]` batches per bucket."""
    by_bucket = [[] for _ in range(len(BUCKETS) + 1)]
    for batch in batches:
        by_bucket[bucket_of(max(lengths[i] for i in batch))].append(batch)
    labels = [b for b, n in enumerate(minimum) for _ in range(n)]
    random.Random(seed * 131 + epoch).shuffle(labels)      # identical on every rank
    cursor = [0] * len(by_bucket)
    ordered = []
    for label in labels:
        ordered.append(by_bucket[label][cursor[label]])
        cursor[label] += 1
    return ordered, len(batches) - len(ordered)


def micro_batches(rows, budget, max_rows, seed, epoch):
    batches = _ORIGINAL(rows, budget, max_rows, seed, epoch)
    if not _STATE["active"]:
        return batches
    import torch
    import torch.distributed as dist

    lengths = [len(r["input_ids"]) for r in rows]
    counts = [0] * (len(BUCKETS) + 1)
    for batch in batches:
        counts[bucket_of(max(lengths[i] for i in batch))] += 1
    if dist.is_available() and dist.is_initialized():
        tensor = torch.tensor(counts, device="cuda")
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        counts = [int(x) for x in tensor.tolist()]
    ordered, dropped = aligned_order(batches, lengths, counts, seed, epoch)
    _STATE["dropped"].append({"epoch": epoch, "batches": len(batches), "dropped": dropped,
                              "per_bucket": counts})
    return ordered


def fit(args, student, dist, world, rank, device, torch):
    _STATE["active"] = True
    try:
        return _FIT(args, student, dist, world, rank, device, torch)
    finally:
        _STATE["active"] = False
        if rank == 0:
            import json

            (args.out / "alignment.json").write_text(json.dumps(
                {"buckets": BUCKETS, "plans": _STATE["dropped"]}, indent=1) + "\n")


_FIT = ft.fit


def main():
    ft.micro_batches = micro_batches
    ft.fit = fit
    ft.main()


if __name__ == "__main__":
    main()

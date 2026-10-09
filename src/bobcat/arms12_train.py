"""Bobcat 1.2 arms A26 / A31: bobcat.flash12_train with exact soft targets (2026-10-05).

Phase 4 of the Bobcat 1.2 plan (pre-registered before any arm ran). Same rows-to-loss path as
Flash 1.1/1.2
(`bobcat.flash_train`, rank-aligned length buckets of `bobcat.flash12_train`); three changes,
all in the per-question loss and the bucket bounds:

  soft target  a compiled row with `soft_target` (decision curriculum v2 probability items:
               the exact distribution, computed by code) trains cross-entropy against that
               distribution, -sum_i p_i log q_i, a proper score, instead of a hard label;
  gold only    a row with gold but no teacher distribution (decision curriculum v2) weighs its
               gold term by --gold-only-weight (1.0); rows with a teacher keep
               kd_weight * KD + gold_weight * gold (the Flash recipe, 1.0 / 0.5);
  buckets      bounds up to 64K tokens (flash12_train stopped at 16K);
  finite       a non-finite gradient norm stops the run loudly (FloatingPointError) instead of
               letting the optimizer apply it (a 94K-token row gave NaN on 2026-10-05).
R recipe (plan section 3.3, amendment 3), off unless set:
  rps          --rps-weight w adds w x the ordinal ranked probability score (sum over the K-1
               cumulative splits of (CDF_q - CDF_gold)^2, / (K-1)) for Score rows with a gold
               level, beside their cross-entropy;
  base KL      --base-kl-weight b adds b x KL(p_base || q) on every row that carries
               `base_logits` (the frozen base's candidate logits on the same prompt, T = 1;
               bobcat.arms12_rdata attach-base), against drift from the base.
  kl only      a row marked `kl_only` (J1n, plan 4.2: Noul rows other than product injection)
               trains on b x KL(p_base || q) alone, with no gold, teacher or soft-target term.
F1' (the 31B Bobcat 1.2 recipe, 2026-10-08), per row, off unless the row carries them:
  no_base_kl   the base-KL term is skipped even when the row has `base_logits` (the injection
               rows of Bobcat 1.1 and their clean pairs);
  loss_weight  every term of the row is multiplied by this weight (2.0 on those rows).
Everything else (readout, optimizer, schedule, checkpoints, evaluation) is flash_train's.
"""

from __future__ import annotations

import argparse
import sys

from bobcat import flash12_train as f12
from bobcat import flash_train as ft

BUCKETS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
_OPTIONS = {"gold_only_weight": 1.0, "rps_weight": 0.0, "base_kl_weight": 0.0}


def row_loss(torch, logits, row, teacher_logits, args):
    """Loss terms for one question (see the module docstring)."""
    if row.get("kl_only"):
        # J1n (plan 4.2): a Noul row whose loss is the base-KL term alone
        base = row.get("base_logits")
        if base is None or len(base) != logits.shape[0]:
            raise ValueError(f"kl_only row without matching base_logits: {row['id']}")
        log_q = torch.log_softmax(logits, dim=-1)
        log_p = torch.log_softmax(torch.as_tensor(base, device=logits.device,
                                                  dtype=torch.float32), dim=-1)
        return _OPTIONS["base_kl_weight"] * (log_p.exp() * (log_p - log_q)).sum(), 1
    terms, count = core_loss(torch, logits, row, teacher_logits, args)
    log_q = None
    if _OPTIONS["rps_weight"] > 0 and row.get("kind") == "ordinal" \
            and row.get("supervision") == "hard_label" and row.get("target") is not None:
        log_q = torch.log_softmax(logits, dim=-1)
        k = logits.shape[0]
        if k > 1:
            cdf = torch.cumsum(log_q.exp(), dim=0)[:-1]
            gold = (torch.arange(k - 1, device=logits.device) >= row["target"]).float()
            terms = terms + _OPTIONS["rps_weight"] * ((cdf - gold) ** 2).sum() / (k - 1)
            count += 1
    base = row.get("base_logits")
    if _OPTIONS["base_kl_weight"] > 0 and base is not None and len(base) == logits.shape[0] \
            and not row.get("no_base_kl"):
        log_q = torch.log_softmax(logits, dim=-1) if log_q is None else log_q
        log_p = torch.log_softmax(torch.as_tensor(base, device=logits.device,
                                                  dtype=torch.float32), dim=-1)
        terms = terms + _OPTIONS["base_kl_weight"] * (log_p.exp() * (log_p - log_q)).sum()
        count += 1
    weight = row.get("loss_weight")
    if weight is not None:
        terms = terms * float(weight)
    return terms, count


def core_loss(torch, logits, row, teacher_logits, args):
    soft = row.get("soft_target")
    has_teacher = (teacher_logits is not None and args.kd_weight > 0
                   and len(teacher_logits) == logits.shape[0])
    if soft is not None and not has_teacher:
        if len(soft) != logits.shape[0]:
            raise ValueError(f"soft target length differs for {row['id']}")
        log_q = torch.log_softmax(logits, dim=-1)
        p = torch.as_tensor(soft, device=logits.device, dtype=torch.float32)
        return _OPTIONS["gold_only_weight"] * -(p * log_q).sum(), 1
    if has_teacher:
        return ft_row_loss(torch, logits, row, teacher_logits, args)
    weight = args.gold_weight
    args.gold_weight = _OPTIONS["gold_only_weight"]
    try:
        return ft_row_loss(torch, logits, row, None, args)
    finally:
        args.gold_weight = weight


ft_row_loss = ft.row_loss


def guard_finite(torch) -> None:
    """clip_grad_norm_ that raises on a non-finite norm (all ranks see the same reduced norm)."""
    original = torch.nn.utils.clip_grad_norm_

    def guarded(parameters, max_norm, *args, **kwargs):
        norm = original(parameters, max_norm, *args, **kwargs)
        if not torch.isfinite(torch.as_tensor(norm)).item():
            raise FloatingPointError(f"non-finite gradient norm {float(norm)}")
        return norm

    torch.nn.utils.clip_grad_norm_ = guarded


def attention_override() -> None:
    """ARMS12_ATTN (e.g. flex_attention) as the HF attention implementation of the student."""
    import os

    impl = os.environ.get("ARMS12_ATTN")
    if not impl:
        return
    import transformers

    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name)
        original = cls.from_pretrained.__func__

        def loader(klass, *args, _original=original, **kwargs):
            kwargs.setdefault("attn_implementation", impl)
            return _original(klass, *args, **kwargs)

        cls.from_pretrained = classmethod(loader)


def main():
    import torch

    guard_finite(torch)
    attention_override()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gold-only-weight", type=float, default=1.0)
    parser.add_argument("--rps-weight", type=float, default=0.0)
    parser.add_argument("--base-kl-weight", type=float, default=0.0)
    known, rest = parser.parse_known_args()
    _OPTIONS.update(gold_only_weight=known.gold_only_weight, rps_weight=known.rps_weight,
                    base_kl_weight=known.base_kl_weight)
    sys.argv = [sys.argv[0], *rest]
    f12.BUCKETS = BUCKETS
    ft.row_loss = row_loss
    ft.micro_batches = f12.micro_batches
    ft.fit = f12.fit
    ft.main()


if __name__ == "__main__":
    main()

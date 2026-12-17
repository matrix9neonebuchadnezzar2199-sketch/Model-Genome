"""Confusion-matrix metrics and Wilson score intervals for the dev benchmark."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def wilson_interval(successes: int, trials: int, *, z: float = 1.96) -> dict[str, float] | str:
    if trials <= 0:
        return "undefined"
    if successes < 0 or successes > trials:
        raise ValueError("successes must be within [0, trials]")
    phat = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (phat + z2 / (2.0 * trials)) / denom
    margin = (z / denom) * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * trials)) / trials)
    return {"low": max(0.0, center - margin), "high": min(1.0, center + margin)}


def _ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


@dataclass
class ScoreBucket:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0
    abstain_positive: int = 0
    abstain_negative: int = 0
    expected_abstain_ok: list[str] = field(default_factory=list)
    expected_abstain_miss: list[str] = field(default_factory=list)
    unexpected_abstain: list[str] = field(default_factory=list)


def summarize_counts(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
    *,
    abstain_positive: int = 0,
    abstain_negative: int = 0,
    abstentions_detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    precision_den = tp + fp
    recall_den = tp + fn
    fpr_den = fp + tn
    fnr_den = fn + tp
    conservative_recall_den = tp + fn + abstain_positive
    body: dict[str, Any] = {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "abstentions": {
            "positive_labeled": abstain_positive,
            "negative_labeled": abstain_negative,
            "total": abstain_positive + abstain_negative,
        },
        "precision": _ratio(tp, precision_den),
        "recall": _ratio(tp, recall_den),
        "fpr": _ratio(fp, fpr_den),
        "fnr": _ratio(fn, fnr_den),
        "conservative_recall": _ratio(tp, conservative_recall_den),
        "wilson_ci": {
            "precision": wilson_interval(tp, precision_den),
            "recall": wilson_interval(tp, recall_den),
            "fpr": wilson_interval(fp, fpr_den),
            "fnr": wilson_interval(fn, fnr_den),
            "conservative_recall": wilson_interval(tp, conservative_recall_den),
        },
    }
    if abstentions_detail is not None:
        body["abstentions_detail"] = abstentions_detail
    return body


def bucket_to_metrics(bucket: ScoreBucket) -> dict[str, Any]:
    detail = {
        "expected_ok_case_ids": sorted(bucket.expected_abstain_ok),
        "expected_miss_case_ids": sorted(bucket.expected_abstain_miss),
        "unexpected_case_ids": sorted(bucket.unexpected_abstain),
    }
    return summarize_counts(
        bucket.tp,
        bucket.tn,
        bucket.fp,
        bucket.fn,
        abstain_positive=bucket.abstain_positive,
        abstain_negative=bucket.abstain_negative,
        abstentions_detail=detail,
    )
"""Verification metrics: FAR, FRR, EER and confidence intervals.

Vocabulary used throughout the evaluation:
    FAR  false accept rate  = share of attack attempts that unlocked
    FRR  false reject rate  = share of genuine attempts that stayed locked
    EER  equal error rate   = the error where FAR and FRR are equal
A higher threshold lowers FAR and raises FRR; the EER summarises the
trade-off in one number that does not depend on a chosen threshold.
"""
from __future__ import annotations

from math import sqrt
from typing import Dict, Sequence, Tuple

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson confidence interval for a proportion k/n.

    With only a few dozen trials, "0 of 20 impostors got in" does not prove a
    0% rate; the interval says how high the true rate could plausibly be.
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def far_frr(genuine: Sequence[float], impostor: Sequence[float],
            threshold: float) -> Tuple[float, float]:
    """(FAR, FRR) when scores >= threshold are accepted."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    far = float(np.mean(impostor >= threshold)) if len(impostor) else 0.0
    frr = float(np.mean(genuine < threshold)) if len(genuine) else 0.0
    return far, frr


def sweep(genuine: Sequence[float], impostor: Sequence[float]) -> Dict[str, np.ndarray]:
    """FAR and FRR at every threshold that changes a decision."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    scores = np.unique(np.concatenate([genuine, impostor]))
    if len(scores) == 0:
        return {"threshold": np.array([]), "far": np.array([]), "frr": np.array([])}
    mids = (scores[:-1] + scores[1:]) / 2.0
    thresholds = np.concatenate([[scores[0] - 0.01], mids, [scores[-1] + 0.01]])
    far = np.array([np.mean(impostor >= t) if len(impostor) else 0.0 for t in thresholds])
    frr = np.array([np.mean(genuine < t) if len(genuine) else 0.0 for t in thresholds])
    return {"threshold": thresholds, "far": far, "frr": frr}


def eer(genuine: Sequence[float], impostor: Sequence[float]) -> Tuple[float, float]:
    """(EER, threshold at the EER).

    If the two score groups do not overlap, the EER is 0 and the threshold is
    the midpoint of the gap between them (the widest safety margin both ways).
    """
    curve = sweep(genuine, impostor)
    if len(curve["threshold"]) == 0 or len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan")
    gap = np.abs(curve["far"] - curve["frr"])
    best = np.where(gap <= gap.min() + 1e-12)[0]
    i = int(best[len(best) // 2])
    return float((curve["far"][i] + curve["frr"][i]) / 2.0), float(curve["threshold"][i])


def leave_one_out(genuine: Sequence[float], impostor: Sequence[float]) -> Tuple[float, float]:
    """(FAR, FRR) when each trial is judged by a threshold chosen without it.

    Picking the threshold on the same clips it is tested on flatters the
    result. Here every clip is held out in turn, the EER threshold is set from
    the remaining clips, and the held-out clip is scored with that threshold.
    """
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    if len(genuine) < 2 or len(impostor) < 2:
        return float("nan"), float("nan")
    false_rejects = 0
    for i in range(len(genuine)):
        _, t = eer(np.delete(genuine, i), impostor)
        false_rejects += genuine[i] < t
    false_accepts = 0
    for i in range(len(impostor)):
        _, t = eer(genuine, np.delete(impostor, i))
        false_accepts += impostor[i] >= t
    return false_accepts / len(impostor), false_rejects / len(genuine)


def pct(k: int, n: int) -> str:
    """'3/20 (15.0%)' style cell for report tables."""
    return f"{k}/{n} ({100.0 * k / n:.1f}%)" if n else "n/a"


def pct_ci(k: int, n: int) -> str:
    """'3/20 = 15.0% (95% CI 5.2-36.0%)' style cell."""
    if not n:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100.0 * k / n:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}%)"

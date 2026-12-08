"""True-positive rate at a fixed low false-positive rate.

Average accuracy answers "how often is the attack right", which a strong
marginal already answers well and which hides the thing that matters: whether
the attack can identify *some* records with confidence. TPR at a low FPR is the
question a privacy claim actually rests on -- at a budget of one false
accusation in a thousand, how many people does it still name.

The definition here is one-vs-rest over the sensitive attribute, which is what
makes it comparable across attributes with different cardinality:

    for each value v of the sensitive attribute
        y_i = 1 if the target's true value is v
        s_i = the attack's confidence, when it named v for target i
              -inf when it named anything else

Scoring a target that was assigned some other value at -inf is deliberate: the
attack did not accuse that person of being v at any confidence, so it cannot be
credited with a true positive there, and no threshold should ever let it in.
This is the standard treatment of a hard classifier with a confidence, and it
keeps the curve honest at the left-hand end where the whole measure lives.

TPR is read at the **largest threshold whose FPR does not exceed the target**,
so the number reported never overstates the budget it was allowed.

An attack with no confidence -- one query, one hard label -- has a single
operating point, and no threshold can trade TPR for FPR. Such an attack gets
NaN at every level below its own FPR rather than a zero that would read as a
measurement.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

#: The budgets reported everywhere by default.
DEFAULT_FPRS = (0.001, 0.01, 0.1)


def tpr_at_fpr(
    y_true: Sequence[int],
    scores: Sequence[float],
    fprs: Sequence[float] = DEFAULT_FPRS,
) -> Dict[str, Optional[float]]:
    """TPR at each target FPR, plus the AUC, for one binary problem.

    Returns NaN for a level when the problem is degenerate -- no positives, no
    negatives, or every score tied, which is the hard-label case. A tie across
    every record means the curve has one interior point and the answer depends
    entirely on which side of it the budget falls; reporting a number there
    would invent a resolution the attack does not have.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    out: Dict[str, Optional[float]] = {f"tpr@fpr{f:g}": float("nan") for f in fprs}
    out["auc"] = float("nan")
    out["n_pos"] = int((y == 1).sum())
    out["n_neg"] = int((y == 0).sum())

    if out["n_pos"] == 0 or out["n_neg"] == 0:
        return out

    finite = s[np.isfinite(s)]
    if finite.size and np.unique(finite).size <= 1 and not np.isneginf(s).any():
        return out                      # every score identical: no curve to read

    # -inf is a legitimate score here ("never named"), but it has to sort below
    # every real one rather than break the arithmetic.
    floor = (finite.min() - 1.0) if finite.size else 0.0
    s = np.where(np.isneginf(s), floor, s)
    s = np.nan_to_num(s, nan=floor, posinf=np.nanmax(finite) if finite.size else 1.0)

    try:
        from sklearn.metrics import roc_curve, roc_auc_score
    except ImportError:                 # pragma: no cover - sklearn is a hard dep
        return out

    fpr, tpr, _ = roc_curve(y, s)
    for target in fprs:
        allowed = fpr <= target
        # roc_curve always includes (0, 0), so at least one point qualifies.
        out[f"tpr@fpr{target:g}"] = float(tpr[allowed].max()) if allowed.any() else 0.0
    try:
        out["auc"] = float(roc_auc_score(y, s))
    except ValueError:
        pass
    return out


def one_vs_rest(
    truth: Sequence[float],
    predicted: Sequence[float],
    confidence: Sequence[float],
    values: Optional[Sequence[float]] = None,
    fprs: Sequence[float] = DEFAULT_FPRS,
    tolerance: float = 0.0,
) -> Dict[str, Any]:
    """One curve per value of the sensitive attribute, plus a pooled one.

    ``tolerance`` widens the match for a numeric attribute, exactly as the
    accuracy scoring does: recovering 4 when the truth is 5 still discloses the
    person, so it should count as a positive here too.

    The pooled curve treats every (target, value) pair as one binary decision.
    It is the summary to quote when an attribute has many values and the
    per-value curves are each too sparse to read; it is not a replacement for
    them, because a single common value can carry it.
    """
    truth = np.asarray(truth, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    confidence = np.asarray(confidence, dtype=float)

    keep = ~np.isnan(truth)
    truth, predicted, confidence = truth[keep], predicted[keep], confidence[keep]
    if truth.size == 0:
        return {"per_value": {}, "pooled": {}}

    if values is None:
        values = np.unique(truth)

    def matches(a: np.ndarray, b: float) -> np.ndarray:
        return (np.abs(a - b) <= tolerance) if tolerance > 0 else np.isclose(a, b)

    per_value: Dict[str, Any] = {}
    pooled_y, pooled_s = [], []
    for v in values:
        y = matches(truth, float(v)).astype(int)
        named = matches(predicted, float(v))
        s = np.where(named, confidence, -np.inf)
        per_value[f"{float(v):g}"] = tpr_at_fpr(y, s, fprs)
        pooled_y.append(y)
        pooled_s.append(s)

    pooled = tpr_at_fpr(np.concatenate(pooled_y), np.concatenate(pooled_s), fprs)
    return {"per_value": per_value, "pooled": pooled}

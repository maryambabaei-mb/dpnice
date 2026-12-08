"""Scoring support: how isolated a target sits in the training data.

Privacy risk from a nearest-neighbour explainer is not spread evenly over a
population. The channel works by handing back the record standing closest to
the query, so what a query discloses about the *target* depends entirely on who
is standing there. Someone in the middle of a dense cluster is shielded by their
neighbours: the returned record is a stranger who happens to look like them.
Someone out on their own has nobody to hide behind, and the returned record is
either themselves or the one other person in that corner of the space.

So a single headline number averages two populations that should be reported
apart. This module supplies the axis to split them on::

    uniqueness(x) = HEOM distance from x to its k-th nearest training record

Small means typical, large means outlier. It is computed with the explainer's
own metric, because that metric is what decides who the neighbour is — a
uniqueness score under some other distance would rank people by a criterion the
attack never uses.

Nothing here is available to the attacker. It is evaluation-side only, the same
way :func:`aia.attack.nearest_unlike_neighbour` is: it says *which* people the
attack worked on, after the fact.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Reported distances go on the real training split's scale, not the
# explainer's pool scale -- they differ for dpctgan. See eval_metric.py.
from eval_metric import metric_for_eval


def candidate_pool(
    explainer, x: np.ndarray, X_train: np.ndarray, y_pred_train: np.ndarray
) -> np.ndarray:
    """The training rows the explainer would actually consider for this query.

    NICE draws its neighbour from the *opposite* predicted class, so isolation
    measured over all of training is not quite the quantity that governs the
    channel. Measured over this pool it is — and empirically it is the stronger
    predictor of whether the attack lands.

    A side effect worth stating: a member's own record is never in this pool.
    The familiar "outliers are their own nearest neighbour" pathway therefore
    does not exist here, which is why isolation and exposure come out related
    the opposite way round from the usual expectation.
    """
    x_class = int(explainer.data.predict_fn(np.asarray(x).copy().reshape(1, -1)).argmax())
    mask = y_pred_train != x_class
    return X_train[mask] if mask.any() else X_train


def kth_neighbour_distance(
    explainer,
    x: np.ndarray,
    X_train: np.ndarray,
    k: int = 5,
    exclude_index: Optional[int] = None,
) -> float:
    """Distance from ``x`` to the ``k``-th nearest training record.

    ``exclude_index`` drops the target's own row for a member, which would
    otherwise sit at distance 0 and make every member look maximally typical.
    Only that one row is dropped, never all zero-distance rows: a target with a
    genuine duplicate in the training data really *is* unexceptional, and that
    is the honest reading rather than an artifact to correct away.
    """
    distances = np.asarray(
        metric_for_eval(explainer).measure(
            np.asarray(x, dtype=np.float64).reshape(1, -1), X_train
        ),
        dtype=np.float64,
    ).ravel()
    if exclude_index is not None and 0 <= exclude_index < distances.size:
        distances = np.delete(distances, exclude_index)
    if distances.size == 0:
        return float("nan")
    k = int(max(1, min(k, distances.size)))
    return float(np.partition(distances, k - 1)[k - 1])


def uniqueness_deciles(values: Sequence[float], n_bins: int = 10) -> np.ndarray:
    """Bin uniqueness scores into ``n_bins`` equal-count groups, 0 = most typical.

    Quantile bins rather than equal-width ones, so each group holds a
    comparable number of targets and the per-group rates are read off similar
    sample sizes. HEOM scores are heavily tied — many people sit at exactly the
    same distance — so the realised bins are usually fewer than ``n_bins`` and
    unequal in size. The bin index is still monotone in uniqueness, which is
    all the reporting needs; ``nan`` marks a target that could not be scored.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return out

    edges = np.unique(np.quantile(values[finite], np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        out[finite] = 0.0
        return out
    # right=True with the outer edges trimmed puts the minimum in bin 0 and the
    # maximum in the last bin, instead of spilling into an out-of-range index.
    out[finite] = np.clip(
        np.digitize(values[finite], edges[1:-1], right=True), 0, edges.size - 2
    )
    return out

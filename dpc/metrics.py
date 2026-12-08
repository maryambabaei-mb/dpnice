"""Stage C: the two utility numbers the paper reports against epsilon."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def flipping_ratio(counterfactuals: Sequence[Optional[np.ndarray]]) -> float:
    """Share of queries that produced a counterfactual reaching the target class.

    A ``None`` counts against the method: the search ran and did not find one.
    """
    if not len(counterfactuals):
        return float("nan")
    return float(np.mean([cf is not None for cf in counterfactuals]))


def average_distance(
    queries: Sequence[np.ndarray],
    counterfactuals: Sequence[Optional[np.ndarray]],
    distance_metric=None,
) -> float:
    """Mean distance from query to counterfactual, over the successful flips only.

    Averaging over failures too would conflate two different things -- how often
    the method works and how far it has to move when it does. ``flipping_ratio``
    already reports the first.
    """
    gaps = []
    for q, cf in zip(queries, counterfactuals):
        if cf is None:
            continue
        q = np.atleast_2d(q); cf = np.atleast_2d(cf)
        if distance_metric is not None:
            gaps.append(float(np.asarray(distance_metric.measure(q, cf)).ravel()[0]))
        else:
            gaps.append(float(np.linalg.norm(cf[0] - q[0])))
    return float(np.mean(gaps)) if gaps else float("nan")

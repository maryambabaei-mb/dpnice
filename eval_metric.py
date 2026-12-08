"""The distance metric that *metrics* are measured with, as opposed to searched with.

Why this is not just ``explainer.distance_metric``
-------------------------------------------------
NICE's HEOM metric normalises each numeric column by the range it sees in the
pool it was fitted on. For ``nice``, ``dp_nice`` and ``funcdpc`` that pool is the
real training split, so the metric and the thing being measured share a scale
and nothing needs saying.

``dpctgan`` breaks that. Its explainer is fitted on a DP *synthetic* pool,
because that is the whole point of the method -- the search may only see
synthetic records. Its ``distance_metric`` therefore carries synthetic ranges,
and every metric computed with it lands on a different scale from the other three
methods:

* ``proximity`` (distance from the query) would be divided by synthetic spans
* ``min_dist_train`` and ``avg_dist_knn`` already measure against the *real*
  X_train -- that part was always right -- but with a synthetic normaliser
* the attack's ``uniqueness`` and recorded ``distance`` likewise

A synthetic column whose range is narrower than the real one inflates every
distance through it, and a wider one deflates them. Either way the number is not
comparable with the same number for ``nice``, which is exactly the comparison
the tables draw.

So the search keeps the explainer's own metric -- it has to, the ranking of
candidates is part of the method -- and everything *reported* is measured with a
metric fitted on the real training split. For the other three methods the two
are the same object, so this changes nothing about their numbers.

Usage
-----
``build_explainer`` attaches one for dpctgan::

    explainer.eval_distance_metric = real_data_metric(data)

and every metric site asks for it rather than reaching for the search metric::

    metric = metric_for_eval(explainer)
    distances = metric.measure(cf, data.X_train)
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

#: The floor NICE's own metric uses for a zero-range column, kept identical so a
#: degenerate real column behaves the same here as it does in the search.
EPS = 1e-11


def real_data_metric(data: Any):
    """A HEOM metric normalised by the *real* training split.

    Built from a lightweight stand-in rather than a second ``nice.NICE``: HEOM
    reads only ``X_train``, ``num_feat``, ``cat_feat`` and ``eps`` off the object
    it is handed, while constructing a full NICE would also run ``predict_fn``
    over every training row to work out candidate masks it will never use. On a
    152k-row dataset that is a wasted forward pass per run.
    """
    from nice.utils.distance import HEOM, MinMaxDistance

    shim = SimpleNamespace(
        X_train=data.X_train,
        num_feat=list(data.num_feat),
        cat_feat=list(data.cat_feat),
        eps=EPS,
    )
    return HEOM(shim, MinMaxDistance)


def metric_for_eval(explainer: Any):
    """The metric to measure reported quantities with.

    ``eval_distance_metric`` when the explainer carries one -- only dpctgan does
    -- and the explainer's own search metric otherwise, which is the right answer
    for every method whose pool already is the real training split.

    Reached through the attack's wrappers too: LockedExplainer, ProjectedExplainer
    and the repeat wrapper all forward unknown attributes to the explainer they
    wrap, so this works on a wrapped explainer without each wrapper naming it.
    """
    return getattr(explainer, "eval_distance_metric", None) \
        or explainer.distance_metric


def repair_degenerate_scale(metric: Any, data: Any, domain: Any) -> tuple:
    """Fix columns whose pool range is zero, using the declared public domain.

    A DP synthetic pool can contain a constant column -- at epsilon 10 on compas,
    ``juv_other_count`` came back with a single value. NICE's min-max normaliser
    divides by each numeric column's observed range and clamps a zero range to
    its 1e-11 floor, so one constant column sends every distance to ~1e10 and
    proximity becomes meaningless. Real training data never triggers this, which
    is why the metric has stood.

    Only degenerate columns are touched; the rest keep the pool's own scale.
    Returns ``(repaired_names, unrepairable_names)`` for the caller to report.
    """
    import numpy as np

    nd = getattr(metric, "numeric_distance", None)
    if nd is None or domain is None or not len(data.num_feat):
        return [], []

    idx = np.asarray(data.num_feat)
    spans = np.asarray(domain.high)[idx] - np.asarray(domain.low)[idx]
    degenerate = np.asarray(nd.scale) <= 1e-9
    usable = degenerate & np.isfinite(spans) & (spans > 0)
    if usable.any():
        nd.scale = np.where(usable, spans, nd.scale)
    return (
        [data.feature_names[idx[i]] for i in np.flatnonzero(usable)],
        [data.feature_names[idx[i]] for i in np.flatnonzero(degenerate & ~usable)],
    )

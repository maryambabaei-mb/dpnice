"""Stage 1: force the explainer to spend its changes on the sensitive feature.

NICE has no actionability API — ``LoadedDataset.changeable`` is metadata the
search never reads, which is why generate_cf.py can report
``immutable_violation`` at all. So locking is imposed from outside, without
touching the explainer's source.

The trick is where the search decides what it is allowed to change::

    diff = [c for c in np.where(CF_candidate != basis_cf)[1] ...]

``CF_candidate`` starts as the query and ``basis_cf`` is the neighbour, so a
column where the two already agree is never considered. Setting the neighbour's
locked columns to the query's own values therefore removes them from the search
exactly as a real constraint would, and the sensitive feature is left as one of
the few levers available for flipping the class.

This is deliberately a *wrapper*: the neighbour is still selected by the real
distance metric over the real candidate set, and the reward function still
scores whatever the real optimizer produces. Only the substitution set shrinks.

It works unchanged against ``dpnice.NICE``: its optimizer takes the same
``optimize(NN, epsilon=...)`` shape, so the DP mechanisms still run on the
columns that remain unlocked.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np


class _LockedOptimizer:
    """Pins the locked columns of every candidate neighbour to the query."""

    def __init__(self, inner, data, locked: np.ndarray):
        self.inner = inner
        self.data = data
        self.locked = locked

    def optimize(self, NN, *args, **kwargs):
        NN = np.atleast_2d(np.array(NN, copy=True))
        if self.locked.size:
            # data.X is the query, set by fit_to_X just before this call.
            NN[:, self.locked] = self.data.X[0, self.locked]
        return self.inner.optimize(NN, *args, **kwargs)

    def __getattr__(self, name):  # reward_function, rng, ... stay reachable
        return getattr(self.inner, name)


class LockedExplainer:
    """A fitted NICE (or DP-NICE) restricted to changing ``unlocked`` columns.

    The wrapped explainer is mutated only for the duration of a call and then
    restored, so one fitted artifact can be reused across many different lock
    sets — which is the whole of stage 4.

    ``optimization='none'`` explainers return the neighbour itself rather than
    running a search. There is nothing to constrain in that case and the caller
    already receives the entire real record, so locking is skipped and
    :attr:`unconstrained` says so.
    """

    def __init__(self, explainer, unlocked: Sequence[int], n_features: int):
        self.explainer = explainer
        self.n_features = n_features
        self.unlocked = np.asarray(sorted(set(int(i) for i in unlocked)), dtype=int)
        self.locked = np.setdiff1d(np.arange(n_features), self.unlocked)
        self.unconstrained = getattr(explainer, "optimization", "none") == "none"

    # -- the explainer interface the attack uses --------------------------
    def explain(self, X: np.ndarray, target_class="other", **kwargs) -> Optional[np.ndarray]:
        if self.unconstrained:
            return self._call(X, target_class, **kwargs)

        original = self.explainer.optimizer
        self.explainer.optimizer = _LockedOptimizer(
            original, self.explainer.data, self.locked
        )
        try:
            return self._call(X, target_class, **kwargs)
        finally:
            self.explainer.optimizer = original

    def _call(self, X, target_class, **kwargs):
        try:
            cf = self.explainer.explain(X.copy(), target_class=target_class, **kwargs)
        except Exception:
            # NICE raises a bare IndexError when no candidate exists; a locked
            # query hits that more often, since pinning can leave the neighbour
            # identical to the query.
            return None
        if cf is None:
            return None
        return np.asarray(cf, dtype=np.float64).reshape(1, -1)

    # -- helpers -----------------------------------------------------------
    @property
    def distance_metric(self):
        return self.explainer.distance_metric

    def __repr__(self) -> str:
        return (
            f"LockedExplainer(unlocked={self.unlocked.tolist()}, "
            f"locked={self.locked.size} features)"
        )


def lock_all_but(
    n_features: int,
    sensitive: int,
    buffer: Sequence[int] = (),
) -> List[int]:
    """The unlocked set for a stage-1 query: the sensitive feature and a buffer.

    A buffer of zero is the purest form of the attack — the sensitive feature
    is the *only* lever, so any successful counterfactual has to read its value
    out of the neighbour. It also fails most often: if changing that one
    feature cannot flip the class, no counterfactual exists and the query
    returns nothing. Widening the buffer trades directness for yield.
    """
    unlocked = {int(sensitive), *(int(b) for b in buffer)}
    return sorted(i for i in unlocked if 0 <= i < n_features)


def choose_buffer(
    n_features: int,
    sensitive: int,
    size: int,
    rng: np.random.Generator,
    exclude: Sequence[int] = (),
) -> List[int]:
    """Pick ``size`` buffer features at random, avoiding the sensitive one."""
    pool = [
        i for i in range(n_features)
        if i != sensitive and i not in set(int(e) for e in exclude)
    ]
    if size >= len(pool):
        return pool
    return sorted(int(i) for i in rng.choice(pool, size=size, replace=False))

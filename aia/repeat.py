"""Stage 5: repeat the same query and average the noise away.

DP-NICE closes the read by randomising: the exponential mechanism picks a
different neighbour from one call to the next, and Laplace noise perturbs the
values copied out of it. Stage 2 sees this directly — ``n_distinct`` climbs
above 1 and the extraction stops being a read and becomes an estimate.

An estimate, though, is something an attacker can sharpen for free. The same
query asked ``R`` times yields ``R`` draws from the mechanism, and the value
underneath them is recovered by the obvious estimators::

    categorical column   the mode across the R answers
    numeric column       the median, which is what Laplace noise is centred on

So the defence's strength is not a property of one explanation. It is a
property of one explanation *times how many times the caller may ask for it*,
and that is a composition question: ``R`` repeats of an ``epsilon``-explanation
spend ``R * epsilon``. If success climbs steadily with ``R`` while the reported
budget stays at the per-explanation ``epsilon``, the accounting unit is wrong —
which is the argument this module exists to make measurable.

:class:`RepeatedExplainer` is a drop-in wrapper, so every attack in this package
runs against it unchanged::

    explainer = RepeatedExplainer(dp_explainer, repeats=16, cat_feat=data.cat_feat)

Layering matters. Repetition has to be the *outermost* wrapper, with
:class:`aia.locking.LockedExplainer` inside it, so that each of the ``R`` draws
is taken under the same lock set. That happens automatically here: ``optimizer``
is exposed as a property that forwards assignment down to the real explainer,
so ``LockedExplainer``'s swap-and-restore reaches through the wrapper instead of
landing on it and silently disabling the locking.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

#: How to collapse ``R`` answers into one. ``auto`` uses the mode for
#: categorical columns and the median for numeric ones, matching the two
#: mechanisms DP-NICE applies; ``mode`` uses the mode everywhere, which
#: recovers the modal *neighbour* rather than a per-column average and so
#: returns a real record instead of a synthetic one.
DENOISERS = ("auto", "mode")


def denoise(
    answers: Sequence[np.ndarray],
    cat_feat: Sequence[int] = (),
    how: str = "auto",
) -> Optional[np.ndarray]:
    """Collapse repeated counterfactuals into one estimate of the truth."""
    rows = [np.asarray(a, dtype=np.float64).reshape(-1) for a in answers if a is not None]
    if not rows:
        return None
    stack = np.vstack(rows)
    if how == "mode":
        # Whole-row mode: the record the mechanism returned most often.
        keys, counts = np.unique(stack, axis=0, return_counts=True)
        return keys[int(np.argmax(counts))].reshape(1, -1)
    if how != "auto":
        raise ValueError(f"unknown denoiser {how!r}; expected one of {DENOISERS}")

    categorical = set(int(c) for c in cat_feat)
    out = np.empty(stack.shape[1], dtype=np.float64)
    for j in range(stack.shape[1]):
        column = stack[:, j]
        if j in categorical:
            values, counts = np.unique(column, return_counts=True)
            out[j] = values[int(np.argmax(counts))]
        else:
            out[j] = float(np.median(column))
    return out.reshape(1, -1)


class RepeatedExplainer:
    """Ask the same question ``repeats`` times and return the denoised answer.

    Against a deterministic explainer this changes nothing but the query count,
    which is the point of the comparison: the same wrapper over NICE and
    DP-NICE isolates what the randomisation is actually buying.
    """

    def __init__(
        self,
        explainer,
        repeats: int = 1,
        cat_feat: Sequence[int] = (),
        how: str = "auto",
    ):
        self.explainer = explainer
        self.repeats = max(1, int(repeats))
        self.cat_feat = list(int(c) for c in cat_feat)
        self.how = how
        #: Diagnostics from the most recent call — how many of the R draws came
        #: back and how many were distinct. ``n_distinct`` is the direct read on
        #: how much randomisation the attacker is fighting.
        self.last: Dict[str, Any] = {}
        self.n_calls = 0
        self.n_queries = 0

    # -- the explainer interface ------------------------------------------
    def explain(self, X: np.ndarray, target_class="other", **kwargs) -> Optional[np.ndarray]:
        answers: List[np.ndarray] = []
        seen = set()
        for _ in range(self.repeats):
            self.n_queries += 1
            try:
                cf = self.explainer.explain(X.copy(), target_class=target_class, **kwargs)
            except Exception:
                cf = None
            if cf is None:
                continue
            cf = np.asarray(cf, dtype=np.float64).reshape(1, -1)
            answers.append(cf)
            seen.add(cf.reshape(-1).round(9).tobytes())

        self.n_calls += 1
        self.last = {
            "repeats": self.repeats,
            "n_returned": len(answers),
            "n_distinct": len(seen),
        }
        return denoise(answers, self.cat_feat, self.how)

    # -- transparency, so LockedExplainer can reach the real explainer -----
    @property
    def optimizer(self):
        return self.explainer.optimizer

    @optimizer.setter
    def optimizer(self, value):
        self.explainer.optimizer = value

    def __getattr__(self, name):  # data, distance_metric, optimization, ...
        return getattr(self.explainer, name)

    def __repr__(self) -> str:
        return f"RepeatedExplainer(repeats={self.repeats}, how={self.how!r})"

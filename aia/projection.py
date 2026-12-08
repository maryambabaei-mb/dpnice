"""Keep a private explainer's answers inside the public feature domain.

The two private explainers release records that are not quite records:
DP-NICE's Laplace step leaves ``priors_count = 2.37``; DPC's decoder emits
continuous numerics. Every attack in this package reads values straight off
the counterfactual, so without a projection the direct read on a numeric
attribute reports a value no person can have, and the shadow attack's feature
vector carries the same artefact.

:class:`ProjectedExplainer` applies :meth:`PublicDomain.project` to every
answer: clip to the declared range, round the integer-valued columns, snap
categoricals to an allowed code. It is post-processing on the released
counterfactual using public information only, so it costs no budget -- and it
is the *same* projection ``generate_cf.py`` applies, so the counterfactuals the
tables describe and the ones the attacks see are the same objects.

Layering follows :class:`aia.repeat.RepeatedExplainer`: ``optimizer`` is
forwarded read/write so :class:`aia.locking.LockedExplainer` still reaches the
real search, and everything else is delegated.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np


class ProjectedExplainer:
    """``explain()`` results projected onto ``domain``; everything else forwarded."""

    def __init__(self, explainer, domain):
        self.explainer = explainer
        self.domain = domain
        self.n_projected = 0        # answers that the projection actually changed
        self.n_calls = 0

    def explain(self, X: np.ndarray, target_class: Any = "other", **kwargs) -> Optional[np.ndarray]:
        cf = self.explainer.explain(X, target_class=target_class, **kwargs)
        self.n_calls += 1
        if cf is None:
            return None
        cf = np.asarray(cf, dtype=np.float64).reshape(1, -1)
        out = self.domain.project(cf)
        if not np.allclose(out, cf):
            self.n_projected += 1
        return out

    # -- transparency ------------------------------------------------------
    @property
    def optimizer(self):
        return self.explainer.optimizer

    @optimizer.setter
    def optimizer(self, value):
        self.explainer.optimizer = value

    def __getattr__(self, name):  # data, distance_metric, optimization, ...
        return getattr(self.explainer, name)

    def __repr__(self) -> str:
        return f"ProjectedExplainer({self.explainer!r})"

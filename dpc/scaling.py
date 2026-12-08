"""Feature scaling, and getting back out of it.

The autoencoder works on a scaled copy of the data; the target model does not.
Every counterfactual therefore has to make a round trip, and two details in
that trip decide whether the output is a usable record or nonsense.

**Range.** Features are mapped to ``[0, 1]``, not the ``[-1, 1]`` the paper
states. The decoder is a sigmoid, so its range is ``(0, 1)``: against a
``[-1, 1]`` target it could never reconstruct a negative value, and every
counterfactual would be pinned to the upper half of each feature's range. See
:func:`dpc.functional.sensitivity` for why the stated noise bound remains valid
(conservative) under the narrower range.

**Categoricals.** The dataset's categorical columns are ordinal codes, and the
decoder emits continuous values. A counterfactual with ``race = 2.37`` is not a
record. Decoded categoricals are snapped to the nearest code that actually
occurs in the training data, which also keeps them inside the domain the target
model was fitted on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Scaler:
    """Min-max scaling to ``[0, 1]`` with categorical snap-back on the return trip."""

    low: np.ndarray
    span: np.ndarray
    cat_feat: np.ndarray
    categories: dict           # column -> sorted array of codes seen in training

    @classmethod
    def fit(cls, X: np.ndarray, cat_feat: Sequence[int], public_domain=None) -> "Scaler":
        """Scaling parameters, from the public domain when one is given.

        The functional mechanism's sensitivity bound assumes features in
        ``[0, 1]``, and this scaling is what puts them there -- so its
        parameters are part of the mechanism. Read off ``X`` they are a
        statistic of the training data and sit outside the quoted epsilon;
        from a :class:`dataloader.domain.PublicDomain` they are public. The
        ``X`` fallback is kept for standalone use.
        """
        X = np.asarray(X, dtype=np.float64)
        cat_idx = np.asarray(sorted(int(c) for c in cat_feat), dtype=int)
        if public_domain is not None:
            low = np.asarray(public_domain.low, dtype=np.float64).copy()
            high = np.asarray(public_domain.high, dtype=np.float64).copy()
            # Categoricals are ordinal codes here; their range is the code range.
            for c in cat_idx:
                codes = np.asarray(public_domain.codes[int(c)], dtype=np.float64)
                low[c], high[c] = (codes.min(), codes.max()) if codes.size else (0.0, 1.0)
            span = high - low
            cats = {int(c): np.asarray(public_domain.codes[int(c)], dtype=np.float64) for c in cat_idx}
        else:
            low = X.min(axis=0)
            span = X.max(axis=0) - low
            cats = {int(c): np.unique(X[:, int(c)]) for c in cat_idx}
        # A constant column would divide by zero; map it to 0 and leave it there.
        span = np.where(span <= 0, 1.0, span)
        return cls(low=low, span=span, cat_feat=cat_idx, categories=cats)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return np.clip((X - self.low) / self.span, 0.0, 1.0)

    def inverse(self, Z: np.ndarray, snap: bool = True) -> np.ndarray:
        """Back to the model's feature space, optionally snapping categoricals."""
        Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        X = np.clip(Z, 0.0, 1.0) * self.span + self.low
        if not snap:
            return X
        for c in self.cat_feat:
            codes = self.categories[int(c)]
            # nearest observed code, so the result is a level the model has seen
            idx = np.abs(X[:, c][:, None] - codes[None, :]).argmin(axis=1)
            X[:, c] = codes[idx]
        return X

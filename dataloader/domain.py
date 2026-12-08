"""The public feature domain: what a privacy mechanism may assume without paying.

Every mechanism in this project reasons about a bounded domain somewhere --
the Laplace scale is a feature's range, randomised response needs the level
count, the exponential mechanism's utility is a distance normalised by a
range, DPC's scaler maps a range onto ``[0, 1]``. Reading those quantities off
the training matrix is the easy thing to do and is what every implementation
did originally. It is also a leak: ``max(priors_count)`` over ``D`` is a
statistic of ``D``, and an epsilon quoted for a mechanism parameterised by it
does not cover it.

:class:`PublicDomain` is the alternative. It is built from the declaration in
the dataset's :class:`~dataloader.spec.DatasetSpec` -- documentation values,
written down without looking at the data -- and handed to every mechanism as
the one source of bounds. Where the spec declares nothing for a column it
falls back to the observed values and *says so* in :attr:`declared`, so a
report can state exactly which bounds the guarantee rests on.

Projection
----------
:meth:`PublicDomain.project` is the post-processing step that keeps released
records inside the domain: clip numerics to ``[low, high]``, round the ones
declared integer, snap categoricals to the nearest allowed code. It is a
function of the released value and public information only, so applying it
after a mechanism costs nothing in privacy. It is deliberately *not* applied
before: the mechanisms assume their inputs lie in the domain, and
:meth:`check` is the development-time assertion that the declaration honours
that -- a declared bound the data violates is a wrong declaration, not
something to silently fix by clipping the truth.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

NUMERIC_KINDS = ("int", "float")


def is_numeric_declaration(decl: Any) -> bool:
    """``("int", lo, hi)`` / ``("float", lo, hi)`` as opposed to a level list."""
    return (
        isinstance(decl, (tuple, list)) and len(decl) == 3
        and isinstance(decl[0], str) and decl[0] in NUMERIC_KINDS
    )


@dataclass
class PublicDomain:
    """Per-feature bounds and level sets, with provenance."""

    feature_names: List[str]
    cat_feat: List[int]
    num_feat: List[int]
    low: np.ndarray                 # (d,) NaN on categoricals
    high: np.ndarray                # (d,)
    integer: np.ndarray             # (d,) bool; False on categoricals
    codes: Dict[int, np.ndarray]    # categorical column -> allowed codes
    declared: np.ndarray            # (d,) bool: bound came from the spec
    #: Levels the spec declared but this encoding cannot represent -- the
    #: dataset was pickled before the declaration existed. Non-empty means the
    #: categorical domain is the observed one until the artifact is rebuilt.
    unrepresentable: Dict[str, List[str]] = field(default_factory=dict)

    # -- derived -----------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def span(self) -> np.ndarray:
        return self.high - self.low

    def num_bounds(self) -> Dict[int, tuple]:
        return {int(j): (float(self.low[j]), float(self.high[j])) for j in self.num_feat}

    def num_sensitivity(self) -> Dict[int, float]:
        """Range per numeric feature: the Laplace sensitivity of copying one value."""
        return {int(j): float(self.high[j] - self.low[j]) for j in self.num_feat}

    def cat_domain(self) -> Dict[int, np.ndarray]:
        return {int(j): np.asarray(self.codes[int(j)], dtype=np.float64) for j in self.cat_feat}

    def all_declared(self) -> bool:
        return bool(np.all(self.declared)) and not self.unrepresentable

    # -- the projection ----------------------------------------------------
    def project(self, X: np.ndarray) -> np.ndarray:
        """Post-process a released record back into the domain.

        Numerics are clipped to ``[low, high]`` and the integer-valued ones
        rounded; categoricals are snapped to the nearest allowed code. Uses
        nothing but the value and this object, so it is free after a
        mechanism has run.
        """
        X = np.array(np.atleast_2d(X), dtype=np.float64, copy=True)
        for j in self.num_feat:
            X[:, j] = np.clip(X[:, j], self.low[j], self.high[j])
            if self.integer[j]:
                X[:, j] = np.rint(X[:, j])
        for j in self.cat_feat:
            allowed = np.asarray(self.codes[j], dtype=np.float64)
            if allowed.size == 0:
                continue
            idx = np.abs(X[:, j][:, None] - allowed[None, :]).argmin(axis=1)
            X[:, j] = allowed[idx]
        return X

    def check(self, X: np.ndarray, what: str = "data") -> List[str]:
        """Does ``X`` honour the declaration? Returns the violations as text.

        A development check, not a mechanism: the sensitivity bounds assume
        every value a mechanism sees lies in the domain, and this is how a
        declaration that breaks that assumption gets noticed -- as a wrong
        declaration to fix, rather than as truth to clip.
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        problems: List[str] = []
        for j in self.num_feat:
            col = X[:, j]
            below = int(np.sum(col < self.low[j]))
            above = int(np.sum(col > self.high[j]))
            if below or above:
                problems.append(
                    f"{self.feature_names[j]}: {below} value(s) below {self.low[j]:g}, "
                    f"{above} above {self.high[j]:g} in {what}"
                )
            if self.integer[j] and np.any(np.mod(col, 1) != 0):
                problems.append(f"{self.feature_names[j]}: declared integer but {what} has fractions")
        for j in self.cat_feat:
            allowed = set(np.asarray(self.codes[j]).tolist())
            seen = set(np.unique(X[:, j]).tolist())
            extra = sorted(seen - allowed)
            if extra:
                problems.append(f"{self.feature_names[j]}: codes {extra} in {what} are outside the domain")
        return problems

    def describe(self) -> Dict[str, Any]:
        """Provenance for a report: which bounds are public, and which are not."""
        observed = [self.feature_names[j] for j in range(self.n_features) if not self.declared[j]]
        return {
            "all_declared": self.all_declared(),
            "observed_fallback": observed,
            "unrepresentable_levels": dict(self.unrepresentable),
            "numeric": {
                self.feature_names[j]: {
                    "low": float(self.low[j]), "high": float(self.high[j]),
                    "integer": bool(self.integer[j]), "declared": bool(self.declared[j]),
                } for j in self.num_feat
            },
            "categorical": {
                self.feature_names[j]: {
                    "n_levels": int(len(self.codes[j])), "declared": bool(self.declared[j]),
                } for j in self.cat_feat
            },
        }


def public_domain_for(
    data,
    declaration: Optional[Mapping[str, Any]] = None,
    warn: bool = True,
) -> PublicDomain:
    """Resolve the declared domain against a loaded dataset's encoding.

    ``declaration`` defaults to the *current* registry entry for
    ``data.name`` rather than the spec pickled inside ``data``, so editing the
    registry takes effect without rebuilding artifacts. Numeric declarations
    always apply. Categorical ones apply only where the pickled codebook can
    represent every declared level; otherwise the observed codebook is used
    and the shortfall is recorded in :attr:`PublicDomain.unrepresentable`.
    """
    if declaration is None:
        from .registry import get_spec
        try:
            declaration = get_spec(data.name).domain or {}
        except KeyError:
            declaration = {}

    names = list(data.feature_names)
    d = len(names)
    low = np.full(d, np.nan)
    high = np.full(d, np.nan)
    integer = np.zeros(d, dtype=bool)
    declared = np.zeros(d, dtype=bool)
    codes: Dict[int, np.ndarray] = {}
    unrepresentable: Dict[str, List[str]] = {}
    fallback: List[str] = []

    X_ref = np.asarray(data.X_train, dtype=np.float64)

    for j in data.num_feat:
        decl = declaration.get(names[j])
        if decl is not None and is_numeric_declaration(decl):
            kind, lo, hi = decl
            if not lo < hi:
                raise ValueError(f"{names[j]}: declared bounds must satisfy low < high, got {decl}")
            low[j], high[j] = float(lo), float(hi)
            integer[j] = kind == "int"
            declared[j] = True
        else:
            low[j], high[j] = float(X_ref[:, j].min()), float(X_ref[:, j].max())
            integer[j] = bool(np.all(np.mod(X_ref[:, j], 1) == 0))
            fallback.append(names[j])

    for j in data.cat_feat:
        codebook = [str(c) for c in data.categories.get(j, [])]
        decl = declaration.get(names[j])
        if decl is not None and not is_numeric_declaration(decl):
            levels = [str(v) for v in decl]
            missing = [lv for lv in levels if lv not in codebook]
            if missing:
                unrepresentable[names[j]] = missing
                codes[j] = np.arange(len(codebook), dtype=np.float64)
                fallback.append(names[j])
            else:
                codes[j] = np.asarray(sorted(codebook.index(lv) for lv in levels), dtype=np.float64)
                declared[j] = True
        else:
            codes[j] = np.arange(len(codebook), dtype=np.float64)
            fallback.append(names[j])

    domain = PublicDomain(
        feature_names=names, cat_feat=list(data.cat_feat), num_feat=list(data.num_feat),
        low=low, high=high, integer=integer, codes=codes, declared=declared,
        unrepresentable=unrepresentable,
    )

    if warn:
        if fallback:
            warnings.warn(
                f"{data.name}: no public domain declared for {fallback}; using the "
                "observed range/codebook, which the privacy guarantee does not cover. "
                "Declare them in dataloader/registry.py.",
                stacklevel=2,
            )
        if unrepresentable:
            warnings.warn(
                f"{data.name}: declared levels {unrepresentable} are not in the pickled "
                "codebook; rebuild the dataset artifact for the declaration to take effect.",
                stacklevel=2,
            )
        for problem in domain.check(X_ref, "X_train"):
            warnings.warn(f"{data.name}: {problem} -- the declaration is wrong, fix it", stacklevel=2)

    return domain

"""Split a total privacy budget over a run of Q explanations.

One DP-NICE explanation is ``eps0``-DP with ``eps0 = eps_sel + eps_cf``
(Theorem 1). Every explanation can select any training record, so a run of Q
explanations is a composition of Q such mechanisms over the same data. Given a
total budget for the whole run, these functions return the ``eps0`` each
explanation may spend.

``basic``
    Sequential composition: Q explanations at ``eps0`` cost ``Q * eps0``, so
    ``eps0 = eps_total / Q``. The run is ``eps_total``-DP (pure).

``zcdp``
    Zero-concentrated DP (Bun & Steinke, TCC 2016). A pure ``eps0``-DP
    mechanism is ``eps0**2 / 2``-zCDP (Prop. 1.4); zCDP composes additively, so
    Q explanations are ``rho = Q * eps0**2 / 2``-zCDP (Lemma 2.3); and
    ``rho``-zCDP implies ``(rho + 2 sqrt(rho ln(1/delta)), delta)``-DP
    (Prop. 1.3). Solving that last expression for ``rho`` at ``eps_total``
    gives ``rho = (sqrt(L + eps_total) - sqrt(L))**2`` with ``L = ln(1/delta)``,
    hence ``eps0 = sqrt(2 rho / Q)``. The run is ``(eps_total, delta)``-DP.

    The per-explanation budget grows like ``1/sqrt(Q)`` instead of ``1/Q``, but
    for small Q the basic bound is the larger one. Both bounds hold for the
    same mechanism, so ``zcdp`` returns whichever allows more per explanation;
    the guarantee is ``(eps_total, delta)``-DP either way (pure DP implies it).

Treating each explanation as a single ``eps0``-DP mechanism before converting
is conservative: converting its parts separately would give a smaller ``rho``,
since a sum of squares is at most the square of the sum.
"""
from __future__ import annotations

import math
from typing import Optional

ACCOUNTANTS = ("basic", "zcdp")


def _check(eps_total: float, Q: int, accounting: str, delta: Optional[float]) -> None:
    if not eps_total > 0:
        raise ValueError(f"total epsilon must be positive, got {eps_total}")
    if int(Q) < 1:
        raise ValueError(f"the number of explanations Q must be >= 1, got {Q}")
    if accounting not in ACCOUNTANTS:
        raise ValueError(f"accounting must be one of {ACCOUNTANTS}, got {accounting!r}")
    if accounting == "zcdp" and not (delta is not None and 0 < delta < 1):
        raise ValueError(f"zcdp accounting needs 0 < delta < 1, got {delta}")


def per_query_epsilon(eps_total: float, Q: int, accounting: str = "basic",
                      delta: Optional[float] = None) -> float:
    """The ``eps0`` each of Q explanations may spend within ``eps_total``."""
    _check(eps_total, Q, accounting, delta)
    basic = eps_total / Q
    if accounting == "basic":
        return basic
    L = math.log(1.0 / delta)
    rho = (math.sqrt(L + eps_total) - math.sqrt(L)) ** 2
    return max(basic, math.sqrt(2.0 * rho / Q))


def total_epsilon(eps0: float, Q: int, accounting: str = "basic",
                  delta: Optional[float] = None) -> float:
    """Inverse of :func:`per_query_epsilon`: what Q explanations at ``eps0`` cost."""
    _check(eps0, Q, accounting, delta)
    basic = Q * eps0
    if accounting == "basic":
        return basic
    rho = Q * eps0 ** 2 / 2.0
    return min(basic, rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta)))

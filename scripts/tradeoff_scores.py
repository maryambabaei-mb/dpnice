"""Weighted utility / privacy scores and the Pareto front, shared by the trade-off plots.

Metric groups (as in the paper table):
  utility  Coverage ↑, d_prox ↓, d_plaus ↓
  privacy  d_min ↑, M_0 ↑, M_1 ↓, Ensemble MIA AUC ↓, Ensemble MIA TPR@1%FPR ↓,
           cf-distance MIA AUC ↓, cf-distance MIA TPR@1%FPR ↓, AIA success ↓

Candidates, per dataset x model: NICE and DP-NICE at every k and eps_tot. Each
metric is mapped to [0, 1], 1 = best, by one of two normalisations:

  minmax  min-max over the candidates: 1 = best candidate, 0 = worst (a metric
          equal for all candidates scores 1). Ranks candidates, but stretches
          tiny differences (e.g. coverage 99.5 vs 100 %) to the full range.
  fixed   a fixed scale that does not depend on the other candidates:
            Coverage, M_0          v / 100
            M_1                    1 - v / 100
            AUC (ens., cf-dist.)   1 - 2 |v - 0.5|        (0.5 = chance -> 1)
            TPR@1%FPR              1 - max(0, v - 0.01) / 0.99   (0.01 = chance -> 1)
            AIA success            1 - 2 max(0, v - 0.5)  (binary secret, 0.5 = chance)
            d_prox, d_plaus        v_NICE / v, capped at 1   (NICE = 1)
            d_min                  1 - v_NICE / v, clipped to [0, 1]  (NICE = 0:
                                   the share of the distance to the training data
                                   added beyond NICE's)
          all clipped to [0, 1].
A metric enters only if every candidate has it (e.g. AIA: RF on adult,
acs_income, compas, and only once it exists at every k).

  utility score  S_U = sum_m w_m * norm_m   over the utility metrics,  sum w = 1
  privacy score  S_P = sum_m w_m * norm_m   over the privacy metrics,  sum w = 1

Default weights are equal within each group; weights of metrics that are not
available are dropped and the rest rescaled to sum to 1. A candidate is on the
Pareto front if no other candidate has S_U and S_P both >= and one >.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# (column, short label, higher is better)
UTILITY = [("coverage_pct", "Coverage", True),
           ("proximity", "d_prox", False),
           ("avg_dist_knn", "d_plaus", False)]
PRIVACY = [("min_dist_train", "d_min", True),
           ("m0_pct", "M_0", True),
           ("m1_pct", "M_1", False),
           ("ens_auc", "Ens. AUC", False),
           ("ens_tpr01", "Ens. TPR@1%", False),
           ("cfd_auc", "cf-dist. AUC", False),
           ("cfd_tpr01", "cf-dist. TPR@1%", False),
           ("aia_all_success", "AIA", False)]


def parse_weights(text: str | None) -> dict:
    """'coverage_pct=0.5,proximity=0.25' -> {col: w}."""
    out = {}
    for part in (text or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def weights_for(group, available, given: dict) -> dict:
    """Weights of the group's available metrics, rescaled to sum to 1. A group none of
    whose metrics is named in ``given`` gets equal weights; otherwise unnamed ones get 0."""
    cols = [c for c, _, _ in group if c in available]
    named = any(c in given for c, _, _ in group)
    raw = {c: (given.get(c, 0.0) if named else 1.0) for c in cols}
    s = sum(raw.values())
    if s <= 0:
        raise SystemExit(f"weights for {cols} sum to 0")
    return {c: w / s for c, w in raw.items()}


def _isnum(v):
    try:
        return not math.isnan(float(v))
    except (TypeError, ValueError):
        return False


CHANCE = {"ens_auc": 0.5, "cfd_auc": 0.5, "ens_tpr01": 0.01, "cfd_tpr01": 0.01,
          "aia_all_success": 0.5}


def fixed_norm(col, v, nice):
    """Fixed-scale [0, 1] score (1 = best) of the values v; nice = NICE's value."""
    if col in ("coverage_pct", "m0_pct"):
        n = v / 100
    elif col == "m1_pct":
        n = 1 - v / 100
    elif col in ("ens_auc", "cfd_auc"):
        n = 1 - 2 * np.abs(v - 0.5)
    elif col in ("ens_tpr01", "cfd_tpr01"):
        n = 1 - np.maximum(0, v - 0.01) / 0.99
    elif col == "aia_all_success":
        n = 1 - 2 * np.maximum(0, v - 0.5)
    elif col in ("proximity", "avg_dist_knn"):
        n = nice / v
    elif col == "min_dist_train":
        n = 1 - nice / v
    else:
        raise KeyError(col)
    return np.clip(n, 0, 1)


def scores(cands: pd.DataFrame, w_util: dict | None = None, w_priv: dict | None = None,
           norm: str = "minmax"):
    """cands: one row per candidate (NICE included, kind == "NICE"). Returns (frame
    with S_U, S_P, pareto, norm_<col> columns), utility weights, privacy weights."""
    if norm not in ("minmax", "fixed"):
        raise ValueError(norm)
    c = cands.copy()
    avail = {col for col, _, _ in UTILITY + PRIVACY
             if col in c and c[col].map(_isnum).all()}
    wu = weights_for(UTILITY, avail, w_util or {})
    wp = weights_for(PRIVACY, avail, w_priv or {})
    for group, w, name in ((UTILITY, wu, "S_U"), (PRIVACY, wp, "S_P")):
        total = np.zeros(len(c))
        for col, _, up in group:
            if col not in w:
                continue
            v = c[col].astype(float).to_numpy()
            if norm == "fixed":
                nice = float(c.loc[c["kind"] == "NICE", col].iloc[0])
                n = fixed_norm(col, v, nice)
            else:
                lo, hi = v.min(), v.max()
                n = (np.ones_like(v) if hi == lo
                     else ((v - lo) / (hi - lo) if up else (hi - v) / (hi - lo)))
            c["norm_" + col] = n
            total += w[col] * n
        c[name] = total
    u, p = c["S_U"].to_numpy(), c["S_P"].to_numpy()
    c["pareto"] = [not any((u[j] >= u[i]) and (p[j] >= p[i]) and ((u[j] > u[i]) or (p[j] > p[i]))
                           for j in range(len(c)) if j != i) for i in range(len(c))]
    return c, wu, wp


def label(col):
    return {c: l for c, l, _ in UTILITY + PRIVACY}[col]


def weights_text(wu, wp):
    f = lambda w: ", ".join(f"{label(c)} {v:.2g}" for c, v in w.items())
    return f"utility: {f(wu)}  |  privacy: {f(wp)}"

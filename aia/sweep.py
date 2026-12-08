"""Sweep the guess: run the bounce once per candidate value and rank the replies.

The two-hop attack reads a value only when hop 2 happens to move the sensitive
slot, which on compas is 0–12% of queries. Everything else — the overwhelming
majority — is thrown away, and with it the attack's yield.

But the unchanged case is not silent. The guess the attacker submits is written
into the pivot ``cf1`` and survives hop 1 untouched, so ``cf1`` is the target's
record *with one attribute replaced by the guess*. When the guess happens to be
the true value, ``cf1`` sits closer to the target's own training record than it
does under any other guess, and hop 2 — which is looking for exactly that
neighbourhood — has less to put back. So::

    for v in domain(sensitive):
        cf1 = hop1(x with sensitive := v)
        cf2 = hop2(cf1)
        score(v) = (how many features cf2 changed, how far it moved)

    inferred = argmin score

Every candidate is scored, so every target produces an answer; nothing depends
on the sensitive slot being touched. The truth is never submitted and never
read — the attacker enumerates the domain, which is public schema knowledge.

Cost is ``|domain| x 2`` queries per target, or ``|domain| x (2 + |hop 1's
changes|)`` when hop 2 is locked as well (:func:`aia.twohop.two_hop_attack`).
For a categorical attribute that is a dozen queries; for a numeric one
:func:`candidate_values` bins the column first.

Four rankings are computed from the same queries, because which tell is
strongest is an empirical question and re-running the sweep to find out would
cost the queries again:

``changes``      fewest features for hop 2 to fix, then shortest distance
``distance``     shortest HEOM distance, then fewest features
``retention``    most of the target left standing in the pivot after hop 1
``consistency``  candidates the locked hop 2 votes back for themselves — a
                 fixed point of the read — then ``changes``. Needs
                 ``hop2_lock``; without it this falls back to ``changes``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .twohop import LOCK_SET_STRATEGIES, two_hop_attack

#: Ranking keys, applied to one candidate's row. Lower sorts first.
RANKINGS = ("changes", "distance", "retention", "consistency")

_BIG = float("inf")


def candidate_values(
    X_train: np.ndarray,
    sensitive: int,
    cat_feat: Sequence[int] = (),
    max_candidates: int = 12,
) -> np.ndarray:
    """The domain the attacker enumerates for the sensitive attribute.

    A categorical column is its own domain — the codes actually present in the
    reference data, which is what the schema would tell an attacker anyway. A
    numeric column with more distinct values than ``max_candidates`` is binned
    to quantiles and represented by the bin medians, so the sweep stays cheap
    and each candidate still names a real region of the column. Score such a
    sweep with ``--tolerance``: the answer is a bin, not a value.
    """
    column = np.asarray(X_train[:, sensitive], dtype=np.float64)
    unique = np.unique(column)
    if sensitive in set(int(c) for c in cat_feat) or unique.size <= max_candidates:
        return unique[:max_candidates] if unique.size > max_candidates else unique

    quantiles = np.linspace(0.0, 1.0, max_candidates + 1)
    edges = np.unique(np.quantile(column, quantiles))
    bins = np.clip(np.digitize(column, edges[1:-1], right=True), 0, len(edges) - 2)
    medians = [
        float(np.median(column[bins == b]))
        for b in range(len(edges) - 1) if np.any(bins == b)
    ]
    return np.unique(np.asarray(medians, dtype=np.float64))


def _sort_keys(row: Dict[str, Any]) -> Dict[str, tuple]:
    """One sort key per ranking. Unscorable candidates sort last everywhere."""
    if not row["scored"]:
        return {name: (1, _BIG, _BIG) for name in RANKINGS}

    changes = float(row["n_changed_hop2"])
    distance = float(row["hop2_distance"])
    retention = float(row["retention"] if row["retention"] is not None else 0.0)
    # A candidate the locked hop 2 votes straight back for is a fixed point of
    # the read; one it overwrites has been contradicted by the explainer.
    fixed = 0 if row["locked_agrees"] else 1
    return {
        "changes": (0, changes, distance),
        "distance": (0, distance, changes),
        "retention": (0, -retention, changes),
        "consistency": (0, fixed, changes),
    }


def sweep_guess(
    explainer,
    x: np.ndarray,
    sensitive: int,
    n_features: int,
    candidates: Sequence[float],
    explain_kwargs: Optional[Dict[str, Any]] = None,
    hop2_lock: bool = False,
    rank: str = "changes",
    lock_sets: str = "paired",
) -> Dict[str, Any]:
    """Bounce once per candidate and return the best-scoring value.

    ``inferred`` is the winner under ``rank``; ``inferred_by`` carries the
    winner under every ranking, so one sweep can be scored four ways.
    ``margin`` is the gap between the winner and the runner-up on the primary
    ranking's first key — near zero means the sweep could not separate them,
    which is the honest read on a target sitting between two candidates.
    """
    if rank not in RANKINGS:
        raise ValueError(f"unknown ranking {rank!r}; expected one of {RANKINGS}")

    rows: List[Dict[str, Any]] = []
    n_queries = 0

    for value in candidates:
        outcome = two_hop_attack(
            explainer, x, sensitive, n_features, guess=float(value),
            explain_kwargs=explain_kwargs, hop2_lock=hop2_lock,
            lock_sets=lock_sets,
        )
        n_queries += 1 + int(outcome["hop2"]) + outcome["n_lock_sets"]

        locked_vote = outcome["inferred_locked"]
        rows.append({
            "candidate": float(value),
            # Scorable means hop 2 came back with something to measure. A
            # candidate whose hop 1 could not flip the class at all tells us
            # nothing and must not be allowed to win by default.
            "scored": bool(outcome["hop2"]),
            "hop1": outcome["hop1"],
            "hop2": outcome["hop2"],
            "retention": outcome["retention"],
            "n_changed_hop2": outcome["n_changed_hop2"],
            "hop2_distance": outcome["hop2_distance"],
            "sensitive_changed": outcome["sensitive_changed"],
            "read": outcome["inferred"],           # the plain two-hop answer
            "locked_vote": locked_vote,
            "locked_agreement": outcome["locked_agreement"],
            "locked_agrees": bool(
                locked_vote is not None and np.isclose(locked_vote, float(value))
            ),
            # kept so the evaluator can ask which training row the winning
            # bounce actually drew from; never read by the ranking
            "cf1": outcome["cf1"],
            "cf2": outcome["cf2"],
        })

    keys = [_sort_keys(row) for row in rows]
    inferred_by: Dict[str, Optional[float]] = {}
    for name in RANKINGS:
        order = sorted(range(len(rows)), key=lambda i: keys[i][name])
        best = order[0] if order and rows[order[0]]["scored"] else None
        inferred_by[name] = None if best is None else rows[best]["candidate"]

    order = sorted(range(len(rows)), key=lambda i: keys[i][rank])
    scored = [i for i in order if rows[i]["scored"]]
    margin = 0.0
    if len(scored) >= 2:
        first, second = keys[scored[0]][rank], keys[scored[1]][rank]
        margin = float(second[1] - first[1])

    winner = rows[scored[0]] if scored else None
    return {
        "rank": rank,
        "n_candidates": len(rows),
        "n_scored": len(scored),
        "n_queries": n_queries,
        "inferred": None if winner is None else winner["candidate"],
        "inferred_by": inferred_by,
        "margin": margin,
        # What the locked read said at the winning candidate — an independent
        # answer from the same queries, and the one that used the sensitive
        # slot rather than the shape of the reply.
        "inferred_locked": None if winner is None else winner["locked_vote"],
        "locked_agreement": 0.0 if winner is None else winner["locked_agreement"],
        "winner_changed": None if winner is None else winner["sensitive_changed"],
        "cf1": None if winner is None else winner["cf1"],
        "cf2": None if winner is None else winner["cf2"],
        "candidates": rows,
    }

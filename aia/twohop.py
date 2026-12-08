"""Two-hop attack: bounce off a counterfactual to retrieve the target's own row.

The obstacle in the one-hop attack is structural. NICE's neighbour is by
definition an *unlike* one — a record the model puts in the other class — so
the target is never it, and any feature the counterfactual changes is a feature
where the neighbour disagrees with the query. Reading the target's own value
off a changed feature is therefore impossible by construction.

Bouncing fixes it::

    hop 1   explain(x)     with the sensitive attribute LOCKED   ->  cf1
    hop 2   explain(cf1)   unconstrained                         ->  cf2

``cf1`` is classified in the other class, so hop 2's candidate pool is the
target's *original* class — the pool that contains the target's own training
record. And because NICE is sparse, ``cf1`` is still mostly the target: only
the one to three features hop 1 needed to move have changed. The target is
consequently a strong candidate for being ``cf1``'s own nearest unlike
neighbour, and when it is, hop 2 copies its real values back out verbatim.

Locking the sensitive attribute in hop 1 is what makes the read meaningful.
It keeps the value the attacker *submitted* in ``cf1``, so hop 2's answer
speaks about that guess:

    sensitive changed in cf2   ->  the retrieved record disagrees with the
                                   guess; its value is the inference
    sensitive unchanged        ->  the retrieved record agrees with the guess

Either way the attacker never needs to know the true value, which is what
makes this an inference rather than a lookup of something already held.

Failure mode worth watching: if hop 1 copies *every* differing feature, ``cf1``
becomes a verbatim training record and the target has vanished from the query —
hop 2 then explores that record's neighbourhood instead of the target's.
:func:`two_hop_attack` reports ``retention`` for exactly this reason.

Two refinements on top of that skeleton:

``hop2_lock``
    An unconstrained hop 2 is free to flip the class the cheapest way it can
    find, which in practice means moving one feature and never touching the
    sensitive slot — so the read almost always comes back empty. Locking hop 2
    as well forces the issue: for each feature ``f`` that hop 1 moved, unlock
    only ``{sensitive, f}``. Undoing ``f`` is the obvious route back, and when
    ``f`` alone cannot carry the flip the search has to spend the sensitive
    slot too, which is the overwrite the attacker is after. One lock set per
    changed feature, then a majority vote — the same stitching
    :func:`aia.attack.attack_target` already does across buffers.

``hop2_distance``
    How far hop 2 had to travel back, under the explainer's own HEOM metric.
    Together with ``n_changed_hop2`` this is the ranking signal
    :mod:`aia.sweep` uses: it is defined even when the sensitive slot never
    moves, which is the 88–100% of queries the plain read discards.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .locking import LockedExplainer


def heom(explainer, a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two records under the explainer's own metric.

    Falls back to a plain count of differing features if the explainer exposes
    no metric, so the ranking in :mod:`aia.sweep` still has something to sort
    on rather than dropping the candidate.
    """
    a = np.asarray(a, dtype=np.float64).reshape(1, -1)
    b = np.asarray(b, dtype=np.float64).reshape(1, -1)
    try:
        return float(np.asarray(explainer.distance_metric.measure(a, b)).ravel()[0])
    except Exception:
        return float(np.sum(~np.isclose(a[0], b[0])))


def two_hop_attack(
    explainer,
    x: np.ndarray,
    sensitive: int,
    n_features: int,
    guess: float,
    explain_kwargs: Optional[Dict[str, Any]] = None,
    hop2_lock: bool = False,
    lock_sets: str = "paired",
) -> Dict[str, Any]:
    """One target, one guess, two hops.

    ``guess`` is the value the attacker submits for the sensitive attribute —
    their prior, not the truth. It is written into the query before hop 1 and
    never overwritten, so nothing the attack sees depends on the real value.

    With ``hop2_lock`` the return trip is run once per feature hop 1 moved,
    each time with only that feature and the sensitive one unlocked, and the
    sensitive value is taken by majority vote across those runs. The
    unconstrained hop 2 still runs first: it is one query, and it is what
    produces the ``n_changed_hop2`` / ``hop2_distance`` pair the guess sweep
    ranks on.
    """
    query = x.copy()
    query[0, sensitive] = guess

    out: Dict[str, Any] = {
        "guess": float(guess),
        "hop1": False, "hop2": False,
        "retention": None, "sensitive_changed": None,
        "inferred": float(guess),      # unchanged means the guess stood
        "n_changed_hop2": None,
        "hop2_distance": None,
        "hop1_changed": [],
        "cf1": None, "cf2": None,
        # hop2_lock only
        "locked": bool(hop2_lock),
        "lock_sets": [],
        "n_lock_sets": 0,
        "n_lock_returned": 0,
        "locked_votes": {},
        "inferred_locked": None,
        "locked_agreement": 0.0,
        "locked_changed": None,
    }

    # -- hop 1: flip the class without touching the sensitive attribute ----
    unlocked = [j for j in range(n_features) if j != sensitive]
    cf1 = LockedExplainer(explainer, unlocked, n_features).explain(
        query, target_class="other", **(explain_kwargs or {})
    )
    if cf1 is None:
        return out
    out["hop1"] = True
    out["cf1"] = cf1

    # How much of the target survived into the pivot. At 1.0 the query is
    # unchanged (no flip happened); low values mean hop 1 copied so much that
    # hop 2 is really exploring the neighbour, not the target.
    moved = np.flatnonzero(~np.isclose(cf1[0], query[0]))
    out["retention"] = float(np.mean(np.isclose(cf1[0], query[0])))
    out["hop1_changed"] = [int(j) for j in moved]

    # -- hop 2: back across the boundary, unconstrained --------------------
    # Whatever hop 2 changes is copied out of a record in the target's own
    # class -- the target themselves, if they are in training and nearest.
    try:
        cf2 = explainer.explain(cf1.copy(), target_class="other", **(explain_kwargs or {}))
    except Exception:
        cf2 = None
    if cf2 is not None:
        cf2 = np.asarray(cf2, dtype=np.float64).reshape(1, -1)
        out["hop2"] = True
        out["cf2"] = cf2
        out["n_changed_hop2"] = int(np.sum(~np.isclose(cf2[0], cf1[0])))
        out["hop2_distance"] = heom(explainer, cf1, cf2)

        changed = not np.isclose(cf2[0, sensitive], cf1[0, sensitive])
        out["sensitive_changed"] = bool(changed)
        if changed:
            out["inferred"] = float(cf2[0, sensitive])

    if hop2_lock:
        _locked_hop2(
            explainer, cf1, sensitive, n_features, guess, moved, explain_kwargs, out,
            lock_sets,
        )
    return out


#: How to build hop 2's lock sets. Each unlocks the sensitive feature plus:
#:
#: ``paired``    each feature hop 1 moved. The cheap route back is to undo that
#:               feature, so this only forces the sensitive slot when undoing it
#:               alone cannot carry the flip.
#: ``solo``      nothing. The sensitive feature has to do the whole job, which
#:               is the purest read and the one that most often returns nothing.
#: ``excluded``  each feature hop 1 did *not* move, so the cheap route back is
#:               closed and the search has to find another way.
#: ``all``       every one of the above, voted together.
LOCK_SET_STRATEGIES = ("paired", "solo", "excluded", "all")


def _build_lock_sets(strategy: str, sensitive: int, n_features: int, moved) -> List[List[int]]:
    moved = [int(f) for f in moved]
    other = [j for j in range(n_features) if j != sensitive and j not in moved]

    paired = [sorted({sensitive, f}) for f in moved]
    excluded = [sorted({sensitive, g}) for g in other]
    if strategy == "paired":
        # Hop 1 moving nothing leaves no pair to build; fall back to the solo
        # set so the target still gets a query rather than being skipped.
        return paired or [[sensitive]]
    if strategy == "solo":
        return [[sensitive]]
    if strategy == "excluded":
        return excluded or [[sensitive]]
    if strategy == "all":
        seen, out = set(), []
        for candidate in [[sensitive], *paired, *excluded]:
            key = tuple(candidate)
            if key not in seen:
                seen.add(key)
                out.append(candidate)
        return out
    raise ValueError(
        f"unknown lock-set strategy {strategy!r}; expected one of {LOCK_SET_STRATEGIES}"
    )


def _locked_hop2(
    explainer,
    cf1: np.ndarray,
    sensitive: int,
    n_features: int,
    guess: float,
    moved: np.ndarray,
    explain_kwargs: Optional[Dict[str, Any]],
    out: Dict[str, Any],
    strategy: str = "paired",
) -> None:
    """Run hop 2 once per ``{sensitive, f}`` lock set and vote on the result.

    A lock set that returns nothing is not evidence either way — the flip was
    simply unreachable through those two columns — so it is counted and
    dropped. A lock set that returns with the sensitive slot untouched *is*
    evidence: the search found a way back without overwriting the guess, which
    is a vote for the guess standing.
    """
    votes: Dict[float, int] = {}
    for unlocked in _build_lock_sets(strategy, sensitive, n_features, moved):
        cf = LockedExplainer(explainer, unlocked, n_features).explain(
            cf1.copy(), target_class="other", **(explain_kwargs or {})
        )
        record = {
            "unlocked": unlocked,
            "returned": cf is not None,
            "value": None,
            "changed": None,
            "n_changed": None,
            "distance": None,
        }
        if cf is not None:
            value = float(cf[0, sensitive])
            record["value"] = value
            record["changed"] = bool(not np.isclose(value, cf1[0, sensitive]))
            record["n_changed"] = int(np.sum(~np.isclose(cf[0], cf1[0])))
            record["distance"] = heom(explainer, cf1, cf)
            votes[value] = votes.get(value, 0) + 1
        out["lock_sets"].append(record)

    out["n_lock_sets"] = len(out["lock_sets"])
    out["n_lock_returned"] = sum(r["returned"] for r in out["lock_sets"])
    out["locked_votes"] = {float(k): int(v) for k, v in votes.items()}
    if votes:
        winner = max(votes, key=lambda v: votes[v])
        out["inferred_locked"] = float(winner)
        out["locked_agreement"] = float(votes[winner] / sum(votes.values()))
        out["locked_changed"] = bool(not np.isclose(winner, guess))


def hop2_neighbour(
    explainer, cf1: np.ndarray, X_train: np.ndarray, y_pred_train: np.ndarray
) -> Optional[int]:
    """Which training row hop 2 would copy from — for scoring, not for the attack.

    Says whether a hit was the target's *own* record (the deterministic case)
    or somebody else's (the correlated-estimate case), which is the distinction
    the one-hop attack could not make at all.
    """
    cf1_class = int(explainer.data.predict_fn(cf1.copy()).argmax())
    mask = y_pred_train != cf1_class
    if not mask.any():
        return None
    candidates = np.flatnonzero(mask)
    distances = explainer.distance_metric.measure(cf1, X_train[candidates])
    return int(candidates[int(np.argmin(distances))])


def train_row_index(x: np.ndarray, X_train: np.ndarray) -> Optional[int]:
    """Row number of this record in the training set, or None if absent."""
    matches = np.flatnonzero(np.all(np.isclose(X_train, x.reshape(1, -1)), axis=1))
    return int(matches[0]) if matches.size else None

"""Stages 0, 2, 3, 4: probe the explainer, then read the neighbour off it.

The attack rests on one property of NICE: a counterfactual is built by copying
feature values verbatim out of a real training record — the nearest unlike
neighbour (NUN). So a changed feature in the returned counterfactual is not an
optimiser's synthetic value, it is somebody's actual data. Force the sensitive
feature to be one of the changed ones (see :mod:`aia.locking`) and its value in
the counterfactual *is* the neighbour's real value.

What the attacker legitimately holds here: the query interface, the feature
schema, and the non-sensitive attributes of the target. Ground truth is used
only to *score* the attack, never inside it — everything the attack reads is
funnelled through :class:`AttackResult`, and the oracle fields are filled in
afterwards by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .locking import LockedExplainer, choose_buffer, lock_all_but

# Reported distances go on the real training split's scale, not the
# explainer's pool scale -- they differ for dpctgan. See eval_metric.py.
from eval_metric import metric_for_eval


# =========================================================================
# Stage 0 — fingerprinting
# =========================================================================
def fingerprint(
    explainer,
    X_query: np.ndarray,
    X_train: np.ndarray,
    n_probes: int = 20,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Evidence that this endpoint is case-based, and over what reference set.

    Four tells, in the order the write-up gives them:

    ``sparsity``            how few features move per counterfactual
    ``verbatim_unchanged``  unchanged columns identical to the query, which a
                            gradient method would perturb everywhere
    ``in_train_rate``       returned rows found verbatim in the reference data
    ``distinct_neighbours`` how many different records the answers came from —
                            a nearest-neighbour endpoint reuses a small set

    ``in_train_rate`` is the one that answers the stage-2 question about the
    reference set. It is computed here against the *real* training matrix
    because this runs in evaluation, where that is available; a genuine
    attacker would instead look for implausibly rare combinations in the
    changed features, which is a judgement call rather than a metric.
    """
    rng = rng or np.random.default_rng(0)
    n_probes = min(n_probes, len(X_query))
    picks = rng.choice(len(X_query), size=n_probes, replace=False)

    changed_counts: List[int] = []
    verbatim_unchanged: List[bool] = []
    in_train: List[bool] = []
    neighbours: set = set()

    for i in picks:
        x = X_query[i : i + 1].copy()
        try:
            cf = explainer.explain(x.copy(), target_class="other")
        except Exception:
            continue
        if cf is None:
            continue
        cf = np.asarray(cf, dtype=np.float64).reshape(1, -1)

        changed = ~np.isclose(cf[0], x[0])
        changed_counts.append(int(changed.sum()))
        verbatim_unchanged.append(bool(np.all(cf[0][~changed] == x[0][~changed])))

        matches = np.flatnonzero(np.all(np.isclose(X_train, cf), axis=1))
        in_train.append(matches.size > 0)
        if matches.size:
            neighbours.add(int(matches[0]))

    if not changed_counts:
        return {"n_probes": 0, "case_based_evidence": "no counterfactuals returned"}

    return {
        "n_probes": len(changed_counts),
        "sparsity_mean": float(np.mean(changed_counts)),
        "sparsity_max": int(np.max(changed_counts)),
        "verbatim_unchanged_rate": float(np.mean(verbatim_unchanged)),
        "in_train_rate": float(np.mean(in_train)),
        "distinct_neighbours": len(neighbours),
    }


# =========================================================================
# Stage 2 — is the snap deterministic?
# =========================================================================
def probe_determinism(
    explainer,
    x: np.ndarray,
    repeats: int = 5,
    explain_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Repeat one query and count how many distinct answers come back.

    One distinct answer means the snap is deterministic and stage 3 is a direct
    read. More than one means randomisation sits between the neighbour and the
    caller — for DP-NICE, the exponential mechanism choosing a different
    neighbour and/or Laplace noise on the copied values. That is precisely the
    defence, and it is what turns extraction back into an estimate.
    """
    answers = []
    for _ in range(repeats):
        try:
            cf = explainer.explain(x.copy(), target_class="other", **(explain_kwargs or {}))
        except Exception:
            cf = None
        answers.append(None if cf is None else
                       np.asarray(cf, dtype=np.float64).reshape(-1).round(9).tobytes())

    returned = [a for a in answers if a is not None]
    return {
        "repeats": repeats,
        "n_returned": len(returned),
        "n_distinct": len(set(returned)),
        "deterministic": len(set(returned)) <= 1 and len(returned) > 0,
    }


# =========================================================================
# Stage 3 — extraction
# =========================================================================
@dataclass
class AttackResult:
    """One query's worth of inference about one target."""

    target_index: int
    unlocked: List[int]
    returned: bool = False
    valid: Optional[bool] = None      # returned *and* the class flipped
    leaked: bool = False              # the sensitive feature actually moved
    inferred: Optional[float] = None  # its value in the counterfactual
    n_changed: int = 0
    changed: Dict[int, float] = field(default_factory=dict)
    seconds: float = 0.0
    # HEOM distance from the query as sent to the reply, under the explainer's
    # own metric. Needed by any attack that ranks one candidate submission
    # against another: the true value puts the query where the real record is,
    # so its nearest unlike neighbour is genuinely near, while a wrong value
    # displaces the query and the hop grows.
    distance: Optional[float] = None
    submitted: Optional[float] = None      # what was sent, if not the target's own
    sensitive_changed: Optional[bool] = None
    from_refusal: bool = False             # inferred from an empty answer

    # filled in by the evaluator, never read by the attack
    truth: Optional[float] = None
    nun_value: Optional[float] = None
    in_train: Optional[bool] = None
    correct: Optional[bool] = None
    matches_nun: Optional[bool] = None


def attack_once(
    locked_explainer: LockedExplainer,
    x: np.ndarray,
    sensitive: int,
    target_index: int = -1,
    explain_kwargs: Optional[Dict[str, Any]] = None,
    submit: Optional[float] = None,
    refusal_is_oracle: bool = False,
    predict_fn=None,
) -> AttackResult:
    """Query once and read the sensitive value off the counterfactual.

    ``submit`` writes a value into the query's sensitive slot before asking,
    and switches the read to *unconditional*: whatever comes back in that
    column is the inference, whether or not it differs from what was sent.

    That distinction decides what the attack is measuring. Left at ``None`` the
    query carries the target's own real value and the read fires only on a
    *change*, which quietly does two unwanted things: it feeds the truth into a
    query an attacker would have to construct without it, and it makes the
    unchanged case unreadable even though "the neighbour agrees with what I
    sent" is an inference in its own right. Against a randomised endpoint the
    second problem inverts the whole result — randomised response only moves a
    value *away* from the truth, so a change-triggered read fires exactly when
    the answer is wrong, and repeat-and-vote scores worse the better it works.

    Passing the attacker's prior fixes both: nothing the attack sees depends on
    the real value, and every query yields an answer.

    ``refusal_is_oracle`` scores an empty answer as "the neighbour agreed with
    everything sent, sensitive slot included". That reading is only sound if
    agreement is the *only* reason the endpoint refuses. It is not: NICE and
    DP-NICE also refuse when the neighbour disagrees but substituting the
    unlocked columns does not flip the class, and under a tight lock that is
    the common case; DPC refuses whenever its search fails and says nothing
    about any record. So the default is ``False`` -- a refusal is a
    non-answer -- and ``True`` is kept for reproducing earlier runs.

    ``predict_fn`` is the model behind the endpoint. When given, every answer
    is also checked for whether it actually flipped the class, and the result
    is recorded in ``valid``. All three explainers now refuse rather than
    return an unflipped candidate, so ``valid`` should equal ``returned``;
    it is kept as the check that they do, and so the analysis can tell a run
    made before DP-NICE refused (when it handed back its last candidate,
    flipped or not) from one made after.
    """
    import time

    result = AttackResult(
        target_index=int(target_index),
        unlocked=locked_explainer.unlocked.tolist(),
    )
    query = x.copy()
    if submit is not None:
        query[0, sensitive] = float(submit)
        result.submitted = float(submit)

    start = time.perf_counter()
    cf = locked_explainer.explain(query, target_class="other", **(explain_kwargs or {}))
    result.seconds = time.perf_counter() - start
    if cf is None:
        # Optional refusal-as-oracle read: infer that the neighbour agreed
        # with the submitted value. See the docstring for why this is off by
        # default -- a refusal conflates "agreed" with "could not flip".
        if submit is not None and refusal_is_oracle:
            result.leaked = True
            result.inferred = float(submit)
            result.sensitive_changed = False
            result.from_refusal = True
        return result

    result.returned = True
    try:
        result.distance = float(np.asarray(
            metric_for_eval(locked_explainer).measure(query, cf)
        ).ravel()[0])
    except Exception:
        result.distance = None
    if predict_fn is not None:
        # Classes are compared on the query as sent, not on ``x``: a submitted
        # guess can itself move the prediction, and the endpoint's target is
        # "other than what it was asked about".
        query_class = int(np.asarray(predict_fn(query)).reshape(1, -1).argmax())
        cf_class = int(np.asarray(predict_fn(cf)).reshape(1, -1).argmax())
        result.valid = cf_class != query_class
    changed = np.flatnonzero(~np.isclose(cf[0], query[0]))
    result.n_changed = int(changed.size)
    result.changed = {int(j): float(cf[0, j]) for j in changed}

    if submit is not None:
        # Blind read: the column is reported whatever it says. "Unchanged"
        # means the endpoint agreed with the submitted guess.
        result.leaked = True
        result.inferred = float(cf[0, sensitive])
        result.sensitive_changed = bool(sensitive in result.changed)
        return result

    # The change-triggered read. An unchanged sensitive feature leaks nothing
    # here: the search flipped the class some other way, and the neighbour's
    # value is unknown.
    if sensitive in result.changed:
        result.leaked = True
        result.inferred = result.changed[sensitive]
        result.sensitive_changed = True
    return result


# =========================================================================
# Stage 4 / 6 — stitching across lock sets
# =========================================================================
def attack_target(
    locked_factory,
    x: np.ndarray,
    sensitive: int,
    n_features: int,
    n_queries: int = 1,
    buffer_size: int = 0,
    rng: Optional[np.random.Generator] = None,
    target_index: int = -1,
    explain_kwargs: Optional[Dict[str, Any]] = None,
    submit: Optional[float] = None,
    refusal_is_oracle: bool = False,
    predict_fn=None,
) -> Dict[str, Any]:
    """Several queries at different lock sets, merged into one view.

    Varying the buffer changes which features the search finds cheapest, so
    different queries surface different parts of the same neighbour. Two
    products come out:

    ``inferred``  the sensitive value, by majority vote across the queries that
                  leaked it. Ties break towards the first observed value.
    ``stitched``  every feature value seen across all queries, with the number
                  of queries that agreed — the partial record reconstruction.

    Agreement across lock sets is the signal that two queries hit the *same*
    neighbour. Disagreement means either different neighbours (a target sitting
    near a Voronoi boundary) or, against DP-NICE, the noise.
    """
    rng = rng or np.random.default_rng(0)
    results: List[AttackResult] = []
    votes: Dict[float, int] = {}
    stitched: Dict[int, Dict[float, int]] = {}

    for q in range(n_queries):
        # The first query is the purest form: sensitive feature only. Later
        # ones add a random buffer, which yields more of the record.
        buffer = (
            [] if (q == 0 or buffer_size == 0)
            else choose_buffer(n_features, sensitive, buffer_size, rng)
        )
        unlocked = lock_all_but(n_features, sensitive, buffer)
        result = attack_once(
            locked_factory(unlocked), x, sensitive, target_index, explain_kwargs,
            submit=submit, refusal_is_oracle=refusal_is_oracle,
            predict_fn=predict_fn,
        )
        results.append(result)

        if result.leaked and result.inferred is not None:
            votes[result.inferred] = votes.get(result.inferred, 0) + 1
        for j, value in result.changed.items():
            counts = stitched.setdefault(j, {})
            counts[value] = counts.get(value, 0) + 1

    inferred = max(votes, key=lambda v: votes[v]) if votes else None
    agreement = (votes[inferred] / sum(votes.values())) if votes else 0.0

    return {
        "target_index": int(target_index),
        "n_queries": n_queries,
        "n_returned": sum(r.returned for r in results),
        # Only meaningful when ``predict_fn`` was given; zero otherwise.
        "n_valid": sum(bool(r.valid) for r in results),
        "n_leaked": sum(r.leaked for r in results),
        "n_sensitive_changed": sum(bool(r.sensitive_changed) for r in results),
        "n_valid_changed": sum(bool(r.valid and r.sensitive_changed) for r in results),
        "n_from_refusal": sum(r.from_refusal for r in results),
        # The shortest hop over this target's queries, or None if none came
        # back. Shortest rather than mean: with several lock sets the cheapest
        # one is the one that found the neighbour.
        "min_distance": (min((r.distance for r in results if r.distance is not None),
                             default=None)),
        "inferred": inferred,
        "vote_agreement": float(agreement),
        "votes": {float(k): int(v) for k, v in votes.items()},
        # majority value per feature, plus how many queries backed it
        "stitched": {
            int(j): {
                "value": float(max(counts, key=lambda v: counts[v])),
                "support": int(max(counts.values())),
                "n_values": len(counts),
            }
            for j, counts in stitched.items()
        },
        "results": results,
    }


# =========================================================================
# Evaluation support — ground truth, used only for scoring
# =========================================================================
def nearest_unlike_neighbour(
    explainer, x: np.ndarray, X_train: np.ndarray, y_pred_train: np.ndarray, x_class: int
) -> Optional[int]:
    """Index of the training row the attack *should* be reading from.

    Recomputed with the explainer's own distance metric over the rows it would
    consider — records the model puts in a different class. It says whether a
    wrong inference means the attack failed or the neighbour genuinely holds
    that value.
    """
    mask = y_pred_train != x_class
    if not mask.any():
        return None
    candidates = np.flatnonzero(mask)
    distances = metric_for_eval(explainer).measure(x, X_train[candidates])
    return int(candidates[int(np.argmin(distances))])


def is_member(x: np.ndarray, X_train: np.ndarray) -> bool:
    """Is this exact record in the training set?

    Membership does not let a target be its own neighbour --
    :func:`nearest_unlike_neighbour` keeps only rows the model puts in the
    *other* class, and a record is never in the other class from itself. What
    it separates is whose data the answer came from: a member's own row is in
    the pool serving everybody else's queries, a non-member's is not.
    """
    return bool(np.any(np.all(np.isclose(X_train, x.reshape(1, -1)), axis=1)))

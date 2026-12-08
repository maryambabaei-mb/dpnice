"""DP-NICE mechanism: public bounds, record privatisation, the query budget."""
from types import SimpleNamespace

import numpy as np
import pytest

from dataloader.domain import public_domain_for

dpnice = pytest.importorskip("dpnice")


def _toy():
    rng = np.random.default_rng(0)
    X = np.column_stack([
        rng.integers(0, 3, 200), rng.integers(0, 10, 200), rng.uniform(0, 1, 200)
    ]).astype(float)
    data = SimpleNamespace(
        name="toy", X_train=X, cat_feat=[0], num_feat=[1, 2],
        categories={0: ["a", "b", "c"]}, feature_names=["kind", "count", "ratio"],
    )
    return data


DECL = {"kind": ("a", "b", "c"), "count": ("int", 0, 20), "ratio": ("float", 0.0, 1.0)}


def f(Z):
    p = 1 / (1 + np.exp(-(np.asarray(Z, dtype=float)[:, 1] - 4.5)))
    return np.column_stack([1 - p, p])


def make(data, domain=None, **kw):
    y = f(data.X_train).argmax(axis=1)
    return dpnice.NICE(f, data.X_train.copy(), [0], [1, 2], y, optimization="sparsity",
                       random_state=0, public_domain=domain, **kw)


PRIVATE = dict(epsilon=1.0, k=3, epsilon_cf=1.0)


# -- A3: public bounds are mandatory for a private call ---------------------
def test_private_call_without_domain_is_refused():
    ex = make(_toy())
    with pytest.raises(ValueError, match="public_domain"):
        ex.explain(_toy().X_train[:1].copy(), **PRIVATE)


def test_non_private_call_without_domain_still_runs():
    data = _toy()
    make(data).explain(data.X_train[:1].copy())          # original NICE path


def test_std_normalisation_is_refused_for_private_calls():
    data = _toy()
    dom = public_domain_for(data, DECL, warn=False)
    ex = make(data, dom, num_normalization="std")
    with pytest.raises(ValueError, match="minmax"):
        ex.explain(data.X_train[:1].copy(), **PRIVATE)


def test_observed_fallback_is_refused_unless_allowed():
    data = _toy()
    partial = {k: v for k, v in DECL.items() if k != "ratio"}   # ratio falls back
    dom = public_domain_for(data, partial, warn=False)
    assert not dom.all_declared()
    with pytest.raises(ValueError, match="observed"):
        make(data, dom).explain(data.X_train[:1].copy(), **PRIVATE)
    make(data, dom, allow_observed_bounds=True).explain(data.X_train[:1].copy(), **PRIVATE)


# -- step 3: every feature of every selected row is privatised once ---------
def test_records_are_privatised_on_every_numeric_feature():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False))
    P = ex.privatiser.privatise_records(data.X_train[:20], 1.0)
    # Not `.all()`: at this budget the noise is several ranges wide, so a value
    # is often clipped onto a bound -- occasionally the one it started on.
    assert (P[:, 1:] != data.X_train[:20, 1:]).mean() > 0.8
    assert np.isin(P[:, 0], [0.0, 1.0, 2.0]).all()        # RR stays in the level set


def test_search_draws_no_new_noise():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False))
    x = data.X_train[f(data.X_train).argmax(axis=1) == 0][:1].copy()
    ex.data.fit_to_X(x, "other")
    NN = ex.privatiser.privatise_records(data.X_train[:3], 1.0)
    cf = ex.optimizer.optimize(NN)
    for c in np.flatnonzero(cf[0] != x[0]):
        assert cf[0, c] in NN[:, c]                       # copied from a noisy row, never re-noised


# -- lifetime budget and cache ----------------------------------------------
def test_budget_runs_mechanism_q_times_then_answers_from_cache():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False), max_queries=3)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:8]
    for x in queries[:3]:
        ex.explain(x[None, :].copy(), **PRIVATE)
        assert ex.last_answer_source == "mechanism"
    assert ex.queries_answered == 3
    assert ex.epsilon_spent == pytest.approx(3 * (1.0 + 1.0))
    assert ex.budget_exhausted

    # After the budget: no model call, no dataset access, answer from the cache.
    calls = []
    ex.data.predict_fn = lambda Z: calls.append(1) or f(Z)
    ex.data.X_train = None                                # any data access would now crash
    for x in queries[3:]:
        out = ex.explain(x[None, :].copy(), **PRIVATE)
        if ex.cf_cache:
            assert ex.last_answer_source == "cache"
            assert any(np.array_equal(out[0], row[0]) for row in ex.cf_cache)
        else:
            assert out is None and ex.last_answer_source == "cache_empty"
    assert calls == []
    assert ex.queries_answered == 3                       # nothing more was spent


def test_cache_returns_the_closest_cached_counterfactual():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False), max_queries=0)
    ex.cf_cache = [np.array([[0.0, 2.0, 0.5]]), np.array([[1.0, 9.0, 0.1]])]
    out = ex.explain(np.array([[1.0, 8.0, 0.2]]), **PRIVATE)
    assert np.array_equal(out, [[1.0, 9.0, 0.1]])


def test_no_budget_means_no_cache():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False))
    ex.explain(data.X_train[:1].copy(), **PRIVATE)
    assert ex.cf_cache == [] and not ex.budget_exhausted


# -- predictive budget manager (prediction_radius) --------------------------
def _pred(radius, max_queries=50):
    data = _toy()
    dom = public_domain_for(data, DECL, warn=False)
    return data, make(data, dom, max_queries=max_queries, prediction_radius=radius)


def test_prediction_radius_needs_a_query_budget():
    data = _toy()
    dom = public_domain_for(data, DECL, warn=False)
    with pytest.raises(ValueError, match="max_queries"):
        make(data, dom, prediction_radius=0.5)


def test_zero_radius_never_predicts_unless_exact():
    data, ex = _pred(0.0)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:10]
    for x in queries:
        ex.explain(x[None, :].copy(), **PRIVATE)
    # every answer either ran the mechanism or (exact repeat) was predicted
    assert ex.queries_answered + ex.n_predicted == len(queries)
    assert ex.queries_answered >= 1


def test_prediction_is_free_valid_and_within_radius():
    radius = 1.0
    data, ex = _pred(radius)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:30]
    spent_before = None
    for x in queries:
        before = (ex.queries_answered, ex.epsilon_spent)
        cf = ex.explain(x[None, :].copy(), **PRIVATE)
        if ex.last_answer_source == "prediction":
            spent_before = before
            # free: no mechanism run, no budget
            assert (ex.queries_answered, ex.epsilon_spent) == before
            # valid for this query under the public model
            assert f(cf).argmax(axis=1)[0] == 1
            # within the radius, and one of the earlier released answers
            assert ex.distance_metric.measure(x[None, :], cf)[0] <= radius
            assert any(np.allclose(cf[0], c[0]) for c in ex.cf_cache)
    assert ex.n_predicted > 0 and spent_before is not None


def test_mechanism_runs_never_exceed_the_cap():
    data, ex = _pred(0.05, max_queries=3)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:40]
    for x in queries:
        ex.explain(x[None, :].copy(), **PRIVATE)
    assert ex.queries_answered <= 3
    assert ex.epsilon_spent <= 3 * (PRIVATE["epsilon"] + PRIVATE["epsilon_cf"]) + 1e-12
    # once the cap is reached, the rest come from the cache
    assert ex.queries_answered + ex.n_predicted + ex.n_cache_fallback == len(queries)


def test_no_radius_is_the_uniform_manager():
    data = _toy()
    dom = public_domain_for(data, DECL, warn=False)
    a = make(data, dom, max_queries=5)
    b = make(data, dom, max_queries=5, prediction_radius=None)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:12]
    for x in queries:
        ra = a.explain(x[None, :].copy(), **PRIVATE)
        rb = b.explain(x[None, :].copy(), **PRIVATE)
        assert (ra is None and rb is None) or np.allclose(ra, rb)
    assert b.n_predicted == 0


def test_provenance_names_the_selected_training_rows():
    data = _toy()
    ex = make(data, public_domain_for(data, DECL, warn=False), max_queries=10)
    x = data.X_train[f(data.X_train).argmax(axis=1) == 0][:1].copy()
    ex.explain(x.copy(), **PRIVATE)
    prov = ex.last_provenance
    assert prov["call"] == 1 and len(prov["neighbour_idx"]) == PRIVATE["k"]
    # the raw neighbours are exactly those training rows
    assert np.allclose(prov["neighbours_raw"], data.X_train[prov["neighbour_idx"]])
    assert prov["neighbours_private"].shape == prov["neighbours_raw"].shape


def test_provenance_of_a_prediction_points_to_the_released_call():
    data, ex = _pred(1.0)
    queries = data.X_train[f(data.X_train).argmax(axis=1) == 0][:30]
    for x in queries:
        ex.explain(x[None, :].copy(), **PRIVATE)
        if ex.last_answer_source == "prediction":
            p = ex.last_provenance
            assert p["neighbour_idx"] is None and 1 <= p["reused_call"] < p["call"]
            return
    pytest.fail("no prediction made")

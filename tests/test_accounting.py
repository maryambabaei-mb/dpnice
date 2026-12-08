"""Total-budget mode: splitting eps_total over Q explanations."""
import math
from types import SimpleNamespace

import pytest

from dpnice.utils.accounting import per_query_epsilon, total_epsilon


def test_basic_is_total_over_q():
    assert per_query_epsilon(1.0, 100) == pytest.approx(0.01)
    assert total_epsilon(0.01, 100) == pytest.approx(1.0)


def test_zcdp_matches_the_closed_form():
    # rho = (sqrt(L + 1) - sqrt(L))^2 with L = ln(1e5); eps0 = sqrt(2 rho / 100)
    L = math.log(1e5)
    rho = (math.sqrt(L + 1.0) - math.sqrt(L)) ** 2
    assert per_query_epsilon(1.0, 100, "zcdp", 1e-5) == pytest.approx(math.sqrt(2 * rho / 100))
    assert per_query_epsilon(1.0, 100, "zcdp", 1e-5) == pytest.approx(0.0204, abs=5e-4)


@pytest.mark.parametrize("T,Q", [(0.1, 10), (1.0, 100), (1.0, 10_000), (8.0, 1000)])
def test_zcdp_round_trip_spends_exactly_the_total(T, Q):
    eps0 = per_query_epsilon(T, Q, "zcdp", 1e-5)
    assert total_epsilon(eps0, Q, "zcdp", 1e-5) == pytest.approx(T, rel=1e-9)


@pytest.mark.parametrize("Q", [1, 2, 10, 100, 10_000])
def test_zcdp_never_gives_less_than_basic(Q):
    assert per_query_epsilon(1.0, Q, "zcdp", 1e-5) >= per_query_epsilon(1.0, Q) - 1e-15


def test_zcdp_wins_for_many_queries():
    assert per_query_epsilon(1.0, 10_000, "zcdp", 1e-5) > 5 * per_query_epsilon(1.0, 10_000)


@pytest.mark.parametrize("bad", [dict(eps_total=0, Q=10), dict(eps_total=1, Q=0),
                                 dict(eps_total=1, Q=10, accounting="rdp"),
                                 dict(eps_total=1, Q=10, accounting="zcdp", delta=None)])
def test_invalid_inputs_are_refused(bad):
    with pytest.raises(ValueError):
        per_query_epsilon(**bad)


# -- generate_cf's resolver ---------------------------------------------------
generate_cf = pytest.importorskip("generate_cf")


def args(**kw):
    base = dict(epsilon=None, epsilon_total=None, max_queries=None, accounting="basic",
                delta=1e-5, epsilon_split=0.75, k=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_per_query_mode_is_unchanged():
    b = generate_cf.resolve_dp_nice_budget(args(epsilon=1.0))
    assert b["method_name"] == "dp_nice" and b["budget_mode"] == "per_query"
    assert b["epsilon_selection"] == pytest.approx(0.75)
    assert b["epsilon_cf"] == pytest.approx(0.25)


def test_total_mode_divides_and_renames():
    b = generate_cf.resolve_dp_nice_budget(args(epsilon_total=1.0, max_queries=100))
    assert b["method_name"] == "dp_nice_q100" and b["epsilon_label"] == 1.0
    assert b["epsilon_per_query"] == pytest.approx(0.01)
    assert b["epsilon_selection"] + b["epsilon_cf"] == pytest.approx(0.01)
    z = generate_cf.resolve_dp_nice_budget(
        args(epsilon_total=1.0, max_queries=100, accounting="zcdp"))
    assert z["method_name"] == "dp_nice_q100_zcdp" and z["delta"] == 1e-5


@pytest.mark.parametrize("kw", [dict(), dict(epsilon=1.0, epsilon_total=1.0, max_queries=10),
                                dict(epsilon_total=1.0)])
def test_total_mode_misuse_is_refused(kw):
    with pytest.raises(SystemExit):
        generate_cf.resolve_dp_nice_budget(args(**kw))


def test_run_guarantee_is_within_the_total():
    b = generate_cf.resolve_dp_nice_budget(
        args(epsilon_total=1.0, max_queries=100, accounting="zcdp"))
    for n in (0, 37, 100):
        g = generate_cf.run_guarantee(b, SimpleNamespace(queries_answered=n))
        assert g["run_epsilon"] <= 1.0 + 1e-9 and g["mechanism_runs"] == n


def test_predictive_mode_divides_the_total_over_the_cap():
    a = args(epsilon_total=1.0, max_queries=100, prediction_radius=0.1, prediction_rate=0.5)
    b = generate_cf.resolve_dp_nice_budget(a)
    assert b["method_name"] == "dp_nice_pred0.1_q100" and b["budget_mode"] == "predictive"
    assert a.mechanism_cap == 50
    assert b["epsilon_per_query"] == pytest.approx(1.0 / 50)
    z = generate_cf.resolve_dp_nice_budget(
        args(epsilon_total=1.0, max_queries=100, accounting="zcdp",
             prediction_radius=0.1, prediction_rate=0.5))
    assert z["method_name"] == "dp_nice_pred0.1_q100_zcdp"
    for n in (0, 25, 50):   # never more than the cap of 50 mechanism runs
        g = generate_cf.run_guarantee(z, SimpleNamespace(queries_answered=n))
        assert g["run_epsilon"] <= 1.0 + 1e-9


@pytest.mark.parametrize("kw", [dict(epsilon=1.0, prediction_radius=0.1),
                                dict(epsilon_total=1.0, max_queries=10,
                                     prediction_radius=0.1, prediction_rate=1.0)])
def test_predictive_misuse_is_refused(kw):
    with pytest.raises(SystemExit):
        generate_cf.resolve_dp_nice_budget(args(**kw))

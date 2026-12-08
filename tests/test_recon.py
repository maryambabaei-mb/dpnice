"""Adv_recon, Adv_dcr and Adv_infer against the paper's definitions."""
from itertools import product

import numpy as np
import pytest

from aia.recon import (
    conditional_queries, dcr_attack, fit_grid, infer_attack, recon_guess,
    secret_bits, solve_reconstruction,
)


def _data(n=300, p=6, seed=0):
    """Categorical QIs in columns 0..p-1, independent binary secret in column p."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, size=(n, p + 1)).astype(float)
    X[:, -1] = rng.integers(0, 2, size=n)
    return X, list(range(p + 1))


def _recon(X, S, cat, scale="cond"):
    qi = list(range(X.shape[1] - 1))
    domain = np.array([0.0, 1.0])
    grid = fit_grid(X, qi, cat)
    A, r, _ = conditional_queries(grid.encode(X), grid.encode(S),
                                  secret_bits(S[:, -1], domain), grid, 3, scale)
    t, solved = solve_reconstruction(A, r)
    assert solved
    return t, A, r


def test_exact_release_reconstructs_independent_secret():
    X, cat = _data()
    t, _, _ = _recon(X, X.copy(), cat)
    acc = np.mean((t >= 0.5) == X[:, -1])
    assert acc > 0.9                    # the secret is independent: chance is 0.5
    assert np.all((t >= -1e-9) & (t <= 1 + 1e-9))


def test_uninformative_release_stays_near_chance():
    X, cat = _data(seed=1)
    S = X.copy()
    S[:, -1] = np.random.default_rng(2).integers(0, 2, size=len(S))
    t, _, _ = _recon(X, S, cat)
    assert np.mean((t >= 0.5) == X[:, -1]) < 0.7


def test_conditional_answer_matches_the_papers_formula():
    # One pair of QIs (order 3 with two QIs) and a hand-checkable cell.
    X = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]], dtype=float)
    S = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 1], [1, 0, 1], [1, 0, 0]], dtype=float)
    grid = fit_grid(X, [0, 1], [0, 1, 2])
    A, r, n_sets = conditional_queries(grid.encode(X), grid.encode(S),
                                       S[:, 2].astype(int), grid, 3, "cond")
    assert n_sets == 1
    dense = A.toarray()
    # cell (0,0): cnt_S(y=1)=1, cnt_S=2, cnt_X=3  ->  r = 1 * 3/2
    # cell (1,0): cnt_S(y=1)=2, cnt_S=3, cnt_X=1  ->  r = 2 * 1/3
    got = {tuple(row): val for row, val in zip(dense.astype(int), r)}
    assert got[(1, 1, 1, 0)] == pytest.approx(1.5)
    assert got[(0, 0, 0, 1)] == pytest.approx(2 / 3)

    A, r, _ = conditional_queries(grid.encode(X), grid.encode(S),
                                  S[:, 2].astype(int), grid, 3, "normal")
    got = {tuple(row): val for row, val in zip(A.toarray().astype(int), r)}
    assert got[(1, 1, 1, 0)] == pytest.approx(1 * 4 / 5)      # n/m scaling


def test_cell_missing_from_S_answers_zero():
    X = np.array([[0, 0, 1], [1, 1, 1]], dtype=float)
    S = np.array([[0, 0, 1]], dtype=float)
    grid = fit_grid(X, [0, 1], [0, 1, 2])
    A, r, _ = conditional_queries(grid.encode(X), grid.encode(S),
                                  S[:, 2].astype(int), grid, 3, "cond")
    got = {tuple(row): val for row, val in zip(A.toarray().astype(int), r)}
    assert got[(0, 1)] == 0.0 and got[(1, 0)] == pytest.approx(1.0)


def test_lp_minimises_l1_error():
    rng = np.random.default_rng(3)
    from scipy import sparse
    A = sparse.csr_matrix(rng.integers(0, 2, size=(6, 3)).astype(float))
    r = rng.uniform(0, 2, size=6)
    t, solved = solve_reconstruction(A, r)
    assert solved
    best = min(np.abs(A @ np.array(g) - r).sum()
               for g in product(np.linspace(0, 1, 21), repeat=3))
    assert np.abs(A @ t - r).sum() <= best + 1e-7


def test_guess_rounds_half_up_like_the_code():
    assert recon_guess(0.5) == 1 and recon_guess(0.4999) == 0


def test_secret_must_be_binary():
    with pytest.raises(ValueError):
        secret_bits(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
    assert secret_bits(np.array([3.0, 7.0, 5.0]), np.array([3.0, 7.0])).tolist() == [0, 1, -1]


def test_numeric_qi_is_refused_and_unknown_codes_match_nothing():
    X = np.column_stack([np.linspace(0, 1, 50), np.zeros(50)])
    with pytest.raises(ValueError):
        fit_grid(X, [0, 1], cat_feat=[1])
    grid = fit_grid(X, [1], cat_feat=[1])
    assert grid.encode(np.array([[0.3, 0.0], [0.3, 7.0]]))[:, 0].tolist() == [0, -1]


def test_numeric_qi_is_binned_with_bins():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0, 100, 500),          # numeric, many values
                         rng.integers(0, 3, 500),           # numeric, 3 values
                         rng.integers(0, 4, 500)]).astype(float)  # categorical
    grid = fit_grid(X, [0, 1, 2], cat_feat=[2], bins=5)
    assert grid.cardinality(0) == 5          # quantile bins
    assert grid.cardinality(1) == 3          # few values: kept exact
    assert grid.cardinality(2) == 4
    g = grid.encode(np.array([[-10.0, 1.0, 2.0], [1e6, 1.0, 2.0]]))
    assert g[0, 0] == 0 and g[1, 0] == 4     # out of range goes to the end bins
    d = grid.discretise(X[:3])
    assert np.array_equal(d[:, 1:], X[:3, 1:])           # exact columns keep values
    assert set(np.unique(grid.discretise(X)[:, 0])) <= set(range(5))


def test_categorical_only_grid_is_unchanged_by_the_binning_option():
    X, cat = _data()
    qi = list(range(X.shape[1] - 1))
    plain, with_bins = fit_grid(X, qi, cat), fit_grid(X, qi, cat, bins=10)
    assert plain.edges is None and with_bins.edges is None
    assert np.array_equal(plain.encode(X), with_bins.encode(X))
    assert np.array_equal(plain.discretise(X), X[:, qi])


def test_binned_release_still_reconstructs():
    # The exact-release setting of the first test (300 records, 6 QIs with 4
    # cells each), but two QIs are continuous and reach 4 cells through bins.
    rng = np.random.default_rng(4)
    n = 300
    X = np.column_stack([rng.uniform(0, 1, (n, 2)), rng.integers(0, 4, (n, 4)),
                         rng.integers(0, 2, n)]).astype(float)
    cat = [2, 3, 4, 5, 6]
    qi = [0, 1, 2, 3, 4, 5]
    grid = fit_grid(X, qi, cat, bins=4)
    assert [grid.cardinality(j) for j in range(6)] == [4] * 6
    A, r, _ = conditional_queries(grid.encode(X), grid.encode(X),
                                  secret_bits(X[:, 6], np.array([0.0, 1.0])), grid, 3)
    t, _ = solve_reconstruction(A, r)
    assert np.mean((t >= 0.5) == X[:, 6]) > 0.9


def test_dcr_follows_the_code():
    domain = np.array([0.0, 1.0])
    S = np.array([[2, 2, 1], [0, 0, 0]], dtype=float)
    # nearest (x_u|1) is at distance 0, nearest (x_u|0) at distance 1
    assert dcr_attack(np.array([2, 2, 0.0]), S, 2, domain)[0] == 1
    # equal distances go to 1
    S = np.array([[2, 3, 1], [2, 1, 0]], dtype=float)
    guess, score = dcr_attack(np.array([2, 2, 0.0]), S, 2, domain)
    assert guess == 1 and score == pytest.approx(0.5)
    # both candidates verbatim in S: the more frequent one wins
    S = np.array([[2, 2, 0], [2, 2, 0], [2, 2, 1]], dtype=float)
    assert dcr_attack(np.array([2, 2, 1.0]), S, 2, domain)[0] == 0


def test_infer_learns_from_S():
    rng = np.random.default_rng(0)
    Q = rng.integers(0, 3, size=(200, 2)).astype(float)
    bits = (Q[:, 0] == 2).astype(int)
    assert infer_attack(Q, bits, np.array([2.0, 0.0]), 0)[0] == 1
    assert infer_attack(Q, bits, np.array([0.0, 0.0]), 0)[0] == 0

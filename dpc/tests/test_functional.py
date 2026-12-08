"""The hand-derived Taylor coefficients, checked against finite differences.

The reference implementation gets these from autograd. They are derived in
closed form in dpc/functional.py instead, so they need an independent check --
a wrong Hessian would not crash anything, it would quietly produce a different
objective and an unjustified privacy claim.
"""
import numpy as np
import pytest

from dpc.functional import (
    Z_MAX, Coefficients, assemble, perturb, released, resolve_trust_radius,
    sensitivity, solve, taylor_coefficients, trust_radius_for,
)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def true_loss(W_flat, X, d, K):
    """The real objective, summed over samples: || x - sigma(h W^T) ||^2."""
    W = W_flat.reshape(d, K)
    h = sigmoid(X @ W)              # (n, K)
    x_hat = sigmoid(h @ W.T)        # (n, d)
    return float(np.sum((X - x_hat) ** 2))


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(7, 4))     # already scaled to [0, 1]
    return X, 4, 3                              # X, d, K


def test_constant_matches_the_loss_at_zero(sample):
    X, d, K = sample
    c = taylor_coefficients(X, K)
    assert c.const == pytest.approx(true_loss(np.zeros(d * K), X, d, K))


def test_gradient_matches_central_differences(sample):
    X, d, K = sample
    c = taylor_coefficients(X, K)
    W0 = np.zeros(d * K)
    h = 1e-5
    numeric = np.empty_like(W0)
    for i in range(W0.size):
        e = np.zeros_like(W0); e[i] = h
        numeric[i] = (true_loss(W0 + e, X, d, K) - true_loss(W0 - e, X, d, K)) / (2 * h)
    assert np.allclose(c.grad, numeric, atol=1e-6)


def test_hessian_matches_central_differences(sample):
    X, d, K = sample
    c = taylor_coefficients(X, K)
    W0 = np.zeros(d * K)
    h = 1e-4
    p = W0.size
    numeric = np.empty((p, p))
    for i in range(p):
        for j in range(p):
            ei = np.zeros(p); ei[i] = h
            ej = np.zeros(p); ej[j] = h
            numeric[i, j] = (
                true_loss(W0 + ei + ej, X, d, K) - true_loss(W0 + ei - ej, X, d, K)
                - true_loss(W0 - ei + ej, X, d, K) + true_loss(W0 - ei - ej, X, d, K)
            ) / (4 * h * h)
    assert np.allclose(c.hess, numeric, atol=1e-4)


def test_surrogate_tracks_the_true_loss_near_zero(sample):
    """A degree-2 expansion should be accurate in a neighbourhood of W = 0."""
    X, d, K = sample
    c = taylor_coefficients(X, K)
    rng = np.random.default_rng(1)
    for radius in (1e-3, 1e-2):
        W = rng.normal(0, radius, size=d * K)
        assert c.value(W) == pytest.approx(true_loss(W, X, d, K), rel=1e-3, abs=1e-6)


def test_hessian_is_symmetric(sample):
    X, d, K = sample
    c = taylor_coefficients(X, K)
    assert np.allclose(c.hess, c.hess.T)


# -- the mechanism itself -------------------------------------------------
def test_released_coefficients_reassemble_to_the_taylor_expansion(sample):
    """The per-monomial release carries exactly the information of the expansion."""
    X, d, K = sample
    ref = taylor_coefficients(X, K)
    got = assemble(released(X, K))
    assert got.const == pytest.approx(ref.const)
    assert np.allclose(got.grad, ref.grad)
    assert np.allclose(got.hess, ref.hess)


def _flat(r):
    """The released vector: one entry per noised monomial."""
    upper = np.triu(np.ones((r.d, r.d), dtype=bool), k=1)
    return np.concatenate([[r.const], r.lin.ravel(), r.qdiag.ravel(),
                           np.concatenate([r.qoff[b][upper] for b in range(r.K)])])


@pytest.mark.parametrize("d,K", [(1, 1), (3, 2), (6, 4), (12, 8)])
def test_sensitivity_bounds_every_replace_one_change(d, K):
    """No pair of records in [0,1]^d moves the released vector by more than Delta,
    and corner pairs come close to it (the bound is not loose by a factor)."""
    rng = np.random.default_rng(d * 100 + K)
    delta = sensitivity(d, K)
    rest = rng.uniform(0, 1, size=(5, d))
    worst = 0.0
    cands = [rng.uniform(0, 1, d) for _ in range(200)]
    cands += [rng.integers(0, 2, d).astype(float) for _ in range(200)]
    cands += [np.full(d, 0.25), np.ones(d), np.zeros(d)]
    for i in range(0, len(cands) - 1):
        x, x2 = cands[i], cands[-1 - i]
        D1 = np.vstack([rest, x]); D2 = np.vstack([rest, x2])
        diff = np.abs(_flat(released(D1, K)) - _flat(released(D2, K))).sum()
        assert diff <= delta + 1e-9
        worst = max(worst, diff)
    assert worst >= 0.4 * delta


def test_sensitivity_grows_with_the_number_of_features():
    """The old 4(K+1) did not depend on d; the released vector does."""
    assert sensitivity(12, 8) > 4 * (8 + 1)
    assert sensitivity(24, 8) > 3.5 * sensitivity(12, 8)


def test_perturbation_is_noisier_at_smaller_epsilon(sample):
    X, d, K = sample
    r = released(X, K)
    spread = []
    for eps in (10.0, 0.1):
        drift = [float(np.abs(perturb(r, eps, np.random.default_rng(s)).lin - r.lin).mean())
                 for s in range(5)]
        spread.append(np.mean(drift))
    assert spread[1] > spread[0] * 10, "smaller epsilon must add more noise"


def test_one_draw_per_monomial(sample):
    """Data-independent coefficients and the lower triangle get no noise."""
    X, d, K = sample
    r = released(X, K)
    noisy = perturb(r, 1.0, np.random.default_rng(0))
    lower = np.tril(np.ones((d, d), dtype=bool))
    for b in range(K):
        assert np.all(noisy.qoff[b][lower] == 0)
    ref, got = assemble(r), assemble(noisy)
    # the W_ab W_ab' (b != b') entries are n/32 exactly, noise-free
    for a in range(d):
        for b in range(K):
            for b2 in range(K):
                if b != b2:
                    assert got.hess[a * K + b, a * K + b2] == ref.hess[a * K + b, a * K + b2]


def test_perturbed_hessian_stays_symmetric(sample):
    X, d, K = sample
    noisy = assemble(perturb(released(X, K), 1.0, np.random.default_rng(0)))
    assert np.array_equal(noisy.hess, noisy.hess.T)


def test_solve_returns_finite_weights_even_when_indefinite(sample):
    """Laplace noise routinely makes the Hessian indefinite; the solve must hold."""
    X, d, K = sample
    for seed in range(10):
        noisy = assemble(perturb(released(X, K), 0.05, np.random.default_rng(seed)))
        W = solve(noisy)
        assert W.shape == (d, K)
        assert np.all(np.isfinite(W))


def test_undamped_newton_step_leaves_the_trust_region(sample):
    """The surrogate is local: its global minimiser is not a better W.

    Documents why `solve` damps the step. A degree-2 expansion about W = 0 is
    only accurate near W = 0, and the quadratic's unconstrained minimiser sits
    well outside that neighbourhood -- so it can raise the true loss even with
    no privacy noise involved at all.
    """
    X, d, K = sample
    c = taylor_coefficients(X, K)
    W = solve(c, trust_radius=None)
    assert np.linalg.norm(W) > 0.5
    assert true_loss(W.ravel(), X, d, K) > true_loss(np.zeros(d * K), X, d, K)


def test_damped_solve_reduces_the_true_loss(sample):
    """A step inside the trust region does improve the real objective."""
    X, d, K = sample
    c = taylor_coefficients(X, K)
    base = true_loss(np.zeros(d * K), X, d, K)
    for radius in (0.01, 0.05, 0.25):
        W = solve(c, trust_radius=radius)
        assert np.linalg.norm(W) <= radius + 1e-9
        assert true_loss(W.ravel(), X, d, K) < base, f"radius {radius} did not help"


# -- the a-priori trust radius ----------------------------------------------
# The radius is derived, not tuned, so the thing to test is the derivation's
# promise: inside it, no sigmoid in either layer ever sees a pre-activation
# beyond Z_MAX, whatever the data and whatever the direction of W.

def test_trust_radius_is_a_pure_function_of_the_widths():
    assert trust_radius_for(8, 8) == pytest.approx(1.0 / np.sqrt(8))
    assert trust_radius_for(4, 16) == pytest.approx(1.0 / np.sqrt(16))
    assert trust_radius_for(16, 4) == pytest.approx(1.0 / np.sqrt(16))
    # z_max scales it linearly: it is the only free constant, and it is public.
    assert trust_radius_for(8, 8, z_max=2.0) == pytest.approx(2.0 / np.sqrt(8))
    with pytest.raises(ValueError):
        trust_radius_for(0, 8)


@pytest.mark.parametrize("d,K", [(4, 3), (8, 8), (12, 5), (3, 10)])
def test_inside_the_radius_every_preactivation_is_bounded(d, K):
    """The bound is worst-case over x in [0,1]^d, h in (0,1)^K and any W."""
    rng = np.random.default_rng(1)
    r = trust_radius_for(d, K)
    worst_x = np.ones((1, d))                     # ||x||_2 = sqrt(d), the extreme
    worst_h = np.ones((1, K))                     # ||h||_2 -> sqrt(K), the limit
    for _ in range(200):
        W = rng.normal(size=(d, K))
        # random direction, then a norm concentrated in one column -- the case
        # the Frobenius bound is loosest against
        if rng.random() < 0.5:
            W[:, 1:] = 0.0
        W *= r / np.linalg.norm(W)
        assert np.all(np.abs(worst_x @ W) <= Z_MAX + 1e-12)      # encoder
        assert np.all(np.abs(worst_h @ W.T) <= Z_MAX + 1e-12)    # decoder


def test_solve_auto_uses_the_derived_radius(sample):
    X, d, K = sample
    c = taylor_coefficients(X, K)
    W_auto = solve(c)                                   # default is "auto"
    W_explicit = solve(c, trust_radius=trust_radius_for(d, K))
    assert np.allclose(W_auto, W_explicit)
    assert np.linalg.norm(W_auto) <= trust_radius_for(d, K) + 1e-9
    # and the derived radius still improves on W = 0
    assert true_loss(W_auto.ravel(), X, d, K) < true_loss(np.zeros(d * K), X, d, K)


def test_resolve_trust_radius_accepts_only_the_three_forms():
    assert resolve_trust_radius(None, 4, 3) is None
    assert resolve_trust_radius(0.5, 4, 3) == 0.5
    assert resolve_trust_radius("auto", 4, 3) == pytest.approx(trust_radius_for(4, 3))
    with pytest.raises(ValueError):
        resolve_trust_radius("large", 4, 3)


# -- the trust-region solve ------------------------------------------------
from dpc.functional import trust_region_step  # noqa: E402


@pytest.mark.parametrize("seed", range(8))
def test_trust_region_step_is_feasible_and_optimal(seed):
    """Never outside the radius, and no random feasible point does better."""
    rng = np.random.default_rng(seed)
    p = 6
    A = rng.normal(size=(p, p)); H = (A + A.T) / 2            # usually indefinite
    g = rng.normal(size=p)
    ev, V = np.linalg.eigh(H)
    r = float(rng.uniform(0.1, 3.0))
    w = V @ trust_region_step(ev, V.T @ g, r)
    q = lambda x: g @ x + 0.5 * x @ H @ x
    assert np.linalg.norm(w) <= r * (1 + 1e-6)
    for _ in range(2000):
        x = rng.normal(size=p); x *= r * rng.uniform() ** (1 / p) / np.linalg.norm(x)
        assert q(w) <= q(x) + 1e-8


def test_trust_region_step_takes_the_interior_newton_step():
    H = np.diag([2.0, 3.0]); g = np.array([0.2, -0.3])
    w = trust_region_step(np.diag(H), g, 10.0)
    assert np.allclose(w, -g / np.diag(H))


def test_hard_case_reaches_the_boundary():
    ev = np.array([-1.0, 2.0]); g = np.array([0.0, 0.1])      # no pull along -1
    w = trust_region_step(ev, g, 1.0)
    assert np.linalg.norm(w) == pytest.approx(1.0)


def test_weights_follow_the_noise_free_solution_as_epsilon_grows():
    """The reviewer's concern: results flat in epsilon. With the exact solve the
    released W converges to the noise-free one as epsilon grows (the old
    clipped solve gave cosine ~0 at every epsilon)."""
    rng = np.random.default_rng(0)
    X = np.clip(rng.beta(2, 5, size=(5000, 6)) + rng.normal(0, .05, (5000, 6)), 0, 1)
    K, r = 4, 1.0
    rel = released(X, K)
    w0 = solve(assemble(rel), trust_radius=r).ravel()
    cos = {}
    for eps in (0.1, 1.0, 100.0):
        cs = []
        for s in range(5):
            w = solve(assemble(perturb(rel, eps, np.random.default_rng(s))), trust_radius=r).ravel()
            cs.append(w @ w0 / np.linalg.norm(w) / np.linalg.norm(w0))
        cos[eps] = float(np.mean(cs))
    assert cos[100.0] > 0.95
    assert cos[100.0] > cos[0.1]

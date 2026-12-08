"""Stage A: the functional mechanism applied to a tied autoencoder's loss.

Stage A spends most of the privacy budget here; the rest goes to the class
prototypes (:mod:`dpc.explainer`, Laplace on per-class sums and counts). The
counterfactual search afterwards is post-processing.

The method, following Yang et al. (2022) and the functional mechanism of
Zhang et al. (2012):

  1. take the per-sample reconstruction loss of a tied single-hidden-layer
     sigmoid autoencoder,  L_i(W) = || x_i - sigma(h_i W^T) ||^2
     with  h_i = sigma(x_i W),  W in R^{d x K}
  2. Taylor-expand it to degree 2 about W = 0, giving a polynomial whose
     coefficients are (constant, gradient, Hessian) at that point
  3. sum those coefficients over the dataset -- they are linear in the loss,
     so the sum is the coefficient set of the dataset-level objective
  4. perturb every distinct monomial's coefficient once with
     Laplace(0, Delta / epsilon), Delta from :func:`sensitivity` (it grows as
     K d^2 -- not the 4(K + 1) of Yang et al.'s Eq. 13, which does not bound
     this coefficient set)
  5. minimise the resulting noisy quadratic

Perturbing the *objective* rather than the trained weights is the point: it
sidesteps a sensitivity analysis of a non-convex optimisation's output.

Why the coefficients are derived by hand here
---------------------------------------------
The reference sketch obtains them with autograd. This project has no torch, so
they are derived in closed form below and checked against finite differences in
``dpc/tests/test_functional.py``. Writing sigma' = sigma(1-sigma) and evaluating
at W = 0, where sigma(0) = 1/2, sigma'(0) = 1/4 and sigma''(0) = 0:

    L(0)         = sum_j (x_j - 1/2)^2
    dL/dW_ab     = -(x_a - 1/2) / 4
    d2L/dW_ab dW_cd
                 = delta_ac / 32
                   - (delta_bd / 8) * [ (x_a - 1/2) x_c + (x_c - 1/2) x_a ]

Both derivative expressions are independent of the *column* index except
through delta_bd, which is what the tied weights and the W = 0 expansion point
buy you.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np


#: Neighbouring datasets: same size n, one record replaced (bounded DP), as in
#: the functional mechanism's Lemma 1 (Zhang et al. 2012) and Yang et al.'s
#: Lemma ("differ in the last tuple"). n is therefore public.
NEIGHBOURS = "replace-one (bounded DP, n public)"


def sensitivity(d: int, K: int) -> float:
    """L1 sensitivity of the *released* coefficient vector, for ``x in [0, 1]^d``.

    The functional mechanism adds ``Laplace(Delta / epsilon)`` to every
    coefficient of the polynomial objective, with ``Delta`` the largest L1 change
    of the coefficient vector when one record is replaced. Each distinct
    monomial of the degree-2 surrogate is released once (see :func:`released`),
    so ``Delta`` is the sum, over those monomials, of how far one record can move
    its coefficient:

        constant        sum_j (x_j - 1/2)^2 in [0, d/4]                   -> d/4
        W_ab            -(x_a - 1/2)/4 in [-1/8, 1/8]         (d K of them) -> dK/4
        W_ab^2          -(x_a^2 - x_a/2)/8 in [-1/16, 1/128]  (d K)         -> 9 dK/128
        W_ab W_cb, a<c  -[(x_a - 1/2)x_c + (x_c - 1/2)x_a]/8
                        in [-1/8, 1/16]              (K d(d-1)/2 of them)  -> 3 K d(d-1)/32

    The quadratic terms ``W_ab W_ab'`` with ``b != b'`` have the coefficient
    ``n/32`` for every record -- data-independent under replace-one neighbours
    -- so they are released exactly and contribute nothing.

    This replaces the earlier ``4(K + 1)``, Yang et al.'s Eq. 13. That bound is
    for their basis of sigmoid products with a per-coordinate ``x``; it does not
    bound the coefficients of *this* expansion, whose count grows as ``K d^2``.
    With ``d = 12, K = 8`` the correct value is ~133, not 36: the old noise was
    too small and the stated epsilon did not hold.
    """
    if d <= 0 or K <= 0:
        raise ValueError(f"d and K must be positive, got d={d}, K={K}")
    return (d / 4.0 + d * K / 4.0 + 9.0 * d * K / 128.0
            + 3.0 * K * d * (d - 1) / 32.0)


def prototype_sensitivity(K: int) -> float:
    """L1 sensitivity of the per-class (sum of encodings, count) release.

    Replacing one record moves its encoding ``h in (0, 1)^K`` out of one class
    sum and puts the new record's into (possibly) another, and moves one count
    between the two classes: at most ``K + K + 1 + 1``.
    """
    return 2.0 * K + 2.0


@dataclass
class Coefficients:
    """Degree-2 polynomial coefficients of the objective, in flattened W space.

    ``grad`` and ``hess`` are over the flattened ``W`` of length ``d * K``,
    C-ordered so that index ``a * K + b`` is ``W[a, b]``.
    """

    const: float
    grad: np.ndarray            # (d*K,)
    hess: np.ndarray            # (d*K, d*K)
    d: int
    K: int

    def value(self, W_flat: np.ndarray) -> float:
        """The surrogate objective at ``W`` -- const + g'W + 1/2 W'HW."""
        return float(self.const + self.grad @ W_flat
                     + 0.5 * W_flat @ self.hess @ W_flat)


def taylor_coefficients(X: np.ndarray, K: int) -> Coefficients:
    """Dataset-level degree-2 coefficients at ``W = 0`` -- the noise-free reference.

    Not what the mechanism releases (that is :func:`released`, one coefficient
    per monomial); kept because the finite-difference tests check the
    derivation here, and ``assemble(released(X, K))`` must reproduce it.

    ``X`` must already be scaled (see :mod:`dpc.scaling`). Summing over samples
    rather than averaging is deliberate: the functional mechanism's sensitivity
    is stated for the summed objective, and dividing by ``n`` would silently
    scale the noise-to-signal ratio.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    p = d * K
    centred = X - 0.5                       # (n, d), the (x - 1/2) that recurs

    const = float(np.sum(centred ** 2))

    # grad[a, b] = -(x_a - 1/2)/4, identical across b; summed over samples.
    grad_rows = -centred.sum(axis=0) / 4.0          # (d,)
    grad = np.repeat(grad_rows, K)                  # (d*K,)

    # hess[(a,b), (c,d)] = delta_ac/32 - (delta_bd/8)[(x_a - 1/2)x_c + (x_c - 1/2)x_a]
    # The first term is diagonal in (a,c) and free in (b,d); the second is
    # diagonal in (b,d) and a dense d x d block in (a,c).
    S = centred.T @ X                                # (d, d), sum_i (x_a-1/2) x_c
    block = -(S + S.T) / 8.0                         # (d, d), symmetric
    eye_K = np.eye(K)

    hess = np.zeros((p, p), dtype=np.float64)
    # second term: kron(block, I_K)
    hess += np.kron(block, eye_K)
    # first term: delta_ac/32 for every (b, d) pair, i.e. kron(I_d, ones(K,K))/32
    hess += np.kron(np.eye(d), np.ones((K, K))) * (n / 32.0)

    return Coefficients(const=const, grad=grad, hess=hess, d=d, K=K)


@dataclass
class Released:
    """The data-dependent coefficients of the degree-2 surrogate, one per monomial.

    This is what the mechanism perturbs and releases. :func:`assemble` turns it
    into the (gradient, Hessian) form :func:`solve` needs -- pure post-processing.

      const    coefficient of 1
      lin      (d, K)     coefficient of W_ab
      qdiag    (d, K)     data-dependent coefficient of W_ab^2
      qoff     (K, d, d)  coefficient of W_ab W_cb for a < c (strict upper
                          triangle; the rest is zero and never released)
      n        dataset size (public under replace-one); the W_ab W_ab' (b != b')
               coefficients are n/32, exactly
    """

    const: float
    lin: np.ndarray
    qdiag: np.ndarray
    qoff: np.ndarray
    n: int
    d: int
    K: int


def released(X: np.ndarray, K: int) -> Released:
    """The distinct data-dependent monomial coefficients, summed over records."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    c = X - 0.5
    const = float(np.sum(c ** 2))
    lin = np.repeat((-c.sum(axis=0) / 4.0)[:, None], K, axis=1)            # (d, K)
    qd = -np.sum(X ** 2 - X / 2.0, axis=0) / 8.0                           # (d,)
    qdiag = np.repeat(qd[:, None], K, axis=1)                              # (d, K)
    S = c.T @ X                                                            # sum (x_a-1/2) x_c
    off = np.triu(-(S + S.T) / 8.0, k=1)
    qoff = np.repeat(off[None, :, :], K, axis=0)                           # (K, d, d)
    return Released(const=const, lin=lin, qdiag=qdiag, qoff=qoff, n=n, d=d, K=K)


def assemble(r: Released) -> Coefficients:
    """(const, gradient, Hessian) of the surrogate from released coefficients.

    ``value(W) = const + g.W + 1/2 W'HW``, so ``g`` is the linear coefficients,
    ``H_ii = 2 * coef(W_i^2)`` and ``H_ij = H_ji = coef(W_i W_j)`` for ``i != j``.
    """
    d, K = r.d, r.K
    grad = r.lin.reshape(-1).copy()                                        # index a*K + b
    hess = np.kron(np.eye(d), np.ones((K, K))) * (r.n / 32.0)              # data-independent
    for b in range(K):
        idx = np.arange(d) * K + b
        block = r.qoff[b] + r.qoff[b].T + np.diag(2.0 * r.qdiag[:, b])
        hess[np.ix_(idx, idx)] += block
    return Coefficients(const=float(r.const), grad=grad, hess=hess, d=d, K=K)


def perturb(
    r: Released,
    epsilon: float,
    rng: Optional[np.random.Generator] = None,
    delta_override: Optional[float] = None,
) -> Released:
    """Add independent ``Laplace(0, Delta / epsilon)`` to every released coefficient.

    One draw per distinct monomial: the strict upper triangle of each ``qoff[b]``,
    every ``qdiag`` and ``lin`` entry, and the constant. The Hessian assembled
    from the result is symmetric by construction -- no draw is split between
    ``H_ij`` and ``H_ji``, and none lands on a data-independent coefficient.
    """
    rng = rng or np.random.default_rng(0)
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    delta = sensitivity(r.d, r.K) if delta_override is None else float(delta_override)
    scale = delta / float(epsilon)
    upper = np.triu(np.ones((r.d, r.d), dtype=bool), k=1)
    qoff = r.qoff.copy()
    for b in range(r.K):
        qoff[b][upper] += rng.laplace(0.0, scale, size=int(upper.sum()))
    return Released(
        const=r.const + rng.laplace(0.0, scale),
        lin=r.lin + rng.laplace(0.0, scale, size=r.lin.shape),
        qdiag=r.qdiag + rng.laplace(0.0, scale, size=r.qdiag.shape),
        qoff=qoff, n=r.n, d=r.d, K=r.K,
    )


#: Largest pre-activation at which the degree-2 model of the sigmoid is still
#: trusted. sigma(z) = 1/2 + z/4 - z^3/48 + ..., so at |z| = 1 the first term
#: the expansion drops is (1/48) / (1/4) ~ 8% of the one it keeps; at |z| = 2
#: that ratio is already a third. One is where "quadratic" stops being a fair
#: description of the function.
Z_MAX = 1.0


def trust_radius_for(d: int, K: int, z_max: float = Z_MAX) -> float:
    """The largest ``||W||_F`` at which the Taylor surrogate is trustworthy.

    Derived from public quantities only -- the feature range, the layer widths
    and the sigmoid -- so choosing it reads nothing from the data and costs
    nothing in privacy. This is the conservative alternative to tuning it by
    reconstruction error, which would select on ``D`` through a channel the
    mechanism does not account for and quietly void the stated epsilon.

    The surrogate is accurate where every pre-activation is small. Two layers
    feed the sigmoid: the encoder sees ``x W`` with ``x in [0, 1]^d``, so
    ``||x||_2 <= sqrt(d)``; the decoder sees ``h W^T`` with ``h in (0, 1)^K``,
    so ``||h||_2 <= sqrt(K)``. A column or row of ``W`` has norm at most
    ``||W||_F``, so by Cauchy-Schwarz every pre-activation in either layer is
    bounded by ``sqrt(max(d, K)) * ||W||_F``. Requiring that to stay within
    ``z_max`` gives

        r = z_max / sqrt(max(d, K))

    This is a worst-case bound -- it is attained only by an all-ones record
    and a ``W`` whose whole norm sits in one column -- so it is smaller than
    the radius that would empirically minimise the loss. That gap is the price
    of a radius that can be stated in the paper without a privacy caveat.
    """
    if d <= 0 or K <= 0:
        raise ValueError(f"d and K must be positive, got d={d}, K={K}")
    return float(z_max) / float(np.sqrt(max(d, K)))


def solve(
    coeffs: Coefficients,
    ridge: float = 1e-6,
    trust_radius: Union[float, str, None] = "auto",
) -> np.ndarray:
    """Minimise the (noisy) quadratic surrogate, returning ``W`` of shape (d, K).

    The reference sketch runs Adam on the surrogate. That only converges when
    the Hessian is positive definite, and here it is not -- even without noise
    the expansion point ``W = 0`` is a saddle -- so an unconstrained quadratic is
    unbounded below. With a trust radius the problem is the classical
    trust-region subproblem, which is solved exactly (:func:`trust_region_step`)
    for any Hessian, definite or not. Post-processing on the noisy
    coefficients: no privacy cost.

    ``trust_radius`` caps ``||W||_F`` because the surrogate is a *local* model.
    Expanding about ``W = 0`` and then jumping to that quadratic's global
    minimiser routinely lands far outside the neighbourhood where the expansion
    is accurate -- on a small sample the full Newton step reaches ``||W|| ~ 0.7``
    and makes the true reconstruction loss *worse* than ``W = 0``, even with no
    noise at all. Since ``-H^-1 g`` is a descent direction once ``H`` is PSD, a
    damped step along it is what actually improves the objective.

    ``"auto"`` (the default) derives the radius from ``d`` and ``K`` alone via
    :func:`trust_radius_for`. A float overrides it -- legitimate when it comes
    from a derivation or from data disjoint from ``D``, a privacy leak when it
    comes from sweeping reconstruction error on ``D``. ``None`` takes the
    undamped step, which exists for the tests.
    """
    eigvals, eigvecs = np.linalg.eigh(coeffs.hess)
    radius = resolve_trust_radius(trust_radius, coeffs.d, coeffs.K)
    if radius is None:
        # Undamped (tests only): Newton step on the PSD-clipped Hessian.
        floor = max(ridge, ridge * float(np.max(np.abs(eigvals))) if eigvals.size else ridge)
        H_psd = (eigvecs * np.maximum(eigvals, floor)) @ eigvecs.T
        return np.linalg.solve(H_psd, -coeffs.grad).reshape(coeffs.d, coeffs.K)
    W_flat = eigvecs @ trust_region_step(eigvals, eigvecs.T @ coeffs.grad, radius)
    return W_flat.reshape(coeffs.d, coeffs.K)


def trust_region_step(eigvals: np.ndarray, g: np.ndarray, radius: float) -> np.ndarray:
    """Exact minimiser of ``g.w + 1/2 w' diag(eigvals) w`` subject to ``||w|| <= radius``.

    In the Hessian's eigenbasis. The classical characterisation (Moré and
    Sorensen 1983): ``w = -(Lambda + lam I)^-1 g`` with ``lam >= max(0, -min
    eigval)``, and ``lam = 0`` only if that step is interior. ``lam`` is found by
    bisection on ``||w(lam)|| = radius``; in the "hard case" (``g`` has no
    component along the most negative direction) the step is completed along
    that eigenvector up to the boundary.

    This replaces an earlier solve that clipped eigenvalues at ``1e-6 * max|eig|``
    and then rescaled ``-H^-1 g`` to the radius. The noise-free surrogate at
    ``W = 0`` is already indefinite (a saddle) and its Hessian has near-zero
    eigenvalues; dividing by the tiny floor let Laplace noise in those
    directions dominate ``W`` at *every* epsilon (cosine to the noise-free
    solution ~0.01 even at epsilon = 10), which is why the outputs did not
    change with epsilon. Like the clipping, this is post-processing of the
    noisy coefficients and costs no privacy.
    """
    radius = float(radius)
    if radius <= 0:
        return np.zeros_like(g)
    lam_min = float(eigvals.min())

    def step(lam):
        return -g / (eigvals + lam)

    if lam_min > 0:
        w = step(0.0)
        if np.linalg.norm(w) <= radius:
            return w
    lo = max(0.0, -lam_min)
    scale = max(1.0, float(np.max(np.abs(eigvals))), float(np.linalg.norm(g)) / radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        at_lo = step(lo + 1e-12 * scale)
    if np.all(np.isfinite(at_lo)) and np.linalg.norm(at_lo) <= radius:
        # hard case: move along the most negative direction to the boundary
        w = np.where(np.isfinite(at_lo), at_lo, 0.0)
        e = np.zeros_like(g)
        e[int(np.argmin(eigvals))] = 1.0
        extra = np.sqrt(max(radius ** 2 - float(w @ w), 0.0))
        return w + extra * e
    hi = lo + scale
    while np.linalg.norm(step(hi)) > radius:
        hi = lo + 2.0 * (hi - lo)
    lo_b = lo + 1e-12 * scale
    for _ in range(200):
        mid = 0.5 * (lo_b + hi)
        if np.linalg.norm(step(mid)) > radius:
            lo_b = mid
        else:
            hi = mid
    return step(hi)


def resolve_trust_radius(
    trust_radius: Union[float, str, None], d: int, K: int
) -> Optional[float]:
    """Turn the ``trust_radius`` argument into a number, or ``None`` for undamped."""
    if trust_radius is None:
        return None
    if isinstance(trust_radius, str):
        if trust_radius != "auto":
            raise ValueError(f"trust_radius must be 'auto', a float or None, got {trust_radius!r}")
        return trust_radius_for(d, K)
    return float(trust_radius)


def spent_epsilon(
    epsilon: float,
    trust_radius: Optional[float] = None,
    trust_radius_source: str = "a priori: z_max / sqrt(max(d, K))",
    epsilon_autoencoder: Optional[float] = None,
    epsilon_prototypes: Optional[float] = None,
    delta_autoencoder: Optional[float] = None,
    delta_prototypes: Optional[float] = None,
) -> dict:
    """What the budget bought, for the record kept alongside a fitted model.

    The trust radius is recorded with *how it was chosen*, because that is the
    fact a reviewer needs: a radius derived from public quantities leaves the
    epsilon intact, one swept on the training data does not.
    """
    return {
        "epsilon": float(epsilon),
        "mechanism": "functional (Laplace on degree-2 Taylor coefficients, one draw per "
                     "monomial) + Laplace on per-class encoding sums and counts",
        "neighbours": NEIGHBOURS,
        "composition": "sequential: epsilon = epsilon_autoencoder + epsilon_prototypes",
        "epsilon_autoencoder": epsilon_autoencoder,
        "epsilon_prototypes": epsilon_prototypes,
        "sensitivity_autoencoder": delta_autoencoder,
        "sensitivity_prototypes": delta_prototypes,
        "spent_on": "autoencoder training objective, class prototypes",
        "post_processing": "counterfactual search is free",
        "trust_radius": None if trust_radius is None else float(trust_radius),
        "trust_radius_source": trust_radius_source,
    }

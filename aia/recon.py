"""Linear reconstruction attack, adapted from synthetic data to counterfactuals.

Annamalai, Gadotti and Rocher, "A Linear Reconstruction Approach for Attribute
Inference Attacks against Synthetic Data" (USENIX Security 2024; arXiv
2301.10053; code at github.com/synthetic-society/recon-synth). This module
follows the paper and, where the paper is silent, the authors' code. Those
places are marked "(code)" below.

Setting. D = {X | y}: n records, quasi-identifiers X, binary secret y. The
attacker knows X and sees a release S of m rows.

Adv_recon (Sec. 4.2):
  1. Queries are every 3-way marginal made of two quasi-identifiers and the
     secret, over all pairs of quasi-identifiers and all value combinations,
     with the secret fixed to 1 (code: priv_game/run_attack.py keeps
     ``target_val == 1``).
  2. Each query is answered on S *conditionally* (Sec. 4.2, code:
     priv_game/process_queries.py, ``scale_type='cond'``), in count units:
         r_j = cnt_S(A_j, v_j, y=1) * cnt_X(A_j, v_j) / cnt_S(A_j, v_j)
     When cnt_S(A_j, v_j) = 0 the code scales by n/m instead, and the
     numerator is 0 then, so r_j = 0.
  3. The attacker solves  min_t sum_j |A_j t - r_j|  subject to 0 <= t_i <= 1,
     where A_j is the 0/1 indicator of the records of X in the cell
     (code: attacks/solvers/l1_solve.py).
  4. The guess is 1 if t_u >= 0.5, else 0 (code). The ROC score is t_u. If the
     LP does not reach an optimum, the code guesses at random.

A cell that no record of X occupies gives an all-zero row with r_j = 0, since
cnt_X = 0. It adds a constant to the objective and changes no solution, so it
is dropped here. The paper's code enumerates the full value grid instead; the
two give the same answer.

Adaptation. Here S is the set of counterfactuals an explainer returned. The
quasi-identifiers can be chosen two ways (``run_recon.py --qi``):

  categorical  only the categorical features other than the secret; numeric
               features play no part.
  all          every feature other than the secret, with numeric ones cut
               into quantile bins of X. This is the paper's setting: its
               attributes are all discrete, and the authors bin ACS age into
               decades.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


# =========================================================================
@dataclass
class Grid:
    """How each quasi-identifier maps onto cells 0..K-1.

    Fitted on X alone, the attacker's knowledge, and then applied unchanged to
    S. A column is kept exact when it is categorical, or numeric with few
    distinct values. Its cells are then the values seen in X, and a value in S
    that X never contains maps to -1 and matches no query, since the paper
    builds queries from the values seen in D. Any other numeric column is cut
    into quantile bins of X. Every value then falls in a bin, with values
    outside X's range going to the end bins.
    """

    columns: List[int]
    values: List[Optional[np.ndarray]]               # exact columns: sorted values in X
    edges: Optional[List[Optional[np.ndarray]]] = None  # binned columns: interior edges

    def _edges(self, j: int) -> Optional[np.ndarray]:
        return None if self.edges is None else self.edges[j]

    def cardinality(self, j: int) -> int:
        edges = self._edges(j)
        return len(self.values[j]) if edges is None else len(edges) + 1

    def encode(self, M: np.ndarray) -> np.ndarray:
        out = np.full((M.shape[0], len(self.columns)), -1, dtype=np.int64)
        for j, col in enumerate(self.columns):
            edges = self._edges(j)
            if edges is not None:
                out[:, j] = np.digitize(M[:, col], edges)
                continue
            vals = self.values[j]
            pos = np.clip(np.searchsorted(vals, M[:, col]), 0, len(vals) - 1)
            out[:, j] = np.where(np.isclose(vals[pos], M[:, col]), pos, -1)
        return out

    def discretise(self, M: np.ndarray) -> np.ndarray:
        """``M[:, columns]`` as the attacker records it.

        Exact columns keep their values, and binned columns become bin
        indices. This is the representation the uniqueness test, Adv_dcr and
        Adv_infer use, matching the authors' preprocessing, which turns age
        into decades and leaves every other attribute as its category code.
        With no binned column it is just ``M[:, columns]``.
        """
        out = np.asarray(M, dtype=np.float64)[:, self.columns].copy()
        for j, col in enumerate(self.columns):
            edges = self._edges(j)
            if edges is not None:
                out[:, j] = np.digitize(M[:, col], edges)
        return out


def fit_grid(X: np.ndarray, columns: Sequence[int], cat_feat: Sequence[int],
             bins: Optional[int] = None) -> Grid:
    """A grid over ``columns``.

    Without ``bins``, every column must be categorical, and numeric ones are
    refused. With ``bins``, a numeric column with more than ``bins`` distinct
    values in X is cut at its quantiles into at most ``bins`` bins. One with
    fewer distinct values is kept exact.
    """
    cat = set(cat_feat)
    numeric = sorted(set(columns) - cat)
    if numeric and bins is None:
        raise ValueError(f"numeric columns {numeric} are not quasi-identifiers here")
    values, edges = [], []
    for col in columns:
        distinct = np.unique(X[:, col])
        if col in cat or len(distinct) <= bins:
            values.append(distinct)
            edges.append(None)
        else:
            qs = np.quantile(X[:, col], np.linspace(0, 1, bins + 1)[1:-1])
            values.append(None)
            edges.append(np.unique(qs))
    return Grid(list(columns), values, edges if any(e is not None for e in edges) else None)


def secret_bits(column: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """A binary secret as 0/1 over its two-value ``domain``, sorted ascending.

    Any value outside the domain becomes -1.
    """
    if len(domain) != 2:
        raise ValueError(f"the attack needs a binary secret, got {len(domain)} values")
    bits = np.full(len(column), -1, dtype=np.int64)
    bits[np.isclose(column, domain[0])] = 0
    bits[np.isclose(column, domain[1])] = 1
    return bits


# =========================================================================
def conditional_queries(
    Xg: np.ndarray, Sg: np.ndarray, S_bits: np.ndarray, grid: Grid,
    order: int = 3, scale: str = "cond",
) -> Tuple[sparse.csr_matrix, np.ndarray, int]:
    """The measurement system ``A t ~ r`` for Adv_recon, in count units.

    Each query fixes ``order - 1`` quasi-identifiers and secret = 1. ``scale``
    chooses how S's answers are put on D's scale, following the two options in
    the authors' code:

      ``cond``    r = cnt_S(cell, y=1) * cnt_X(cell) / cnt_S(cell)   (Adv_recon)
      ``normal``  r = cnt_S(cell, y=1) * n / m

    Returns ``(A, r, n_sets)``. ``A`` is a ``q x n`` 0/1 matrix and
    ``n_sets`` is the number of quasi-identifier sets.
    """
    n, p = Xg.shape
    m = Sg.shape[0]
    k = order - 1
    if not 1 <= k <= p:
        raise ValueError(f"order {order} needs between 1 and {p} quasi-identifiers "
                         f"besides the secret, there are {p}")
    sets = list(combinations(range(p), k))

    rows, cols, r = [], [], []
    q = 0
    for attrs in sets:
        x_cell = np.zeros(n, dtype=np.int64)
        s_cell = np.zeros(m, dtype=np.int64)
        s_ok = np.ones(m, dtype=bool)
        for a in attrs:
            K = grid.cardinality(a)
            x_cell = x_cell * K + Xg[:, a]
            s_cell = s_cell * K + np.maximum(Sg[:, a], 0)
            s_ok &= Sg[:, a] >= 0
        cells, x_inv, x_cnt = np.unique(x_cell, return_inverse=True, return_counts=True)
        x_inv = x_inv.ravel()
        pos = np.clip(np.searchsorted(cells, s_cell), 0, max(len(cells) - 1, 0))
        s_ok &= cells[pos] == s_cell
        s_cnt = np.bincount(pos[s_ok], minlength=len(cells)).astype(float)
        s_one = np.bincount(pos[s_ok & (S_bits == 1)], minlength=len(cells)).astype(float)

        if scale == "cond":
            factor = np.where(s_cnt > 0, x_cnt / np.maximum(s_cnt, 1), n / max(m, 1))
        elif scale == "normal":
            factor = np.full(len(cells), n / max(m, 1))
        else:
            raise ValueError(f"unknown scale {scale!r}")

        rows.append(q + x_inv)
        cols.append(np.arange(n))
        r.append(s_one * factor)
        q += len(cells)

    A = sparse.csr_matrix(
        (np.ones(sum(len(x) for x in rows)),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=(q, n),
    )
    return A, np.concatenate(r), len(sets)


def solve_reconstruction(A: sparse.csr_matrix, r: np.ndarray,
                         rng: Optional[np.random.Generator] = None
                         ) -> Tuple[np.ndarray, bool]:
    """``argmin_t ||A t - r||_1`` subject to ``0 <= t <= 1``.

    The error is split as ``A t - r = e1 + e2`` with ``e1 >= 0`` and
    ``e2 <= 0``, and the objective is ``sum(e1) - sum(e2)``, as in
    l1_solve.py. That code uses Gurobi; this uses HiGHS, which solves the same
    LP. Returns ``(t, solved)``. If the solve fails, ``t`` is random 0/1, as
    in the code.
    """
    q, n = A.shape
    I = sparse.identity(q, format="csr")
    A_eq = sparse.hstack([A, -I, -I], format="csr")
    c = np.concatenate([np.zeros(n), np.ones(q), -np.ones(q)])
    bounds = [(0.0, 1.0)] * n + [(0.0, None)] * q + [(None, 0.0)] * q
    res = linprog(c, A_eq=A_eq, b_eq=r, bounds=bounds, method="highs")
    if res.status != 0:
        rng = rng or np.random.default_rng()
        return rng.integers(0, 2, size=n).astype(float), False
    return res.x[:n], True


def recon_guess(t_u: float) -> int:
    """The paper rounds t_u; the code sends 0.5 to 1."""
    return int(t_u >= 0.5)


# =========================================================================
def dcr_attack(x_u: np.ndarray, S: np.ndarray, secret_col: int,
               domain: np.ndarray) -> Tuple[int, float]:
    """Adv_dcr (Sec. 4.3), as priv_game/run_attack.py computes it.

    ``x_u`` and ``S`` are full records on the attack's columns in their
    integer codes. The secret column is included, and every other column is
    a categorical quasi-identifier. The attack places each candidate secret
    in ``x_u`` and takes the one whose L2 distance to its nearest row of S is
    smaller. Ties go to 1, and the score is d0 / (d0 + d1).

    The code has one special case. If both candidate records appear verbatim
    in S, it compares how often each appears, and ties go to 1. The code
    assigns no score in that case, so the score here is the share of exact
    matches with secret 1.
    """
    u0, u1 = x_u.astype(float).copy(), x_u.astype(float).copy()
    u0[secret_col], u1[secret_col] = domain[0], domain[1]
    n0 = int(np.all(np.isclose(S, u0), axis=1).sum())
    n1 = int(np.all(np.isclose(S, u1), axis=1).sum())
    if n0 > 0 and n1 > 0:
        return (0 if n0 > n1 else 1), n1 / (n0 + n1)
    d0 = float(np.sqrt(((S - u0) ** 2).sum(axis=1)).min())
    d1 = float(np.sqrt(((S - u1) ** 2).sum(axis=1)).min())
    score = d0 / (d0 + d1) if d0 + d1 > 0 else 0.5
    return (0 if d0 < d1 else 1), score


def infer_attack(S_qi: np.ndarray, S_bits: np.ndarray, x_u_qi: np.ndarray,
                 seed: int) -> Tuple[int, float]:
    """Adv_infer (Sec. 4.3): a default random forest trained on S.

    The features are the quasi-identifier codes, and the model predicts the
    secret for x_u. The score is P(secret = 1). The authors' analysis script
    feeds P(secret = 0) into roc_auc_score, which looks like an inversion, so
    this reports the AUC of the positive class instead. ``random_state`` is
    fixed for reproducibility; the code leaves it unset.
    """
    from sklearn.ensemble import RandomForestClassifier
    ok = S_bits >= 0
    classes = np.unique(S_bits[ok])
    if len(classes) < 2:
        only = int(classes[0]) if len(classes) else 0
        return only, float(only)
    clf = RandomForestClassifier(random_state=seed)
    clf.fit(S_qi[ok], S_bits[ok])
    p1 = float(clf.predict_proba(x_u_qi[None, :])[0, list(clf.classes_).index(1)])
    return int(clf.predict(x_u_qi[None, :])[0]), p1

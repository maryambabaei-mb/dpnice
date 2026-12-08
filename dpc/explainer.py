"""Stage B: search for a counterfactual near a private prototype.

The budget is spent at fit time, in two sequential parts: ``(1 - proto_share)
* epsilon`` on the autoencoder's objective (:mod:`dpc.functional`) and
``proto_share * epsilon`` on the class prototypes, released as Laplace-noised
per-class sums of encodings and counts. (Yang et al.'s Eq. 14 averages the
training encodings with no noise, which their DP argument does not cover;
version 1 of this package did the same.) The search below only uses the
decoder and the noisy prototypes, so by post-processing immunity it inherits
the same epsilon no matter how many queries it answers.

The search minimises the paper's three-term objective over a latent
perturbation ``delta``::

    alpha * L_pred  +  beta * L_dist  +  gamma * L_prot

    L_pred  push f(decode(rho_s + delta)) towards the target class
    L_dist  || decode(rho_s + delta) - q ||, keep it relevant to this query
    L_prot  || delta ||, keep it near the prototype and so near the manifold

One deliberate departure from the reference sketch
--------------------------------------------------
That sketch backpropagates ``cross_entropy(f(x_hat), s)`` through ``f``. The
models in this project are random forests and gradient-boosted trees, which
have no gradient to take. ``L_pred`` is therefore ``1 - p_target`` read off
``predict_fn``, and the whole objective is minimised with a derivative-free
optimiser. That is viable because ``delta`` lives in the latent space, whose
width ``K`` is small -- typically 4 to 16 -- rather than in the feature space.

The interface deliberately mirrors NICE's, so that the attacks in ``aia/`` can
drive this explainer without modification:

    explain(X, target_class="other") -> (1, d) array or None
    .distance_metric.measure(X1, X2)
    .data.predict_fn(X)

``optimization`` is reported as ``"none"``. That is what
:class:`aia.locking.LockedExplainer` checks to decide whether it can pin the
neighbour's columns to the query -- and here there is no neighbour to pin, so
locking is genuinely inapplicable rather than merely skipped. The direct attack
still works: it reads the sensitive slot out of whatever counterfactual comes
back.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np

from .autoencoder import TiedAutoencoder
from .functional import (
    assemble, perturb, prototype_sensitivity, released, resolve_trust_radius,
    sensitivity, solve, spent_epsilon,
)

#: Version of the release. 2 = per-monomial noise with the d-dependent
#: sensitivity, and Laplace-noised prototypes. Version-1 artifacts (Delta =
#: 4(K+1), noise-free prototypes) are not private releases and must not load.
MECHANISM_VERSION = 2

#: Default share of epsilon spent on the class prototypes.
DEFAULT_PROTO_SHARE = 0.25
from .scaling import Scaler


class _DataAdapter:
    """The handful of attributes NICE's HEOM and the attacks expect to find."""

    def __init__(self, X_train, y_train, cat_feat, num_feat, predict_fn, eps=1e-11):
        self.X_train = X_train
        self.y_train = y_train
        self.cat_feat = list(cat_feat)
        self.num_feat = list(num_feat)
        self.predict_fn = predict_fn
        self.eps = eps
        self.X = None            # set per call, mirroring NICE's data object


class DPCExplainer:
    """Differentially private counterfactuals via the functional mechanism."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        X_train: np.ndarray,
        cat_feat: Sequence[int],
        num_feat: Sequence[int],
        y_train: Optional[np.ndarray] = None,
        epsilon: float = 1.0,
        K: int = 8,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.1,
        max_iter: int = 12,
        n_candidates: int = 192,
        elite_frac: float = 0.15,
        trust_radius: Union[float, str, None] = "auto",
        random_state: Optional[int] = None,
        public_domain=None,
        proto_share: float = DEFAULT_PROTO_SHARE,
    ):
        if not 0.0 < float(proto_share) < 1.0:
            raise ValueError(f"proto_share must be in (0, 1), got {proto_share}")
        self.proto_share = float(proto_share)
        self.predict_fn = predict_fn
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.K = int(K)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.max_iter = int(max_iter)
        self.n_candidates = int(n_candidates)
        self.elite_frac = float(elite_frac)
        self.trust_radius = trust_radius
        self.public_domain = public_domain
        self.rng = np.random.default_rng(random_state)

        # What the attacks introspect.
        self.optimization = "none"
        self.data = _DataAdapter(self.X_train, y_train, cat_feat, num_feat, predict_fn)
        self.distance_metric = self._build_metric()

        self._fit(y_train)

    # -- Stage A ---------------------------------------------------------
    def _fit(self, y_train: Optional[np.ndarray]) -> None:
        self.scaler = Scaler.fit(self.X_train, self.data.cat_feat, public_domain=self.public_domain)
        Z = self.scaler.transform(self.X_train)

        d = Z.shape[1]
        self.epsilon_autoencoder = self.epsilon * (1.0 - self.proto_share)
        self.epsilon_prototypes = self.epsilon * self.proto_share

        # (1) the autoencoder: functional mechanism, one Laplace draw per monomial
        self.noisy_released = perturb(released(Z, self.K), self.epsilon_autoencoder, self.rng)
        self.noisy_coefficients = assemble(self.noisy_released)
        # Resolved once and recorded: 'auto' derives it from (d, K) alone,
        # which is the only choice that leaves the stated epsilon intact.
        self.trust_radius_ = resolve_trust_radius(self.trust_radius, d, self.K)
        W = solve(self.noisy_coefficients, trust_radius=self.trust_radius_)
        self.ae = TiedAutoencoder(W)

        # (2) the prototypes: Laplace on per-class sums of encodings and counts.
        # Labels come from the model, not the ground truth: the prototypes have
        # to describe the classes the *target model* separates. The class list
        # is the model's output width -- public -- not the labels that occur in
        # the data, whose presence would itself be a statistic of D.
        proba = np.asarray(self.predict_fn(self.X_train.copy()))
        n_classes = proba.shape[1]
        labels = proba.argmax(axis=1) if y_train is None else np.asarray(y_train).astype(int)
        H = self.ae.encode(Z)
        scale = prototype_sensitivity(self.K) / self.epsilon_prototypes
        self.prototypes: Dict[int, np.ndarray] = {}
        for s in range(n_classes):
            members = labels == s
            noisy_sum = H[members].sum(axis=0) + self.rng.laplace(0.0, scale, size=self.K)
            noisy_count = float(members.sum()) + self.rng.laplace(0.0, scale)
            # post-processing: a mean of encodings lies in [0, 1]^K
            self.prototypes[s] = np.clip(noisy_sum / max(noisy_count, 1.0), 0.0, 1.0)

        self.privacy = spent_epsilon(
            self.epsilon, self.trust_radius_,
            trust_radius_source=(
                "a priori: z_max / sqrt(max(d, K))" if self.trust_radius == "auto"
                else "caller-supplied -- verify it was not tuned on the training data"
            ),
            epsilon_autoencoder=self.epsilon_autoencoder,
            epsilon_prototypes=self.epsilon_prototypes,
            delta_autoencoder=sensitivity(d, self.K),
            delta_prototypes=prototype_sensitivity(self.K),
        )
        self.privacy["mechanism_version"] = MECHANISM_VERSION
        self.reconstruction_mse = self.ae.reconstruction_mse(Z)

    def _build_metric(self):
        """Reuse NICE's HEOM so distances are comparable across explainers."""
        from nice.utils.distance import HEOM, MinMaxDistance
        return HEOM(self.data, MinMaxDistance)

    # -- persistence -------------------------------------------------------
    # The fitted object is the private release: the noisy coefficients, the
    # weights solved from them, the prototypes. Saving it and loading it back
    # is what lets counterfactual generation and every attack consume *one*
    # release rather than each refitting their own. The model's predict_fn is
    # not part of the release and is not pickled -- it would drag the whole
    # forest into the file -- so a loaded explainer must be given one back via
    # :meth:`attach` before it can explain anything.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["predict_fn"] = None
        data = state["data"]
        state["data"] = _DataAdapter(
            data.X_train, data.y_train, data.cat_feat, data.num_feat, None, data.eps
        )
        state["distance_metric"] = None      # rebuilt on attach; it holds `data`
        return state

    def attach(self, predict_fn: Callable[[np.ndarray], np.ndarray]) -> "DPCExplainer":
        """Reconnect a loaded explainer to the model it explains."""
        self.predict_fn = predict_fn
        self.data.predict_fn = predict_fn
        self.distance_metric = self._build_metric()
        return self

    def signature(self) -> Dict[str, Any]:
        """What identifies this release, for checking a loaded artifact matches."""
        return {
            "mechanism_version": getattr(self, "privacy", {}).get("mechanism_version", 1),
            "proto_share": getattr(self, "proto_share", None),
            "epsilon": self.epsilon,
            "K": self.K,
            "trust_radius": float(self.trust_radius_),
            "n_train": int(self.X_train.shape[0]),
            "d": int(self.X_train.shape[1]),
            "domain_declared": (
                None if self.public_domain is None else self.public_domain.all_declared()
            ),
        }

    # -- Stage B ---------------------------------------------------------
    def _decode(self, latent: np.ndarray) -> np.ndarray:
        """Latent point -> a record in the model's own feature space."""
        z_hat = self.ae.decode(latent.reshape(1, -1))
        return self.scaler.inverse(z_hat, snap=True)

    def explain(
        self, X: np.ndarray, target_class: Any = "other", **kwargs
    ) -> Optional[np.ndarray]:
        """A counterfactual for ``X``, or ``None`` if the search never flipped."""
        q = np.atleast_2d(np.asarray(X, dtype=np.float64)).copy()
        self.data.X = q
        proba = self.predict_fn(q.copy())
        current = int(np.asarray(proba).reshape(-1).argmax())

        if target_class == "other":
            targets = [c for c in self.prototypes if c != current]
        elif isinstance(target_class, (list, tuple, np.ndarray)):
            targets = [int(c) for c in target_class]
        else:
            targets = [int(target_class)]
        targets = [t for t in targets if t in self.prototypes]
        if not targets:
            return None

        best, best_cost = None, np.inf
        q_scaled = self.scaler.transform(q)[0]

        for target in targets:
            found = self._search(q_scaled, self.prototypes[target], target)
            if found is not None and found[1] < best_cost:
                best, best_cost = found[0], found[1]
            if best is not None:
                break

        return None if best is None else best.reshape(1, -1)

    def _costs(self, deltas: np.ndarray, rho: np.ndarray,
               q_scaled: np.ndarray, target: int):
        """Score a whole batch of candidate perturbations in one model call.

        Batching is the point. A derivative-free search over ``delta`` needs
        hundreds of objective evaluations, and each one has to ask the target
        model for a prediction. Asking once per candidate costs a scikit-learn
        call per evaluation and dominates everything else; asking once per
        *generation*, with all the candidates stacked into a single matrix, is
        the same number of predictions at a fraction of the overhead.
        """
        latent = rho[None, :] + deltas
        z_hat = self.ae.decode(latent)
        x_hat = self.scaler.inverse(z_hat, snap=True)
        proba = np.asarray(self.predict_fn(x_hat.copy()))

        l_pred = 1.0 - proba[:, target]
        l_dist = np.linalg.norm(z_hat - q_scaled[None, :], axis=1)
        l_prot = np.linalg.norm(deltas, axis=1)
        cost = self.alpha * l_pred + self.beta * l_dist + self.gamma * l_prot
        return cost, x_hat, proba.argmax(axis=1)

    def _search(self, q_scaled, rho, target):
        """Cross-entropy method over ``delta``: sample, keep the elite, refit.

        A population method rather than a local one because the objective is a
        step function in disguise -- ``L_pred`` only moves when the decoded
        record crosses one of the forest's thresholds, so a local search sits on
        a plateau and stops. Sampling a spread of candidates and tightening
        around whatever scored best sidesteps that, and every generation costs
        exactly one call to the model.
        """
        mean = np.zeros(self.K)
        std = np.full(self.K, 1.0)
        n_elite = max(2, int(round(self.elite_frac * self.n_candidates)))
        best, best_cost = None, np.inf

        for _ in range(self.max_iter):
            deltas = self.rng.normal(mean, std, size=(self.n_candidates, self.K))
            deltas[0] = mean                      # always keep the incumbent
            cost, x_hat, argmax = self._costs(deltas, rho, q_scaled, target)

            valid = argmax == target
            if valid.any():
                i = int(np.flatnonzero(valid)[np.argmin(cost[valid])])
                if cost[i] < best_cost:
                    best, best_cost = x_hat[i].copy(), float(cost[i])

            elite = deltas[np.argsort(cost)[:n_elite]]
            mean = elite.mean(axis=0)
            std = elite.std(axis=0) + 1e-3        # never fully collapse
            if float(np.max(std)) < 1e-2 and best is not None:
                break                              # converged and already valid

        return None if best is None else (best, best_cost)

    def __repr__(self) -> str:
        return (f"DPCExplainer(epsilon={self.epsilon:g}, K={self.K}, "
                f"alpha={self.alpha:g}, beta={self.beta:g}, gamma={self.gamma:g})")

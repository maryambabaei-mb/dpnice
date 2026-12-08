import numpy as np


class RecordPrivatiser:
    """Privatise whole neighbour records: Laplace on numeric features,
    randomised response on categorical ones.

    This runs once per explanation, directly after the exponential mechanism
    has picked the neighbour indices and before any counterfactual search.
    Everything downstream -- which features differ from the query, which
    substitution the reward function prefers -- is post-processing of these
    noisy records and spends no further budget.

    Accounting
    ----------
    Each record receives the full ``epsilon``, split evenly over its ``d``
    features (``epsilon / d`` per Laplace / randomised-response draw), so one
    record's release is ``epsilon``-DP by basic composition over its features.

    The ``k`` selected records are distinct training rows. Under replace-one
    (bounded) adjacency two neighbouring datasets differ in a single row, so at
    most one of the ``k`` released records changes. Conditioned on the indices
    -- the exponential mechanism's output -- the ``k`` releases therefore
    compose in *parallel*: the value release costs ``epsilon``, not
    ``k * epsilon``. Together with the selection, an explanation costs
    ``epsilon_selection + epsilon`` by (adaptive) sequential composition.

    Public parameters
    -----------------
    The Laplace sensitivity (a feature's range), the clip range and the
    categorical level sets must be *public* for the guarantee to hold. Pass
    them from a declared domain (``dataloader.domain.PublicDomain``). The
    ``X_train`` fallback keeps the class runnable standalone, but bounds read
    off the data are a statistic of the data that ``epsilon`` does not cover;
    :attr:`public_bounds` records which case applies. Dicts are keyed by
    column index.
    """

    def __init__(self, data, random_state=None,
                 num_sensitivity=None, num_bounds=None, cat_domain=None):
        self.data = data
        self.rng = np.random.default_rng(random_state)

        X_train = self.data.X_train
        self.public_bounds = (
            num_sensitivity is not None and num_bounds is not None and cat_domain is not None
        )
        if num_sensitivity is not None:
            self.num_sensitivity = {int(c): float(v) for c, v in dict(num_sensitivity).items()}
        else:
            self.num_sensitivity = {
                c: float(X_train[:, c].max() - X_train[:, c].min()) for c in self.data.num_feat
            }
        if num_bounds is not None:
            self.num_bounds = {int(c): (float(lo), float(hi)) for c, (lo, hi) in dict(num_bounds).items()}
        else:
            self.num_bounds = {
                c: (float(X_train[:, c].min()), float(X_train[:, c].max())) for c in self.data.num_feat
            }
        if cat_domain is not None:
            self.cat_domain = {int(c): np.asarray(v, dtype=float) for c, v in dict(cat_domain).items()}
        else:
            self.cat_domain = {c: np.unique(X_train[:, c]) for c in self.data.cat_feat}

    # -- the two per-value mechanisms -------------------------------------
    def laplace(self, value, feature, epsilon):
        """Numeric feature: add Laplace noise scaled to the feature's range."""
        sensitivity = self.num_sensitivity.get(feature, 1.0)
        if sensitivity <= 0.0:
            return value
        noisy = value + self.rng.laplace(0.0, sensitivity / epsilon)
        # Post-DP clip: a function of the noisy value and the (public) bounds
        # only, so it is free. Rounding integer features is left to the
        # caller's domain projection, keeping this exactly Laplace-then-clip.
        low, high = self.num_bounds[feature]
        return float(np.clip(noisy, low, high))

    def randomised_response(self, value, feature, epsilon):
        """Categorical feature: keep the true level with probability
        ``e^eps / (e^eps + m - 1)``, otherwise pick uniformly among the rest."""
        domain = self.cat_domain[feature]
        m = domain.size
        if m <= 1:
            return value
        keep = np.exp(epsilon) / (np.exp(epsilon) + m - 1)
        if self.rng.random() < keep:
            return value
        others = domain[domain != value]
        if others.size == 0:
            return value
        return float(self.rng.choice(others))

    def privatise(self, value, feature, epsilon):
        if epsilon is None or epsilon == np.inf:
            return value
        if feature in self.cat_domain:
            return self.randomised_response(value, feature, epsilon)
        return self.laplace(value, feature, epsilon)

    # -- whole records -----------------------------------------------------
    def privatise_records(self, NN, epsilon):
        """Return a privatised copy of every row in ``NN``.

        Every feature of every row is perturbed with ``epsilon / d``.
        ``epsilon=None`` returns the rows unchanged; that is the non-private
        ablation and carries no guarantee for the copied values.
        """
        NN = np.atleast_2d(np.array(NN, dtype=np.float64, copy=True))
        if epsilon is None or epsilon == np.inf:
            return NN
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        d = NN.shape[1]
        epsilon_per_feature = epsilon / d
        for j in range(NN.shape[0]):
            for c in range(d):
                NN[j, c] = self.privatise(NN[j, c], c, epsilon_per_feature)
        return NN

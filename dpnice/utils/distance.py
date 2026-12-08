import numpy as np
from abc import ABC,abstractmethod

class NumericDistance(ABC):
    @abstractmethod
    def __init__(self):
        pass
    @abstractmethod
    def measure(self):
        pass


class DistanceMetric(ABC):
    @abstractmethod
    def __init__(self):
        pass
    @abstractmethod
    def measure(self):
        pass

class StandardDistance(NumericDistance):
    def __init__(self,X_train:np.ndarray,num_feat:list,eps):
        self.num_feat = num_feat
        self.scale = X_train[:,num_feat].std(axis=0, dtype=np.float64)
        self.scale[self.scale < eps] = eps
    def measure(self,X1,X2):
        distance = X2[:,self.num_feat].copy()
        distance = abs(distance - X1[0, self.num_feat]) / self.scale
        distance = np.sum(distance,axis=1)
        return distance

class MinMaxDistance(NumericDistance):
    def __init__(self,X_train:np.ndarray,num_feat:list,eps):
        self.num_feat = num_feat
        self.scale = X_train[:, num_feat].max(axis=0) - X_train[:, num_feat].min(axis=0)
        self.scale[self.scale < eps] = eps
    def measure(self,X1,X2):
        distance = X2[:,self.num_feat].copy()
        distance = abs(distance - X1[0, self.num_feat]) / self.scale
        distance = np.sum(distance,axis=1)
        return distance


class HEOM(DistanceMetric):
    def __init__(self, data, numeric_distance:NumericDistance):
        self.data = data
        self.numeric_distance = numeric_distance(data.X_train,data.num_feat,data.eps)
    def measure(self,X1,X2):
        num_distance = self.numeric_distance.measure(X1,X2)
        cat_distance = np.sum(X2[:, self.data.cat_feat] != X1[0, self.data.cat_feat],axis=1)
        distance = num_distance + cat_distance
        return distance

class NearestNeighbour:
    """Neighbour selection, exactly or under the exponential mechanism.

    With ``epsilon=None`` this is the original NICE behaviour: return the
    ``argmin`` over the candidate distances. With a finite ``epsilon`` the
    neighbour is *sampled* instead, with probability falling off exponentially
    in its distance from the query — so the explanation stops being a
    deterministic function of one training record.

    Parameters
    ----------
    d_max
        Where utility saturates, and therefore the sensitivity of the utility
        function. Defaults to the number of features, the most a HEOM distance
        can reach with min-max normalised numerics. Smaller means less noise
        but a flatter ordering; larger keeps the ordering but weakens the
        mechanism.
    random_state
        Seed for the sampler. ``numpy``'s generator is not cryptographically
        secure — fine for research, not for adversarial deployment.
    """

    def __init__(self,data,distance_metric:DistanceMetric,d_max=None,random_state=None):
        self.data = data
        self.distance_metric = distance_metric
        self.d_max = d_max
        self.rng = np.random.default_rng(random_state)

    def find_neighbour(self,X,epsilon=None,k=1,composition='sequential'):
        """Return the ``k`` selected neighbours, shape ``(k, n_features)``.

        ``k=1`` reproduces the original single-neighbour contract, and
        ``epsilon=None`` the original exact ``argmin`` over eligible candidates.

        The two branches deliberately score *different* sets. The exact branch
        is the original algorithm and looks only at ``candidates_view``. The
        private branch scores **every** training row and penalises the
        ineligible ones, because the eligibility mask is itself a function of
        the data — see :meth:`exponential_mechanism`.

        ``composition`` picks how ``epsilon`` is spread over the ``k`` draws;
        see :meth:`exponential_mechanism` for what each choice means.
        """
        if epsilon is None or epsilon == np.inf:
            distances = self.distance_metric.measure(X,self.data.candidates_view)
            k = int(min(k, distances.size))
            idx = np.argsort(distances, kind='stable')[:k]
            # Provenance: the selected rows' indices into X_train.
            self.last_idx = np.flatnonzero(self.data.mask)[idx]
            return self.data.candidates_view[idx, :].copy()

        distances = self.distance_metric.measure(X,self.data.X_train)
        k = int(min(k, distances.size))
        idx = self.exponential_mechanism(
            distances, epsilon, k, eligible=self.data.mask, composition=composition
        )
        self.last_idx = np.asarray(idx).ravel()   # provenance: indices into X_train
        return self.data.X_train[idx, :].copy()

    def exponential_mechanism(self,distances,epsilon,k=1,eligible=None,composition='sequential'):
        """Sample ``k`` training-row indices without replacement.

        Utility is ``u_i = -min(d_i, d_max)``, so replacing one training row
        moves a single utility by at most ``d_max`` — that cap is what bounds
        the sensitivity. Row ``i`` is then drawn with probability proportional
        to ``exp(epsilon * u_i / (2 * d_max))``.

        ``eligible`` is NICE's class / justification mask. Rows it excludes are
        **penalised to the minimum utility, never dropped**: the exponential
        mechanism's guarantee assumes a fixed, public set of options, and here
        the mask depends on the training labels and predictions. Slicing the
        candidate set first would leak through which options exist at all — and
        through how many there are. Scoring the full index set ``{1..n}`` keeps
        the output universe public and data-independent.

        Why this is epsilon-DP (replace-one adjacency, ``n`` public, model
        ``predict_fn`` treated as public): ``eligible_i`` depends only on row
        ``i`` (its label and the model's prediction on it), so replacing row
        ``j`` changes only ``u_j``, and ``u_j`` stays in ``[-d_max, 0]``
        whether row ``j`` is eligible or not. The sensitivity is ``d_max``
        and the output range ``{1..n}`` is fixed. Restricting the draw to the
        eligible rows instead -- as the exact branch / original NICE does --
        is *not* DP: a dataset whose only eligible row is replaced makes that
        output impossible (probability ratio unbounded), and the normaliser
        leaks the number of candidates. If the model is trained on the same
        data without DP, the mask of *every* row moves with one record and
        this argument no longer holds.

        The cost is an honest failure mode: at small ``epsilon`` the mechanism
        can return an ineligible row, one from which no counterfactual can be
        built. That is the privacy/utility trade-off made visible, not a bug.

        How ``epsilon`` is spread over the ``k`` draws is set by
        ``composition``:

        ``'sequential'`` (default)
            Each draw receives ``epsilon / k``, so the whole selection costs
            ``epsilon`` under basic composition. This is the sound choice: the
            ``k`` draws all range over the same training set, so every record
            can influence every draw and the losses add.
        ``'parallel'``
            Each draw receives the full ``epsilon``. **This does not give an
            epsilon-DP selection for k > 1.** Parallel composition requires the
            mechanisms to run on disjoint partitions of the data so that each
            record is touched exactly once; here they share one candidate pool
            and one normalising constant. Releasing ``k`` neighbours at full
            ``epsilon`` each actually costs up to ``k * epsilon``. Offered for
            comparison and ablation, not as a guarantee.

        At ``k = 1`` the two are identical, so the choice only bites once more
        than one neighbour is drawn. If you need a genuinely tighter bound for
        top-k, the direction is the bounded-range analysis of the peeling
        mechanism (Durfee & Rogers, 2019), not parallel composition.

        Sampling is direct: form the probabilities

            ``p_i = exp(score_i) / sum_j exp(score_j)``

        and draw from them. For ``k > 1`` the draw is repeated with the chosen
        row removed and the remaining probabilities renormalised.
        """
        if composition not in ('sequential', 'parallel'):
            raise ValueError(
                f"composition must be 'sequential' or 'parallel', got {composition!r}"
            )

        d_max = self.d_max
        if d_max is None:
            d_max = float(self.data.X_train.shape[1])

        # Sequential splits the budget across draws; parallel spends it in full
        # on each, which is why its k > 1 accounting does not hold up.
        #
        # NOTE: 'parallel' is kept for ablation only and is never used in any
        # reported experiment -- every run uses the default 'sequential'. It
        # is not epsilon-DP for k > 1 (see the docstring), so Theorem 1 does
        # not cover it.
        epsilon_per_draw = epsilon if composition == 'parallel' else epsilon / k

        utility = -np.minimum(distances, d_max)
        if eligible is not None:
            utility = np.where(eligible, utility, -d_max)
        scores = epsilon_per_draw * utility / (2.0 * d_max)

        # Subtracting the largest score leaves every p_i unchanged -- the shift
        # cancels between numerator and denominator -- but keeps exp() finite
        # when the scores are large.
        weights = np.exp(scores - scores.max())
        probabilities = weights / weights.sum()

        if k == 1:
            return np.array([self.rng.choice(probabilities.size, p=probabilities)])

        selected = []
        remaining = probabilities.copy()
        for _ in range(k):
            total = remaining.sum()
            if total <= 0.0:
                break  # every row with non-zero probability is already taken
            i = int(self.rng.choice(remaining.size, p=remaining / total))
            selected.append(i)
            remaining[i] = 0.0
        return np.asarray(selected, dtype=int)




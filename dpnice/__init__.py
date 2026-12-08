from dpnice.utils.distance import*
from dpnice.utils.data import data_NICE
from dpnice.utils.optimization.heuristic import best_first
from dpnice.utils.privacy import RecordPrivatiser
from dpnice.utils.optimization.reward import SparsityReward, ProximityReward, PlausibilityReward
from typing import Optional
import numpy as np

# =============================================================================
# Types and constants
# =============================================================================
CRITERIA_DIS = {'HEOM':HEOM}
CRITERIA_NRM = {'std':StandardDistance,
                'minmax':MinMaxDistance}
CRITERIA_REW = {'sparsity':SparsityReward,
                'proximity':ProximityReward,
                'plausibility':PlausibilityReward}


class NICE:
    """DP-NICE: nearest-unlike-neighbour counterfactuals under differential privacy.

    Privacy model
    -------------
    What is protected is the explainer's training set ``X_train`` under
    replace-one (bounded) adjacency: two datasets of the same, public size
    ``n`` that differ in one record.

    **The model ``predict_fn`` is treated as public.** It is an input to the
    mechanism, not part of the release: it decides which rows are eligible
    neighbours, scores the sparsity reward and checks that the answer flips
    the class. The guarantee covers what the *explanation* reveals about
    ``X_train`` and says nothing about what the model itself may leak (e.g.
    membership). This is the standard scope for DP explanations; a model
    trained on the same data must be released, or assumed released, anyway
    for the explanation to be about it.

    Also public: ``n``, ``d``, ``k`` and every bound the mechanisms are
    parameterised by -- the numeric ranges (HEOM normalisation = the EM
    utility, Laplace sensitivity, clip range) and the categorical level sets
    (randomised response). They must come from ``public_domain``; see
    :meth:`explain` for how that is enforced.

    Budget
    ------
    One explanation costs ``epsilon + epsilon_cf`` (selection + value noise).
    With ``max_queries = Q`` the explainer runs the mechanism for at most
    ``Q`` queries, so its lifetime cost to every training record is at most
    ``Q * (epsilon + epsilon_cf)`` by basic composition. Every valid answer
    from those ``Q`` runs is cached. Once the budget is spent, a query is
    answered from the cache alone -- see :meth:`_answer_from_cache` -- which
    is post-processing of earlier private outputs and spends nothing.
    """

    def __init__(
            self,
            predict_fn,
            X_train:np.ndarray,
            cat_feat:list,
            num_feat ='auto',
            y_train: Optional[np.ndarray]=None,
            optimization='sparsity',
            justified_cf:bool = True,
            distance_metric:str ='HEOM',
            num_normalization:str = 'minmax',
            auto_encoder = None,
            d_max = None,
            random_state = None,
            public_domain = None,
            max_queries: Optional[int] = None,
            allow_observed_bounds: bool = False,
            prediction_radius: Optional[float] = None):

        self.optimization = optimization
        self.num_normalization = num_normalization
        self.data = data_NICE(X_train,y_train,cat_feat,num_feat,predict_fn,justified_cf,0.00000000001)
        self.distance_metric = CRITERIA_DIS[distance_metric](self.data, CRITERIA_NRM[num_normalization])
        # `public_domain` (a dataloader.domain.PublicDomain) replaces every
        # bound this explainer would otherwise read off X_train: the numeric
        # normalisation inside HEOM -- which is the utility function of the
        # exponential mechanism, so its scale is part of that mechanism's
        # parameters -- and the Laplace / randomised-response parameters.
        # A private call refuses to run without it (see _require_public_bounds).
        self.public_domain = public_domain
        self.allow_observed_bounds = bool(allow_observed_bounds)
        if public_domain is not None and num_normalization == 'minmax':
            span = np.asarray(public_domain.span, dtype=np.float64)[self.data.num_feat]
            span[span < self.data.eps] = self.data.eps
            self.distance_metric.numeric_distance.scale = span
        # Independent streams for selection, value noise and the search: the
        # privacy argument assumes the noise is independent of the selection,
        # which one shared seed across three generators would not give.
        seed_sel, seed_noise, seed_opt = np.random.SeedSequence(random_state).spawn(3)
        self.nearest_neighbour = NearestNeighbour(
            self.data, self.distance_metric, d_max=d_max, random_state=seed_sel
        )
        domain_kwargs = {}
        if public_domain is not None:
            domain_kwargs = dict(
                num_sensitivity=public_domain.num_sensitivity(),
                num_bounds=public_domain.num_bounds(),
                cat_domain=public_domain.cat_domain(),
            )
        self.privatiser = RecordPrivatiser(self.data, random_state=seed_noise, **domain_kwargs)
        if optimization != 'none':
            self.reward_function = CRITERIA_REW[optimization](
                self.data,
                distance_metric = self.distance_metric,
                auto_encoder= auto_encoder
            )
            self.optimizer = best_first(self.data,self.reward_function,random_state=seed_opt)

        # -- lifetime query budget ------------------------------------------
        if max_queries is not None and int(max_queries) < 0:
            raise ValueError(f"max_queries must be >= 0, got {max_queries}")
        self.max_queries = None if max_queries is None else int(max_queries)
        # Predictive budget manager (Chatzikokolakis et al. 2014, adapted):
        # before running the mechanism, answer from the cache if a released
        # counterfactual lies within this HEOM distance of the query and the
        # model gives it the target class. See _predict_from_cache.
        if prediction_radius is not None:
            if float(prediction_radius) < 0:
                raise ValueError(f"prediction_radius must be >= 0, got {prediction_radius}")
            if self.max_queries is None:
                raise ValueError("prediction_radius needs max_queries: the cache it "
                                 "answers from is only kept under a query budget")
        self.prediction_radius = None if prediction_radius is None else float(prediction_radius)
        self.reset_query_budget()

    # -- budget bookkeeping ------------------------------------------------
    def reset_query_budget(self):
        """Forget the cache and the spent budget, e.g. between experiment runs.

        Only meaningful in experiments: in deployment the budget is a property
        of the training data, and resetting it is spending it again.
        """
        self.queries_answered = 0          # mechanism runs so far
        self.epsilon_spent = 0.0           # sum of (epsilon + epsilon_cf) over those runs
        self.cf_cache = []                 # valid private answers, one row each
        self.cf_cache_origin = []          # for each cache row: the explain() call that released it
        self.n_calls = 0                   # explain() calls so far
        self.last_provenance = None        # what the last answer was built from (see explain)
        self.last_answer_source = None     # 'mechanism' | 'prediction' | 'cache' | 'cache_empty'
        self.n_predicted = 0               # answered by the free cache test
        self.n_cache_fallback = 0          # answered from the cache after the budget ran out

    @property
    def budget_exhausted(self) -> bool:
        return self.max_queries is not None and self.queries_answered >= self.max_queries

    def _require_public_bounds(self):
        """Refuse a private call whose parameters would be read off X_train.

        Three ways data-derived bounds could slip in, each refused:
        no ``public_domain`` at all; a ``'std'`` normalisation, whose scale is
        the training standard deviation and is never replaced by the domain;
        and a domain that fell back to observed values for some columns
        (``all_declared() is False``). The last can be overridden with
        ``allow_observed_bounds=True`` for an ablation, in which case the
        quoted epsilon does not cover those columns' bounds.
        """
        if self.public_domain is None:
            raise ValueError(
                "A private explanation (epsilon or epsilon_cf set) needs "
                "public_domain: without it the HEOM scale, Laplace sensitivity, "
                "clip bounds and category sets are read off X_train, which the "
                "quoted epsilon does not cover."
            )
        if self.num_normalization != 'minmax':
            raise ValueError(
                f"num_normalization={self.num_normalization!r} scales HEOM by a "
                "statistic of X_train; a private explanation needs 'minmax' so "
                "the scale can be the public range."
            )
        all_declared = getattr(self.public_domain, 'all_declared', lambda: True)()
        if not all_declared and not self.allow_observed_bounds:
            fallback = self.public_domain.describe().get('observed_fallback', [])
            raise ValueError(
                f"public_domain falls back to observed bounds for {fallback}. "
                "Declare them in the dataset spec, or pass "
                "allow_observed_bounds=True to run anyway (not covered by epsilon)."
            )

    def _answer_from_cache(self, X):
        """Answer once the budget is spent: the cached counterfactual closest
        to the query under HEOM.

        Touches nothing but the query and earlier private answers. No model
        call, no prediction, no training row -- the HEOM scale is the public
        range, enforced by :meth:`_require_public_bounds` on the runs that
        filled the cache. So it is post-processing and costs no budget.

        It follows that the answer is *not* checked against the model: it was
        a valid counterfactual for the query that produced it, and may not be
        one for this query. Returns ``None`` when the cache is empty.
        """
        if not self.cf_cache:
            self.last_answer_source = 'cache_empty'
            return None
        x = np.atleast_2d(np.asarray(X, dtype=np.float64))
        cache = np.vstack(self.cf_cache)
        distances = self.distance_metric.measure(x, cache)
        self.last_answer_source = 'cache'
        self.n_cache_fallback += 1
        best = int(np.argmin(distances))
        self._note_reuse(best)
        return cache[[best]].copy()

    def _note_reuse(self, cache_row: int):
        if self.last_provenance is not None and cache_row < len(self.cf_cache_origin):
            self.last_provenance["reused_call"] = int(self.cf_cache_origin[cache_row])

    def _predict_from_cache(self, X):
        """The predictive step: the nearest *valid* cached counterfactual
        within ``prediction_radius`` of the query, or ``None``.

        Adapted from the predictive mechanism of Chatzikokolakis, Palamidessi
        and Stronati (arXiv:1311.4008): predict the answer from what was
        already released, test whether the prediction is good enough, and run
        the noisy mechanism only if it is not. In their setting the secret is
        the query itself, so their test is noisy and paid for. Here the secret
        is the training set; this test reads only the query (the user's own
        input), earlier private outputs, the public HEOM scale and the public
        model. It is post-processing and costs nothing.

        Call after ``data.fit_to_X`` so ``data.target_class`` is this query's.
        """
        if self.prediction_radius is None or not self.cf_cache:
            return None
        x = np.atleast_2d(np.asarray(X, dtype=np.float64))
        cache = np.vstack(self.cf_cache)
        distances = self.distance_metric.measure(x, cache)
        near = np.flatnonzero(distances <= self.prediction_radius)
        if near.size == 0:
            return None
        near = near[np.argsort(distances[near], kind='stable')]
        classes = self.data.predict_fn(cache[near]).argmax(axis=1)
        valid = near[np.isin(classes, self.data.target_class)]
        if valid.size == 0:
            return None
        self.n_predicted += 1
        self.last_answer_source = 'prediction'
        self._note_reuse(int(valid[0]))
        return cache[[int(valid[0])]].copy()

    # -- the explanation ---------------------------------------------------
    def explain(self,X,target_class ='other',epsilon=None,k=1,composition='sequential',epsilon_cf=None):#todo target class 'other'
        # 1. `epsilon` buys the exponential mechanism that picks k neighbour
        #    indices (sequential: epsilon/k per draw). The 'parallel' option
        #    exists for ablation only and is never used in reported results.
        # 2. `epsilon_cf` buys one privatisation of *every* feature of the k
        #    selected records (Laplace / randomised response, epsilon_cf/d per
        #    feature). The k rows are distinct, so this composes in parallel.
        # 3. The search below only post-processes the noisy records.
        # Per explanation: epsilon + epsilon_cf (replace-one adjacency, model
        # public). epsilon_cf=None copies raw values: no guarantee.
        private = epsilon is not None or epsilon_cf is not None
        if private:
            self._require_public_bounds()

        # Provenance of this answer, for analyses that need more than the
        # released counterfactual (e.g. a CF-only attack studied later): the
        # call number, the training rows the mechanism selected (indices into
        # X_train, raw and privatised), or the earlier call whose cached
        # answer was reused. Bookkeeping only; nothing here is released.
        self.n_calls += 1
        self.last_provenance = {"call": self.n_calls, "neighbour_idx": None,
                                "neighbours_raw": None, "neighbours_private": None,
                                "reused_call": None}

        if self.prediction_radius is not None and self.cf_cache:
            self.data.fit_to_X(X, target_class)
            predicted = self._predict_from_cache(X)
            if predicted is not None:
                return predicted

        if self.budget_exhausted:
            return self._answer_from_cache(X)

        self.data.fit_to_X(X,target_class)
        NN = self.nearest_neighbour.find_neighbour(
            self.data.X,epsilon=epsilon,k=k,composition=composition
        )
        self.last_provenance["neighbour_idx"] = np.asarray(
            getattr(self.nearest_neighbour, "last_idx", []), dtype=int).copy()
        self.last_provenance["neighbours_raw"] = np.array(NN, dtype=np.float64, copy=True)
        NN = self.privatiser.privatise_records(NN, epsilon_cf)
        self.last_provenance["neighbours_private"] = np.array(NN, dtype=np.float64, copy=True)
        if self.optimization != 'none':
            CF = self.optimizer.optimize(NN)
        else:
            CF = NN

        # The mechanism has run, so the budget is spent whatever comes next --
        # a failed search below still released nothing it did not pay for.
        self.queries_answered += 1
        self.epsilon_spent += float(epsilon or 0.0) + float(epsilon_cf or 0.0)
        self.last_answer_source = 'mechanism'

        # Refuse rather than return a non-counterfactual. The search can end
        # without flipping the class -- the exponential mechanism drew an
        # ineligible row at small epsilon, or the caller pinned every column
        # that could have flipped it -- and the original NICE raises in that
        # situation. The check is post-processing of the privatised output with
        # the (public) model, so it costs no budget. With k > 1 and no
        # optimisation the neighbours are returned as rows, and only the ones
        # on the other side of the boundary are kept.
        CF = np.atleast_2d(CF)
        flipped = np.isin(self.data.predict_fn(CF).argmax(axis=1), self.data.target_class)
        if not flipped.any():
            return None
        CF = CF[flipped]
        if self.max_queries is not None:
            self.cf_cache.extend(np.asarray(row, dtype=np.float64)[None, :].copy() for row in CF)
            self.cf_cache_origin.extend([self.n_calls] * len(CF))
        return CF

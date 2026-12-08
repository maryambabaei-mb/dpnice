from abc import ABC,abstractmethod
from nice.utils.optimization.reward import RewardFunction
import numpy as np

class optimization(ABC):
    @abstractmethod
    def optimize(self):
        pass

class best_first(optimization):
    """Best-first feature substitution over already-privatised neighbours.

    ``NN`` holds the ``k`` neighbours *after* :class:`RecordPrivatiser` has
    perturbed every feature of every row. One of them is drawn uniformly at
    random; ``diff`` is the set of features where it differs from the query.
    At each of those positions every neighbour offers its (noisy) value, the
    reward function scores the candidates and keeps the best -- as in NICE.

    Nothing here touches the raw training data or draws new noise: the search
    is post-processing of the privatised records (and of the public model), so
    it spends no privacy budget.
    """

    def __init__(self,data,reward_function:RewardFunction,random_state=None):
        self.reward_function = reward_function
        self.data = data
        self.rng = np.random.default_rng(random_state)

    def optimize(self,NN):
        NN = np.atleast_2d(NN)
        k = NN.shape[0]

        # One privatised neighbour, drawn uniformly, decides which features
        # are up for substitution; all k still supply candidate values.
        basis_cf = NN[self.rng.integers(k):][:1]

        CF_candidate = self.data.X.copy()
        used = set()

        # With k > 1 the reward may pick another neighbour's value at a
        # position, which still differs from the basis, so `diff` does not
        # always shrink on its own -- tried positions are retired by hand, and
        # that bounds the loop by the number of features.
        for _ in range(CF_candidate.shape[1]):
            diff = [c for c in np.where(CF_candidate != basis_cf)[1] if c not in used]
            if not diff:
                return CF_candidate

            X_prune = np.tile(CF_candidate, (len(diff) * k, 1))
            positions = np.empty(len(diff) * k, dtype=int)
            r = 0
            for c in diff:
                for j in range(k):
                    X_prune[r, c] = NN[j, c]
                    positions[r] = c
                    r += 1

            CF_candidate = self.reward_function.calculate_reward(X_prune,CF_candidate)

            # Retire whichever position the reward function just spent.
            chosen = np.flatnonzero((X_prune == CF_candidate).all(axis=1))
            used.add(int(positions[chosen[0]]) if chosen.size else diff[0])

            if self.data.predict_fn(CF_candidate).argmax() in self.data.target_class:
                return CF_candidate

        return CF_candidate

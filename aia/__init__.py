"""Attribute inference against counterfactual explanations.

An evaluation harness for the DP-NICE experiments: it measures how much of a
training record a caller can read back out of NICE's counterfactuals, and how
far the DP variant closes that channel. Nothing here modifies the pipeline —
``nice/``, ``dpnice/`` and the four top-level scripts are untouched, and the
explainers are driven through their public ``explain`` interface.

    from aia import LockedExplainer, attack_target, fingerprint

Stage map, following the attack design:

  0  :func:`aia.attack.fingerprint`          case-based tells, reference set
  1  :mod:`aia.locking`                      force the sensitive lever
  2  :func:`aia.attack.probe_determinism`    is the snap deterministic?
  3  :func:`aia.attack.attack_once`          read the value off the CF
  4  :func:`aia.attack.attack_target`        vary locks, stitch the record
  -  :func:`aia.twohop.two_hop_attack`       bounce off a CF to reach the
                                             target's own record
  -  :func:`aia.sweep.sweep_guess`           bounce once per candidate value
                                             and rank the replies
  5  ``run_aia.py``                          hit rates against known truth
  6  ``run_aia.py --n-targets``              the same, in bulk
"""
from .attack import (
    AttackResult,
    attack_once,
    attack_target,
    fingerprint,
    is_member,
    nearest_unlike_neighbour,
    probe_determinism,
)
from .locking import LockedExplainer, choose_buffer, lock_all_but

# The shadow-model attack is optional: the package works without its module.
_SHADOW_NAMES = [
    "FEATURE_GROUPS", "Shadow", "build_attack_table", "build_shadow",
    "feature_columns", "phi", "rank_candidates", "shadow_splits",
    "trace_explain", "train_attack_model",
]
try:
    from .shadow import (
        FEATURE_GROUPS,
        Shadow,
        build_attack_table,
        build_shadow,
        feature_columns,
        phi,
        rank_candidates,
        shadow_splits,
        trace_explain,
        train_attack_model,
    )
except ImportError:
    _SHADOW_NAMES = []
from .projection import ProjectedExplainer
from .repeat import DENOISERS, RepeatedExplainer, denoise
from .sweep import RANKINGS, candidate_values, sweep_guess
from .uniqueness import (
    candidate_pool,
    kth_neighbour_distance,
    uniqueness_deciles,
)
from .twohop import LOCK_SET_STRATEGIES, heom, hop2_neighbour, train_row_index, two_hop_attack

__all__ = [
    "DENOISERS",
    "LOCK_SET_STRATEGIES",
    "RANKINGS",
    "AttackResult",
    "LockedExplainer",
    "ProjectedExplainer",
    "RepeatedExplainer",
    "attack_once",
    "attack_target",
    "candidate_pool",
    "candidate_values",
    "choose_buffer",
    "denoise",
    "fingerprint",
    "is_member",
    "kth_neighbour_distance",
    "lock_all_but",
    "heom",
    "hop2_neighbour",
    "nearest_unlike_neighbour",
    "probe_determinism",
    "sweep_guess",
    "train_row_index",
    "two_hop_attack",
    "uniqueness_deciles",
]
__all__ += _SHADOW_NAMES

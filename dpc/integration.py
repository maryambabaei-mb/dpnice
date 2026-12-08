"""Hooking DPC into the pipeline as ``--cf-method funcdpc``.

The three drivers -- ``generate_cf.py``, ``run_aia.py``, ``run_aia_shadow.py``
-- each build their explainer from the same ingredients: a fitted model, the
training split and the feature metadata. One factory here means one place
where the DPC hyperparameters are decided, so the counterfactuals a table
reports and the endpoint an attack queries are the same object.

How the run is labelled
-----------------------
The pipeline identifies a run by ``(cf_method, epsilon, k, epsilon_split)``,
and :func:`dataloader.artifacts.combination_label` is generic in the method
name, so ``funcdpc`` slots in without touching it:

    funcdpc_epsilon_1.0_k_8

``k`` is the hidden width ``K`` of the autoencoder. Reusing the slot is
deliberate: ``--k`` is documented as "the method's k, recorded in the
filename", and for DPC the width is the one integer that shapes both the
mechanism (the sensitivity grows as ``K d^2``, see
:func:`dpc.functional.sensitivity`) and the model. There is no
``epsilon_split``: DPC spends the whole budget once, at fit time, on the
functional mechanism. Every counterfactual after that is post-processing.

Where the budget goes, compared with DP-NICE
--------------------------------------------
DP-NICE spends ``epsilon`` *per explanation*, so ``R`` queries cost ``R * eps``
under sequential composition, and the drivers pass the budget at call time.
DPC spends it *once*, at fit time -- split between the autoencoder and the
class prototypes: the fitted explainer is the private release, and its
``explain`` takes no budget argument. ``fit_kwargs`` vs ``explain_kwargs`` in
the drivers is exactly this distinction.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from .explainer import DPCExplainer

#: The value ``--cf-method`` takes for this method.
CF_METHOD = "funcdpc"

#: Hidden width when ``--k`` is not given. The sensitivity grows linearly in K
#: (and quadratically in the number of features d).
DEFAULT_K = 8

#: How the tables print it.
DISPLAY_NAME = "DPC"
LATEX_NAME = r"\textsc{dpc}"


def build_explainer(
    predict_fn,
    X_train: np.ndarray,
    y_train: Optional[np.ndarray],
    cat_feat: Sequence[int],
    num_feat: Sequence[int],
    epsilon: float,
    K: int = DEFAULT_K,
    seed: Optional[int] = None,
    public_domain=None,
    **overrides: Any,
) -> DPCExplainer:
    """A fitted DPC explainer, the whole budget spent.

    ``y_train`` may be ``None``, in which case the class prototypes are built
    from the model's own predictions -- which is what the counterfactual has
    to cross between anyway. Extra keyword arguments reach
    :class:`DPCExplainer` unchanged; the trust radius is left at ``"auto"``
    unless a caller has a derivation to justify overriding it.
    """
    if epsilon is None or epsilon <= 0:
        raise ValueError(f"funcdpc needs a positive epsilon, got {epsilon!r}")
    return DPCExplainer(
        predict_fn=predict_fn,
        X_train=np.asarray(X_train, dtype=np.float64).copy(),
        cat_feat=list(cat_feat),
        num_feat=list(num_feat),
        y_train=None if y_train is None else np.asarray(y_train).copy(),
        epsilon=float(epsilon),
        K=int(K),
        random_state=seed,
        public_domain=public_domain,
        **overrides,
    )


def describe(explainer: Any) -> Dict[str, Any]:
    """What a summary file should record about a fitted DPC endpoint."""
    return {
        "hidden_width": explainer.K,
        "mechanism_version": explainer.privacy.get("mechanism_version"),
        "epsilon_autoencoder": explainer.privacy.get("epsilon_autoencoder"),
        "epsilon_prototypes": explainer.privacy.get("epsilon_prototypes"),
        "sensitivity_autoencoder": explainer.privacy.get("sensitivity_autoencoder"),
        "sensitivity_prototypes": explainer.privacy.get("sensitivity_prototypes"),
        "trust_radius": explainer.trust_radius_,
        "trust_radius_source": explainer.privacy["trust_radius_source"],
        "reconstruction_mse": float(explainer.reconstruction_mse),
        "n_prototypes": len(explainer.prototypes),
        "public_domain": (
            None if explainer.public_domain is None
            else explainer.public_domain.describe()["all_declared"]
        ),
    }


def obtain_explainer(
    *,
    dataset: str,
    model_name: str,
    seed: int,
    predict_fn,
    X_train: np.ndarray,
    y_train: Optional[np.ndarray],
    cat_feat: Sequence[int],
    num_feat: Sequence[int],
    epsilon: float,
    K: int = DEFAULT_K,
    public_domain=None,
    artifact_dir=None,
    n_estimators: Optional[int] = None,
    tuning: Optional[str] = None,
    save: bool = True,
    force: bool = False,
) -> "tuple[DPCExplainer, str]":
    """The release for this combination: loaded if it exists, else fitted.

    Returns ``(explainer, source)`` with ``source`` one of ``"loaded"``,
    ``"fitted+saved"`` or ``"fitted"``. A loaded artifact is checked against
    what was asked for -- epsilon, K, the training-set shape, whether the
    domain was declared -- and a mismatch is an error rather than a silent
    substitution: an artifact fitted under different assumptions is a
    different release, and using it under this run's label would misreport
    the guarantee.
    """
    from . import artifact as store

    path = store.dpc_path(dataset, model_name, seed, epsilon, K, artifact_dir, n_estimators, tuning)
    from .explainer import DEFAULT_PROTO_SHARE, MECHANISM_VERSION
    expected = {
        "mechanism_version": MECHANISM_VERSION, "proto_share": DEFAULT_PROTO_SHARE,
        "epsilon": float(epsilon), "K": int(K),
        "n_train": int(np.asarray(X_train).shape[0]), "d": int(np.asarray(X_train).shape[1]),
        "domain_declared": None if public_domain is None else public_domain.all_declared(),
    }
    if path.exists() and not force:
        explainer = store.load(path, predict_fn)
        problem = store.matches(explainer, expected)
        if problem:
            raise RuntimeError(
                f"{path} is not the release this run asked for ({problem}). "
                "Delete it, or pass a different --artifact-dir."
            )
        return explainer, "loaded"

    explainer = build_explainer(
        predict_fn, X_train, y_train, cat_feat, num_feat,
        epsilon=epsilon, K=K, seed=seed, public_domain=public_domain,
    )
    if save:
        store.save(explainer, path)
        return explainer, "fitted+saved"
    return explainer, "fitted"

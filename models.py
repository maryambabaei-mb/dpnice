"""Classifiers for the counterfactual experiments.

Every model is a pipeline that consumes the **coded matrix** produced by
:mod:`dataloader` — categoricals as integer codes, numerics raw — so that
``pipeline.predict_proba`` can be handed straight to NICE as ``predict_fn``.
NICE perturbs features in that same coded space, so the encoding has to live
inside the model, not in front of it.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_NAMES = ("RF", "NN", "XGBoost", "LGBM")

# The ensembles, whose size is a run parameter worth naming artifacts after: two
# forests of different sizes are different models and must not share a file.
# The MLP has no such knob, so `--n-estimators` is meaningless for it.
N_ESTIMATORS_DEFAULT: Dict[str, int] = {"RF": 300, "XGBoost": 300, "LGBM": 300}


def default_n_estimators(model_name: str) -> int | None:
    """The forest size this model would use if none is given, or None."""
    return N_ESTIMATORS_DEFAULT.get(model_name)


def supports_n_estimators(model_name: str) -> bool:
    return model_name in N_ESTIMATORS_DEFAULT


# -- tuned hyperparameters, per (dataset, model, setting) ------------------
# Found by a search outside this repo and pasted in, so a run reproduces a
# tuned classifier rather than the generic default. Several settings are kept
# per pair rather than one winner, because the search's own ranking depends on
# which score you rank by and the gap is usually inside the noise — keeping
# both lets the experiment carry the disagreement instead of resolving it by
# fiat. Anything not listed here keeps the defaults in `build_model`.
#
# compas/RF is from compas_rf_results.json:
#   randomized_search  test acc 0.6964, cv acc 0.6824  <- best on test
#   grid_finetune      test acc 0.6947, cv acc 0.6826  <- best on cv, the
#                                                         file's own `winner`
# The untuned baseline there scored 0.6470 on test, so either beats it clearly
# while separating from each other by less than a thousandth.
UNTUNED = "none"

TUNED_PARAMS: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {
    "compas": {
        "RF": {
            "randomized_search": dict(
                n_estimators=500,
                criterion="entropy",
                max_depth=5,
                max_features=0.5,
                min_samples_leaf=4,
                min_samples_split=10,
                class_weight="balanced",
                bootstrap=True,
            ),
            "grid_finetune": dict(
                n_estimators=600,
                criterion="entropy",
                max_depth=5,
                max_features=0.5,
                min_samples_leaf=5,
                min_samples_split=10,
                class_weight="balanced",
                bootstrap=True,
            ),
        },
    },
}


def tuning_settings(dataset: str, model_name: str) -> List[str]:
    """Names of the tuned settings recorded for this pair, best-on-test first."""
    return list(TUNED_PARAMS.get(dataset, {}).get(model_name, {}))


def all_tuning_names() -> List[str]:
    """Every setting name in the table, for building CLI choices."""
    names = {UNTUNED}
    for models in TUNED_PARAMS.values():
        for settings in models.values():
            names.update(settings)
    return sorted(names)


def tuned_params(dataset: str, model_name: str, setting: str) -> Dict[str, Any]:
    """Estimator parameters for one setting; empty for :data:`UNTUNED`.

    Asking for a setting this pair has no entry for is an error rather than a
    silent fallback to the defaults: it would otherwise train the generic model
    and file it under a name claiming it was tuned.
    """
    if setting == UNTUNED:
        return {}
    available = TUNED_PARAMS.get(dataset, {}).get(model_name, {})
    if setting not in available:
        raise ValueError(
            f"no tuned setting {setting!r} for {dataset}/{model_name}; "
            f"recorded: {sorted(available) or 'none'} (or {UNTUNED!r})"
        )
    return dict(available[setting])


def _preprocessor(cat_feat: List[int], num_feat: List[int], scale_numeric: bool):
    """One-hot the categorical codes; optionally standardise the numerics.

    Trees do not need scaling, the MLP very much does.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feat),
            ("num", numeric, num_feat),
        ],
        remainder="drop",
    )


def build_model(model_name: str, cat_feat: List[int], num_feat: List[int], seed: int,
                **overrides: Any) -> Pipeline:
    """Return an unfitted pipeline for ``model_name``.

    ``overrides`` are passed to the underlying estimator, e.g.
    ``build_model("RF", ..., n_estimators=500)``.
    """
    if model_name == "RF":
        params: Dict[str, Any] = dict(
            n_estimators=N_ESTIMATORS_DEFAULT["RF"],
            min_samples_leaf=2, random_state=seed, n_jobs=-1,
        )
        params.update(overrides)
        estimator = RandomForestClassifier(**params)
        scale = False

    elif model_name == "NN":
        params = dict(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-4,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=seed,
        )
        params.update(overrides)
        estimator = MLPClassifier(**params)
        scale = True

    elif model_name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is not installed. Run: pip install xgboost"
            ) from exc
        params = dict(
            n_estimators=N_ESTIMATORS_DEFAULT["XGBoost"],
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
        )
        params.update(overrides)
        estimator = XGBClassifier(**params)
        scale = False

    elif model_name == "LGBM":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "LightGBM is not installed. Run: pip install lightgbm"
            ) from exc
        # Deliberately the same shape as the XGBoost branch -- depth, rate,
        # subsampling -- so that a difference between the two in the results
        # is a difference between the libraries' defaults and leaf growth,
        # not one between two hand-tuned configurations. LightGBM grows
        # leaf-wise, so num_leaves rather than max_depth is its real capacity
        # knob; it is set to the 2**6 that max_depth=6 implies, and max_depth
        # is kept as the same explicit ceiling XGBoost gets.
        #
        # verbose=-1 because LightGBM prints a warning per fit about the
        # one-hot columns having few distinct values, and a sweep fits
        # thousands of times.
        params = dict(
            n_estimators=N_ESTIMATORS_DEFAULT["LGBM"],
            max_depth=6,
            num_leaves=64,
            learning_rate=0.1,
            subsample=0.9,
            subsample_freq=1,      # LightGBM ignores subsample without it
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        params.update(overrides)
        estimator = LGBMClassifier(**params)
        scale = False

    else:
        raise ValueError(f"unknown model {model_name!r}; choose from {MODEL_NAMES}")

    return Pipeline(
        [
            ("prep", _preprocessor(cat_feat, num_feat, scale_numeric=scale)),
            ("clf", estimator),
        ]
    )


def evaluate(model: Pipeline, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Accuracy / AUC / F1 on one split."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, proba[:, 1]))
    return out

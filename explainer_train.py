"""Load a dataset, train a model on it, and fit + save a NICE explainer.

    python explainer_train.py --dataset adult --model RF --seed 0

Three artifacts come out of a run:

  artifacts/<dataset>/dataset_seed<seed>.joblib             splits + feature metadata
  artifacts/<dataset>/<model>/model_seed<seed>.joblib       the fitted classifier
  artifacts/<dataset>/<model>/explainer_seed<seed>.joblib   the NICE explainer

The dataset artifact depends only on (dataset, seed), so it is written once and
**reused** by every subsequent model at that seed — RF, NN and XGBoost all see
identical rows. Pass ``--refresh-dataset`` to force a rebuild.

The eval split is created here but deliberately untouched: it is reserved for
counterfactual generation in a separate script.

Privacy scope: the classifier trained here is treated as PUBLIC by DP-NICE.
It is trained on the same training split without DP, and DP-NICE's guarantee
covers only what the explanations reveal about that split -- not what the
model itself leaks. See the ``dpnice.NICE`` docstring (assumption A2 in the
paper).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from dataloader import artifacts, list_datasets, load_dataset
from dataloader.loader import LoadedDataset
from models import (
    MODEL_NAMES, UNTUNED, all_tuning_names, build_model, default_n_estimators,
    evaluate, supports_n_estimators, tuned_params, tuning_settings,
)
from nice import NICE


# =========================================================================
def get_dataset(
    dataset: str,
    seed: int,
    dataset_dir: Optional[Path],
    artifact_dir: Optional[Path],
    split_sizes,
    refresh: bool,
) -> LoadedDataset:
    """Load the cached dataset artifact, or build and cache it."""
    path = artifacts.dataset_path(dataset, seed, artifact_dir)
    if path.exists() and not refresh:
        data = artifacts.load(path)
        print(f"dataset   reused  {path}")
        return data

    data = load_dataset(
        dataset, seed=seed, dataset_dir=dataset_dir, split_sizes=split_sizes
    )
    artifacts.save(data, path)
    print(f"dataset   saved   {path}")
    return data


def train_model(
    model_name: str, data: LoadedDataset, seed: int, n_estimators=None, tuned=None
):
    """Fit ``model_name`` on the training split.

    ``tuned`` is whatever hyperparameter search produced for this dataset, and
    ``n_estimators`` is layered on top of it: the forest size is the knob this
    pipeline sweeps and names artifacts after, so an explicit one always wins
    over the tuned value.
    """
    overrides = dict(tuned or {})
    if n_estimators is not None:
        overrides["n_estimators"] = int(n_estimators)
    model = build_model(model_name, data.cat_feat, data.num_feat, seed, **overrides)
    model.fit(data.X_train, data.y_train)
    return model


def build_explainer(
    model, data: LoadedDataset, optimization: str, justified_cf: bool
) -> NICE:
    """Fit NICE on the training split.

    ``X_train`` is copied because ``data_NICE`` casts it in place, and we do not
    want the cached dataset artifact mutated underneath us.
    """
    return NICE(
        predict_fn=model.predict_proba,
        X_train=data.X_train.copy(),
        cat_feat=data.cat_feat,
        num_feat=data.num_feat,
        y_train=data.y_train.copy(),
        optimization=optimization,
        justified_cf=justified_cf,
    )


# =========================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a classifier and fit a NICE explainer on it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",  default="compas", choices=list_datasets()) #required=True,
    p.add_argument("--model", default="RF", choices=list(MODEL_NAMES)) #required=True,
    p.add_argument("--seed", type=int, default=0)
    # None, not 300: the resolution below is "the flag, else what --tuning
    # specifies, else the model's default", and a non-None default makes the
    # first branch always win. It also made the not-an-ensemble check below
    # fire whether or not the flag was passed, so --model NN could not be
    # trained at all.
    p.add_argument("--n-estimators", type=int, default=None,
                   help="trees in the ensemble, for RF, XGBoost and LGBM. "
                        "Defaults to whatever --tuning specifies, else 300. "
                        "Recorded in the artifact filenames, so several sizes "
                        "coexist at one seed")

    p.add_argument("--dataset-dir", type=Path, default=None,
                   help="folder holding <dataset>.csv (default: ./datasets)")
    p.add_argument("--artifact-dir", type=Path, default=None,
                   help="where artifacts are written (default: ./artifacts)")
    p.add_argument("--split", type=float, nargs=3, default=(0.6, 0.2, 0.2),
                   metavar=("TRAIN", "TEST", "EVAL"))
    p.add_argument("--refresh-dataset", action="store_true",
                   help="rebuild the dataset artifact even if one is cached")

    p.add_argument("--tuning", default=UNTUNED, choices=all_tuning_names(),
                   help="which recorded hyperparameter setting to train with. "
                        "Each gets its own artifact directory, so settings can "
                        f"be run side by side; {UNTUNED!r} uses the generic "
                        "defaults and the plain <MODEL>/ directory")
    p.add_argument("--optimization", default="proximity",
                   choices=("sparsity", "proximity", "plausibility", "none"))
    p.add_argument("--no-justified-cf", action="store_true",
                   help="allow counterfactuals from misclassified training rows")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    np.random.seed(args.seed)

    data = get_dataset(
        args.dataset,
        args.seed,
        args.dataset_dir,
        args.artifact_dir,
        tuple(args.split),
        args.refresh_dataset,
    )
    print(f"          {data.summary()}")
    immutable = [data.feature_names[i] for i in data.immutable_feat]
    print(f"          immutable: {immutable or 'none'}")

    try:
        tuned = tuned_params(args.dataset, args.model, args.tuning)
    except ValueError as exc:
        raise SystemExit(str(exc))

    # Forest size: an explicit flag beats the tuned setting, which beats the
    # generic default. None for the MLP, whose artifacts keep the plain
    # model_<seed>.joblib name rather than gaining a meaningless _n300.
    if supports_n_estimators(args.model):
        n_estimators = (
            args.n_estimators
            or tuned.get("n_estimators")
            or default_n_estimators(args.model)
        )
    else:
        if args.n_estimators is not None:
            raise SystemExit(
                f"--n-estimators does not apply to {args.model}: it is not an "
                "ensemble. Drop the flag, or use RF / XGBoost / LGBM."
            )
        n_estimators = None

    if tuned:
        shown = ", ".join(f"{k}={v}" for k, v in sorted(tuned.items()))
        print(f"tuning    {args.tuning}: {shown}")
        if args.n_estimators and args.n_estimators != tuned.get("n_estimators"):
            print(f"          ! --n-estimators {args.n_estimators} overrides the "
                  f"setting's {tuned.get('n_estimators')}")
    else:
        available = tuning_settings(args.dataset, args.model)
        print(f"tuning    {UNTUNED} (generic defaults)"
              + (f"; recorded for {args.dataset}/{args.model}: "
                 f"{', '.join(available)}" if available else ""))

    model = train_model(args.model, data, args.seed, n_estimators, tuned)
    train_metrics = evaluate(model, data.X_train, data.y_train)
    test_metrics = evaluate(model, data.X_test, data.y_test)
    size = "" if n_estimators is None else f"  n_estimators={n_estimators}"
    print(
        f"model     {args.model}{size}  "
        f"train acc={train_metrics['accuracy']:.3f}  "
        f"test acc={test_metrics['accuracy']:.3f}  "
        f"test auc={test_metrics.get('auc', float('nan')):.3f}"
    )

    model_file = artifacts.save(
        model,
        artifacts.model_path(
            args.dataset, args.model, args.seed, args.artifact_dir, n_estimators,
            args.tuning,
        ),
    )
    print(f"model     saved   {model_file}")

    explainer = build_explainer(
        model, data, args.optimization, justified_cf=not args.no_justified_cf
    )
    explainer_file = artifacts.save(
        explainer,
        artifacts.explainer_path(
            args.dataset, args.model, args.seed, args.artifact_dir, n_estimators,
            args.tuning,
        ),
    )
    print(f"explainer saved   {explainer_file}")

    artifacts.save_json(
        {
            "dataset": args.dataset,
            "model": args.model,
            "seed": args.seed,
            "n_estimators": n_estimators,
            # What the estimator was actually built with, tuned values included
            # — the filename carries only the forest size.
            "estimator_params": {
                k: v for k, v in model.named_steps["clf"].get_params().items()
                if k in {*tuned, "n_estimators", "min_samples_leaf", "random_state"}
            },
            "tuned": bool(tuned),
            "split_sizes": list(args.split),
            "optimization": args.optimization,
            "justified_cf": not args.no_justified_cf,
            "n_features": data.n_features,
            "train": train_metrics,
            "test": test_metrics,
        },
        artifacts.metrics_path(
            args.dataset, args.model, args.seed, args.artifact_dir, n_estimators,
            args.tuning,
        ),
    )

    print(f"          eval split held back for CF generation: {len(data.y_eval)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())

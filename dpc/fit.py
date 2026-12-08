"""Fit one DPC release and save it, so every later run loads it.

    python -m dpc.fit --dataset compas --model RF --seed 0 --n-estimators 100 --epsilon 1.0

Writes ``artifacts/<dataset>/<MODEL>/dpc_<seed>_n<size>_epsilon_<e>_k_<K>.joblib``
and skips the work if that file already exists (``--force`` refits). Meant for
the batch scripts' prepare step: fitting is cheap, but it must happen *once*,
serially, before an array of attack tasks all reach for the same file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataloader import artifacts, list_datasets, public_domain_for
from models import (
    MODEL_NAMES, UNTUNED, all_tuning_names, default_n_estimators,
    supports_n_estimators, tuned_params,
)

from .integration import DEFAULT_K, describe, obtain_explainer


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=list_datasets())
    p.add_argument("--model", default="RF", choices=list(MODEL_NAMES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-estimators", type=int, default=None)
    p.add_argument("--tuning", default=UNTUNED, choices=all_tuning_names())
    p.add_argument("--epsilon", type=float, required=True)
    p.add_argument("--k", type=int, default=DEFAULT_K, help="hidden width K")
    p.add_argument("--artifact-dir", type=Path, default=None)
    p.add_argument("--force", action="store_true", help="refit even if the file exists")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    artifact_dir = artifacts.resolve_artifact_dir(args.artifact_dir, args.seed)
    n_estimators = None
    if supports_n_estimators(args.model):
        tuned = tuned_params(args.dataset, args.model, args.tuning)
        n_estimators = (args.n_estimators or tuned.get("n_estimators")
                        or default_n_estimators(args.model))

    data = artifacts.load_dataset_artifact(args.dataset, args.seed, artifact_dir)
    model = artifacts.load_model_artifact(
        args.dataset, args.model, args.seed, artifact_dir, n_estimators, args.tuning
    )
    domain = public_domain_for(data)

    explainer, source = obtain_explainer(
        dataset=args.dataset, model_name=args.model, seed=args.seed,
        predict_fn=model.predict_proba, X_train=data.X_train, y_train=data.y_train,
        cat_feat=data.cat_feat, num_feat=data.num_feat,
        epsilon=args.epsilon, K=args.k, public_domain=domain,
        artifact_dir=artifact_dir, n_estimators=n_estimators, tuning=args.tuning,
        force=args.force,
    )
    from .artifact import dpc_path
    path = dpc_path(args.dataset, args.model, args.seed, args.epsilon, args.k,
                    artifact_dir, n_estimators, args.tuning)
    info = describe(explainer)
    print(f"{source:13s} {path}")
    print(f"              epsilon={args.epsilon} K={args.k} trust_radius={info['trust_radius']:.4f} "
          f"recon_mse={info['reconstruction_mse']:.4f} domain_declared={info['public_domain']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

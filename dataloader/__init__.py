"""Dataset loading for counterfactual experiments.

    from dataloader import load_dataset, list_datasets

    data = load_dataset("adult", seed=0)
    print(data.summary())
    nice = NICE(predict_fn=model.predict_proba, X_train=data.X_train,
                cat_feat=data.cat_feat, num_feat=data.num_feat,
                y_train=data.y_train)

Each dataset is described by a :class:`~dataloader.spec.DatasetSpec` in
:mod:`dataloader.registry`, which records the target column, the categorical /
numerical split, which features a counterfactual may change, and what changing
each one costs.
"""
from .spec import DatasetSpec
from .registry import DATASET_SPECS, get_spec, list_datasets
from .loader import (
    DEFAULT_DATASET_DIR,
    MISSING_CATEGORY,
    LoadedDataset,
    load_dataset,
)
from .domain import PublicDomain, public_domain_for
from . import artifacts

__all__ = [
    "DatasetSpec",
    "DATASET_SPECS",
    "get_spec",
    "list_datasets",
    "LoadedDataset",
    "load_dataset",
    "DEFAULT_DATASET_DIR",
    "MISSING_CATEGORY",
    "artifacts",
    "PublicDomain",
    "public_domain_for",
]

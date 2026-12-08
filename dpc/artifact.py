"""Saving a fitted DPC explainer and getting it back.

One fitted explainer per ``(dataset, model, seed, epsilon, K)`` is the private
release. It lives beside the model it explains::

    artifacts/<dataset>/<MODEL>[/<tuning>]/dpc2_<seed>_n<size>_epsilon_<e>_k_<K>.joblib

and every driver -- counterfactual generation, the direct attack on each
sensitive attribute, the shadow attack's target -- loads that one file rather
than fitting its own. Fitting is deterministic in the seed, so a refit would
in fact reproduce the same release; but "the same by construction of the RNG"
is a weaker claim than "the same object", and the object carries its own
provenance (``.privacy``, ``.signature()``) which a refit would have to be
trusted to regenerate identically.

The file is written atomically -- to a sibling temp name, then renamed -- so
two array tasks that both find it missing cannot leave a half-written file
for a third to load.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from dataloader import artifacts

from .explainer import DPCExplainer


def dpc_path(
    dataset: str,
    model: str,
    seed: int,
    epsilon: float,
    K: int,
    artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None,
    tuning: Optional[str] = None,
) -> Path:
    """Where the release for this combination lives."""
    size = artifacts._size_suffix(n_estimators)
    # "dpc2_": mechanism version 2 (corrected sensitivity, noisy prototypes).
    # Version-1 files ("dpc_") are left where they are and never loaded.
    name = f"dpc2_{seed}{size}_epsilon_{epsilon}_k_{K}.joblib"
    return artifacts.model_dir(dataset, model, artifact_dir, tuning) / name


def save(explainer: DPCExplainer, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(explainer, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load(path: Path, predict_fn) -> DPCExplainer:
    explainer = joblib.load(path)
    if not isinstance(explainer, DPCExplainer):
        raise TypeError(f"{path} does not hold a DPCExplainer")
    return explainer.attach(predict_fn)


def matches(explainer: DPCExplainer, expected: Dict[str, Any]) -> Optional[str]:
    """``None`` if the loaded release is the one asked for, else what differs."""
    got = explainer.signature()
    for key, want in expected.items():
        if key == "mechanism_version" and got.get(key) != want:
            return f"{key}: artifact has {got.get(key)!r}, run asked for {want!r}"
        if key in got and got[key] != want:
            return f"{key}: artifact has {got[key]!r}, run asked for {want!r}"
    return None

"""Where things get written, and how to read them back.

Layout::

    artifacts/
      <dataset>/
        dataset_seed<seed>.joblib        shared by every model at this seed
        <MODEL>/
          model_seed<seed>.joblib
          explainer_seed<seed>.joblib
          metrics_seed<seed>.json

The dataset artifact deliberately sits *above* the model directory: it depends
only on (dataset, seed), so RF, NN and XGBoost at seed 0 all train on the same
rows. The explainer wraps a specific fitted model, so it lives one level down.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def artifact_root(artifact_dir: Optional[Path] = None) -> Path:
    return Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR


def resolve_artifact_dir(artifact_dir: Optional[Path], seed: int) -> Path:
    """Descend into ``seed_<seed>/`` when the tree is laid out that way.

    Two layouts exist. Locally the seed is in the filenames::

        artifacts/<dataset>/<MODEL>/...

    On the cluster the batch scripts give each seed its own tree, because a
    sweep writes them in parallel and ``cf_files/`` names carry no seed of
    their own::

        artifacts_tasks/seed_<seed>/<dataset>/<MODEL>/cf_files/...

    Pointing ``--artifact-dir`` at either the seed directory or its parent
    therefore has to work. This looks for the ``seed_<seed>`` child and uses it
    when present, so the run reads the seed it was asked for rather than
    whichever tree happened to be on the path.
    """
    root = artifact_root(artifact_dir)
    seeded = root / f"seed_{seed}"
    return seeded if seeded.is_dir() else root


def dataset_path(dataset: str, seed: int, artifact_dir: Optional[Path] = None) -> Path:
    return artifact_root(artifact_dir) / dataset / f"dataset_loaded_{seed}.joblib"


# A tuned model is a different model: it predicts differently, so it yields
# different counterfactuals. Giving each tuned setting its own directory under
# the model separates *everything* that hangs off it — the fitted classifier,
# the explainer, cf_files/, cf_results/ — with no further plumbing, so two
# settings can be run side by side without either overwriting the other.
UNTUNED = "none"


def model_dir(
    dataset: str, model: str, artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    base = artifact_root(artifact_dir) / dataset / model
    return base if tuning in (None, UNTUNED) else base / tuning


def _size_suffix(n_estimators: Optional[int]) -> str:
    """``_n<size>`` for the ensembles, empty for everything else.

    A forest of 500 trees and one of 300 are different models: they disagree on
    predictions, so they yield different counterfactuals, and letting them
    share ``model_<seed>.joblib`` would have the second run silently replace the
    first. The size goes in the filename so both can exist at one seed.
    """
    return "" if n_estimators is None else f"_n{int(n_estimators)}"


def model_path(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None, tuning: Optional[str] = None,
) -> Path:
    name = f"model_{seed}{_size_suffix(n_estimators)}.joblib"
    return model_dir(dataset, model, artifact_dir, tuning) / name


def explainer_path(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None, tuning: Optional[str] = None,
) -> Path:
    name = f"explainer_{seed}{_size_suffix(n_estimators)}.joblib"
    return model_dir(dataset, model, artifact_dir, tuning) / name


def metrics_path(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None, tuning: Optional[str] = None,
) -> Path:
    name = f"metrics_{seed}{_size_suffix(n_estimators)}.json"
    return model_dir(dataset, model, artifact_dir, tuning) / name


# -- counterfactual outputs ------------------------------------------------
# `cf_files/` holds one file per (cf_method, epsilon, k) combination — the
# counterfactuals for that combination and nothing else. `cf_results/` holds a
# single table per seed that *accumulates* across combinations, which is what
# makes methods comparable without stitching files together.
NO_VALUE = "-"


def combination_label(
    cf_method: str, epsilon: Any = NO_VALUE, k: Any = NO_VALUE, epsilon_split: Any = NO_VALUE
) -> str:
    """Identify one (method, epsilon, k, epsilon_split) run.

    NICE has neither a privacy budget nor a k, so it needs no decoration. For
    the DP methods the split has to be in the name too: the same (epsilon, k)
    run at a different split is a different experiment, and without it the
    files would overwrite each other.
    """
    if cf_method == "nice":
        return "nice"
    label = f"{cf_method}_epsilon_{epsilon}_k_{k}"
    if epsilon_split != NO_VALUE and epsilon_split is not None:
        label += f"_split_{epsilon_split}"
    return label


def parse_combination_label(label: str) -> Optional[Dict[str, str]]:
    """Invert :func:`combination_label`, or ``None`` if the name is not one.

    The pieces come back as the strings they were written as, not as numbers:
    they are reused to build paths, and ``1.0`` must not become ``1``.

    A ``dp_nice`` name with no ``_split_`` suffix predates ``--epsilon-split``.
    It parses, with ``epsilon_split`` set to :data:`NO_VALUE`, so callers can
    recognise it and decide what to do rather than silently mistaking it for a
    run at some particular split.
    """
    if label == "nice":
        return {"cf_method": "nice", "epsilon": NO_VALUE, "k": NO_VALUE,
                "epsilon_split": NO_VALUE}

    match = re.fullmatch(
        r"(?P<cf_method>.+?)_epsilon_(?P<epsilon>[^_]+)_k_(?P<k>[^_]+)"
        r"(?:_split_(?P<epsilon_split>.+))?",
        label,
    )
    if match is None:
        return None
    parsed = match.groupdict()
    parsed["epsilon_split"] = parsed["epsilon_split"] or NO_VALUE
    return parsed


def cf_dir(
    dataset: str, model: str, artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    return model_dir(dataset, model, artifact_dir, tuning) / "cf_files"


def cf_path(
    dataset: str,
    model: str,
    cf_method: str = "nice",
    epsilon: Any = NO_VALUE,
    k: Any = NO_VALUE,
    epsilon_split: Any = NO_VALUE,
    artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    """The counterfactuals themselves, one file per combination."""
    label = combination_label(cf_method, epsilon, k, epsilon_split)
    return cf_dir(dataset, model, artifact_dir, tuning) / f"{label}.csv"


def cf_results_dir(
    dataset: str, model: str, artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    return model_dir(dataset, model, artifact_dir, tuning) / "cf_results"


def cf_results_path(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    """Everything measured *about* the counterfactuals, all combinations in one table."""
    return cf_results_dir(dataset, model, artifact_dir, tuning) / f"cf_results_{seed}.csv"


def cf_summary_path(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    """Aggregates, one JSON object keyed by combination label."""
    return cf_results_dir(dataset, model, artifact_dir, tuning) / f"cf_summary_{seed}.json"


# -- ensemble / membership-inference inputs --------------------------------
# A separate tree from `artifacts/`, because this is derived data: it is built
# *from* cf_files rather than produced by a run, and deleting it costs nothing
# but a rebuild. Layout::
#
#     ensemble_data/<dataset>/<MODEL>/<seed>/
#       members.csv                                  N rows from the train split
#       holdout.csv                                  2N rows from the test split
#       nice/synth_1x.csv
#       dp_nice/<epsilon_split>/synth_1x_eps_<e>_k_<k>.csv
#
# members/holdout sit above the method folders on purpose: every method is
# scored against the identical pair, which is what makes the comparison mean
# anything.
DEFAULT_ENSEMBLE_DIR = Path(__file__).resolve().parent.parent / "ensemble_data"


def ensemble_root(out_dir: Optional[Path] = None) -> Path:
    return Path(out_dir) if out_dir else DEFAULT_ENSEMBLE_DIR


def ensemble_dir(
    dataset: str, model: str, seed: int, out_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    base = ensemble_root(out_dir) / dataset / model
    if tuning not in (None, UNTUNED):
        base = base / tuning
    return base / str(seed)


def members_path(
    dataset: str, model: str, seed: int, out_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    return ensemble_dir(dataset, model, seed, out_dir, tuning) / "members.csv"


def holdout_path(
    dataset: str, model: str, seed: int, out_dir: Optional[Path] = None,
    tuning: Optional[str] = None,
) -> Path:
    return ensemble_dir(dataset, model, seed, out_dir, tuning) / "holdout.csv"


def synth_path(
    dataset: str,
    model: str,
    seed: int,
    cf_method: str = "nice",
    epsilon: Any = NO_VALUE,
    k: Any = NO_VALUE,
    epsilon_split: Any = NO_VALUE,
    out_dir: Optional[Path] = None,
    nice_split_subdir: bool = False,
    tuning: Optional[str] = None,
) -> Path:
    """Where one combination's synthetic set goes.

    ``nice`` has no budget to name, so it is just ``nice/synth_1x.csv``. A DP
    combination always gets a directory per ``epsilon_split`` — the split is
    the axis you compare *across*, so keeping each one's files in their own
    folder is what makes a sweep readable.

    ``nice_split_subdir`` puts NICE under a split directory too. The row set of
    a NICE synthetic file depends on which DP files it was intersected with, so
    a build covering several splits needs one NICE file per split; without the
    directory the last one written would silently replace the rest.
    """
    base = ensemble_dir(dataset, model, seed, out_dir, tuning) / cf_method
    keyed = epsilon_split != NO_VALUE and epsilon_split is not None

    if cf_method == "nice":
        return (base / str(epsilon_split) if keyed and nice_split_subdir else base) / "synth_1x.csv"
    if keyed:
        base = base / str(epsilon_split)
    return base / f"synth_1x_eps_{epsilon}_k_{k}.csv"


# -------------------------------------------------------------------------
def save(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no artifact at {path}; run explainer_train.py first")
    return joblib.load(path)


def save_json(obj: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


# -- typed helpers, so the CF script does not repeat path logic ------------
def load_dataset_artifact(dataset: str, seed: int, artifact_dir: Optional[Path] = None):
    return load(dataset_path(dataset, seed, artifact_dir))


def _with_legacy_fallback(path: Path, legacy: Path) -> Path:
    """Prefer the size-suffixed artifact, accept an older unsuffixed one.

    Artifacts trained before the size entered the filename are still perfectly
    good models; refusing to load them would mean retraining every existing
    sweep. They are used only when no suffixed file exists, and the substitution
    is announced, because the run cannot verify that the old file really was
    trained at the size being asked for.
    """
    if path.exists() or not legacy.exists():
        return path
    print(f"          note: {path.name} not found; using {legacy.name} "
          "(trained before the size was recorded in the filename)")
    return legacy


def load_model_artifact(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None, tuning: Optional[str] = None,
):
    return load(_with_legacy_fallback(
        model_path(dataset, model, seed, artifact_dir, n_estimators, tuning),
        model_path(dataset, model, seed, artifact_dir, None, tuning),
    ))


def load_explainer_artifact(
    dataset: str, model: str, seed: int, artifact_dir: Optional[Path] = None,
    n_estimators: Optional[int] = None, tuning: Optional[str] = None,
):
    return load(_with_legacy_fallback(
        explainer_path(dataset, model, seed, artifact_dir, n_estimators, tuning),
        explainer_path(dataset, model, seed, artifact_dir, None, tuning),
    ))

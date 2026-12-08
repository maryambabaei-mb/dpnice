"""Export saved counterfactuals for the no-box ensemble MIA (ensemble_mia repo).

    python scripts/export_ensemble_mia.py --dataset compas --model NN --seed 0
    python scripts/export_ensemble_mia.py --dataset compas --model NN --seed 0 \
        --labels nice dp_nice_epsilon_1.0_k_3_split_0.75 --out-dir ../ensemble_mia/ensemble_data

The no-box threat model: the attacker sees only the released counterfactuals
of a run -- no model, no query access -- and treats them as a synthetic
dataset. That release is exactly what Theorem 1 bounds (the whole run costs
N * (eps_sel + eps_cf), or Q * (eps_sel + eps_cf) under a query budget).

Layout written, as ``utils/utils_data.load_required_files`` expects it::

    <out>/<dataset>/numerical_features.csv           header + column indices
    <out>/<dataset>/<model>/<seed>/mem_set.csv        members: X_train sample
    <out>/<dataset>/<model>/<seed>/holdout_set.csv    non-members: X_test
    <out>/<dataset>/<model>/<seed>/<label>/synth_1x.csv   the counterfactuals

Choices that matter for validity
--------------------------------
* Members are a uniform sample of ``X_train`` -- the explainer's pool D.
* Non-members come from ``X_test``, used by neither the model nor the
  explainer (``X_eval`` holds the queries and is excluded). The ensemble
  splits this file in half itself: one half non-members, the other its
  reference data, so the two never overlap.
* Everything is written as numeric codes, not decoded labels. The ensemble's
  transformer calls a column numeric when it has > 10 distinct values and
  standard-scales it, which would crash on a string-valued categorical with
  many levels. The counterfactual files are decoded, so they are re-encoded
  here with the dataset's own codebook.
* ``numerical_features.csv`` must exist: the runner reads it unconditionally.

Then add the printed method labels to ``METHODS`` in the ensemble's
``utils/utils_preprocessing.py`` and run ``run_mia_ensembles_oneseedoneds.py``.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import socket
import sys
import uuid
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dataloader import artifacts  # noqa: E402

#: Columns generate_cf.py writes next to the features in cf_files/.
NON_FEATURE_COLUMNS = ("eval_index", "in_train")


def _level_keys(value) -> List[str]:
    """Spellings a decoded level can take after a CSV round trip ("2", "2.0")."""
    keys = [str(value)]
    try:
        f = float(value)
    except (TypeError, ValueError):
        return keys
    keys.append(str(f))
    if f.is_integer():
        keys.append(str(int(f)))
    return keys


def encode_frame(frame: pd.DataFrame, data) -> np.ndarray:
    """Decoded frame (``data.as_frame`` / cf_files) -> the coded matrix."""
    X = np.empty((len(frame), len(data.feature_names)), dtype=np.float64)
    for j, name in enumerate(data.feature_names):
        col = frame[name]
        if j not in data.categories:
            X[:, j] = col.to_numpy(dtype=np.float64)
            continue
        lookup: Dict[str, int] = {}
        for code, level in enumerate(data.categories[j]):
            for key in _level_keys(level):
                lookup.setdefault(key, code)
        codes = []
        for v in col:
            hit = next((lookup[k] for k in _level_keys(v) if k in lookup), None)
            if hit is None:
                raise ValueError(f"{name}: level {v!r} is not in the codebook")
            codes.append(hit)
        X[:, j] = codes
    return X


def coded_frame(X: np.ndarray, data) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(X, dtype=np.float64), columns=list(data.feature_names))


def atomic_write(path: Path, write) -> None:
    """``write(tmp)`` then rename onto ``path``: readers never see a partial file."""
    # host + pid + random: PIDs repeat across compute nodes sharing a filesystem
    tmp = path.with_name(
        f".{path.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    write(tmp)
    os.replace(tmp, path)


def write_shared(path: Path, text: str) -> str:
    """Write a file that every task of a seed shares, without ever replacing it
    while another task may be reading it.

    The content is deterministic (seeded), so a file that already holds exactly
    ``text`` is left alone: once a seed's mem_set / holdout_set exist, later
    tasks only read them. A missing or different file is written atomically,
    under a lock so two tasks never write it at the same moment.
    Returns 'kept' or 'written'.
    """
    with open(path.with_name(f".{path.name}.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if path.exists() and path.read_text() == text:
                return "kept"
        except OSError:
            pass
        atomic_write(path, lambda f: Path(f).write_text(text))
        return "written"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--artifact-dir", type=Path, default=REPO / "artifacts",
                   help="where the dataset artifact and cf_files/ live "
                        "(on the cluster: artifacts_tasks/seed_<s>)")
    p.add_argument("--tuning", default=None)
    p.add_argument("--labels", nargs="*", default=None,
                   help="cf_files/ labels to export; default: every file there "
                        "except archived ones (suffix _v1 / _old)")
    p.add_argument("--n-members", type=int, default=2000,
                   help="member rows written; the ensemble truncates to its attack size")
    p.add_argument("--out-dir", type=Path, default=REPO / "ensemble_data")
    args = p.parse_args(argv)

    data = artifacts.load_dataset_artifact(args.dataset, args.seed, args.artifact_dir)
    cf_dir = artifacts.cf_dir(args.dataset, args.model, args.artifact_dir, args.tuning)
    labels = args.labels
    if labels is None:
        labels = sorted(f.stem for f in cf_dir.glob("*.csv")
                        if not f.stem.endswith(("_v1", "_old")))
    if not labels:
        raise SystemExit(f"no counterfactual files under {cf_dir}")

    seed_dir = args.out_dir / args.dataset / args.model / str(args.seed)
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Tasks sharing a seed (one per epsilon) run at the same time and read
    # these files while others export: never replace them once they are right.
    nf = write_shared(args.out_dir / args.dataset / "numerical_features.csv",
                      "numerical_features\n" + "".join(f"{j}\n" for j in data.num_feat))

    rng = np.random.default_rng(args.seed)
    n_mem = min(args.n_members, len(data.X_train))
    mem_idx = rng.choice(len(data.X_train), size=n_mem, replace=False)
    ms = write_shared(seed_dir / "mem_set.csv",
                      coded_frame(data.X_train[mem_idx], data).to_csv(index=False))
    holdout = data.X_test[rng.permutation(len(data.X_test))]
    hs = write_shared(seed_dir / "holdout_set.csv",
                      coded_frame(holdout, data).to_csv(index=False))
    print(f"members  {n_mem} rows of X_train      -> {seed_dir / 'mem_set.csv'} ({ms})")
    print(f"holdout  {len(holdout)} rows of X_test  -> {seed_dir / 'holdout_set.csv'} ({hs}) "
          f"(supports attack sizes up to {len(holdout) // 2})")
    print(f"numerical_features ({nf})")

    exported = []
    for label in labels:
        src = cf_dir / f"{label}.csv"
        if not src.exists():
            print(f"  ! {label}: no file at {src}, skipped")
            continue
        frame = pd.read_csv(src)
        frame = frame.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in frame.columns])
        X_cf = encode_frame(frame, data)
        out = seed_dir / label
        out.mkdir(exist_ok=True)
        atomic_write(out / "synth_1x.csv",
                     lambda f: coded_frame(X_cf, data).to_csv(f, index=False))
        exported.append(label)
        print(f"released {len(X_cf):6d} counterfactuals  {label}")

    print("\nAdd to METHODS in utils/utils_preprocessing.py:")
    print("    METHODS = " + repr(exported))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""No-box ensemble membership-inference attack on released counterfactuals.

    python run_ensemble_mia.py --dataset heloc --model RF --seed 0 \
        --labels nice dp_nice_epsilon_1.0_k_3_split_0.75 --attack-sizes 500

Threat model: the attacker sees only the counterfactuals a run released --
no model, no queries -- and treats them as a synthetic dataset. This is the
attack of the ensemble_mia project (synth_mia attackers + unsupervised
ensembles), run here on the files scripts/export_ensemble_mia.py writes::

    ensemble_data/<ds>/numerical_features.csv
    ensemble_data/<ds>/<model>/<seed>/{mem_set,holdout_set}.csv
    ensemble_data/<ds>/<model>/<seed>/<label>/synth_1x.csv

Sets, as ensemble_mia's ``load_required_files`` builds them for attack size n:

    members      the first n rows of mem_set (a uniform sample of X_train)
    non-members  holdout shuffled (random_state 42), rows [0, n)
    reference    the same shuffle, rows [n, 2n); never overlaps the non-members
    synthetic    the released counterfactuals (all of them)

Scores: the 21 attackers of ensemble_mia's ``MIAEvaluator`` (DCR, DCR-diff,
Gen-LRA, DPI, LOGAN, DOMIAS, MC, classifier), then the same ensembles over
their scores (mean, median, quantiles, min/max/range, majority votes).
Metrics per score: AUC, TPR at FPR 0 / 0.1% / 1% / 10%, PR-AUC.

Differences from ensemble_mia, all deliberate:

* the ``numerical_features`` file is honoured: those columns are scaled as
  numbers and the rest ordinal-encoded as categories. ensemble_mia reads the
  file but its transformer guesses from the number of distinct values instead;
* one JSON per (label, attack size) under --out-dir, written atomically,
  instead of appending to one shared CSV (many array tasks write at once);
* no ROC / PR plots (two PNGs per score: ~80 per run);
* an attacker that raises (e.g. a singular KDE on a near-constant release)
  is recorded under ``failed`` and left out of the ensembles, instead of
  losing the whole run;
* the random generators (random, numpy, torch) are reseeded before every
  (label, attack size) from (seed, label, size), so a result does not depend
  on which other labels the same call attacked, or skipped, before it.

Output: <out-dir>/<ds>/<model>/seed_<s>/ensemble_<label>_a<n>.json
with ``headline`` = the majority-vote ensemble and the strongest single score.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import zlib
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
os.environ.setdefault("TQDM_DISABLE", "1")   # synth_mia's per-record progress bars

#: ensemble_mia's MIAEvaluator, in its order: (name, attacker class, params).
ATTACKERS: List[Tuple[str, str, Dict]] = [
    ("dcr_l1", "dcr", {"distance_type": 1}),
    ("dcr_l2", "dcr", {"distance_type": 2}),
    ("dcr_diff_l1", "dcr_diff", {"distance_type": 1}),
    ("dcr_diff_l2", "dcr_diff", {"distance_type": 2}),
    *[(f"gen_lra_k{k}", "gen_lra", {"k_nearest": k}) for k in (1, 5, 10, 20, 50)],
    *[(f"dpi_{d}_k{k}", "dpi", {"distance": d, "k_nearest": k})
      for d in ("l2", "l1") for k in (5, 10, 15, 20)],
    ("logan", "logan", None),
    ("domias", "domias", None),
    ("mc", "mc", None),
    ("classifier", "classifier", None),
]
TARGET_FPRS = [0, 0.001, 0.01, 0.1]
#: the score reported as "the ensemble" in the tables
ENSEMBLE = "majority_vote_median"


# -------------------------------------------------------------------- data
def load_sets(data_dir: Path, dataset: str, model: str, seed: int, label: str,
              size: int) -> Dict[str, pd.DataFrame]:
    seed_dir = data_dir / dataset / model / str(seed)
    mem = pd.read_csv(seed_dir / "mem_set.csv")
    holdout = pd.read_csv(seed_dir / "holdout_set.csv")
    synth = pd.read_csv(seed_dir / label / "synth_1x.csv")
    if len(mem) < size:
        raise ValueError(f"mem_set has {len(mem)} rows, attack size {size} needs {size}")
    if len(holdout) < 2 * size:
        raise ValueError(f"holdout_set has {len(holdout)} rows, attack size {size} "
                         f"needs {2 * size} (non-members + reference)")
    holdout = holdout.sample(frac=1, random_state=42).reset_index(drop=True)
    return {"mem": mem.iloc[:size], "non_mem": holdout.iloc[:size],
            "ref": holdout.iloc[size:2 * size], "synth": synth}


def numerical_features(data_dir: Path, dataset: str) -> List[int]:
    lines = (data_dir / dataset / "numerical_features.csv").read_text().split()
    return [int(x) for x in lines[1:]]


def preprocess(sets: Dict[str, pd.DataFrame], num_idx: List[int]) -> Dict[str, np.ndarray]:
    """Fit on the synthetic data (as ensemble_mia does), transform all four."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    cols = list(sets["synth"].columns)
    num = [cols[i] for i in num_idx]
    cat = [c for c in cols if c not in num]
    transformer = ColumnTransformer([
        ("numerical", StandardScaler(), num),
        ("categorical", Pipeline([
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scaler", StandardScaler())]), cat),
    ], remainder="drop")
    transformer.fit(sets["synth"])
    return {k: np.asarray(transformer.transform(v[cols]), dtype=np.float64)
            for k, v in sets.items()}


# ------------------------------------------------------------------ attack
def run_attackers(X: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, str]]:
    from synth_mia import attackers as A

    scores, failed, labels = {}, {}, None
    for name, cls, params in ATTACKERS:
        attacker = getattr(A, cls)(hyper_parameters=params) if params else getattr(A, cls)()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y, s = attacker.attack(X["mem"], X["non_mem"], X["synth"], X["ref"])
            s = np.asarray(s, dtype=np.float64).ravel()
            if not np.isfinite(s).any():
                raise ValueError("no finite scores")
            # ensemble_mia leaves +-inf in; clip so ranks survive the ensembles
            finite = s[np.isfinite(s)]
            s = np.nan_to_num(s, nan=np.median(finite), posinf=finite.max() + 1,
                              neginf=finite.min() - 1)
            scores[name] = s
            labels = y if labels is None else labels
        except Exception as exc:  # noqa: BLE001 -- recorded, not hidden
            failed[name] = f"{type(exc).__name__}: {exc}"[:300]
    if labels is None:
        raise RuntimeError(f"every attacker failed: {failed}")
    return pd.DataFrame(scores), np.asarray(labels), failed


def ensembles(score_df: pd.DataFrame) -> pd.DataFrame:
    """ensemble_mia's MIAEvaluator._create_ensemble_methods, unchanged."""
    base = score_df.reset_index(drop=True)
    out = base.copy()
    out["mean"] = base.mean(axis=1)
    out["median"] = base.median(axis=1)
    out["q25"] = base.quantile(0.25, axis=1)
    out["q75"] = base.quantile(0.75, axis=1)
    out["iqr"] = out["q75"] - out["q25"]
    out["max"] = base.max(axis=1)
    out["min"] = base.min(axis=1)
    out["range"] = out["max"] - out["min"]

    def vote(percentile: Optional[float] = None) -> pd.Series:
        q = base.median(axis=0) if percentile is None else base.quantile(percentile / 100, axis=0)
        return (base >= q).astype(int).mean(axis=1)

    out["majority_vote_median"] = vote()
    for p in range(90, 99):
        out[f"majority_vote_{p}"] = vote(p)
    return out


def metrics(y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    out = {"auc_roc": float(roc_auc_score(y, s)),
           "pr_auc": float(average_precision_score(y, s))}
    for t in TARGET_FPRS:
        out[f"tpr_at_fpr_{t}"] = float(np.interp(t, fpr, tpr))
    return out


def attack_seed(seed: int, label: str, size: int) -> int:
    """Stable across processes and runs (unlike hash()): one stream per result."""
    return zlib.crc32(f"{seed}|{label}|{size}".encode()) & 0x7FFFFFFF


def reseed(value: int) -> None:
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def attack_one(args, label: str, size: int, num_idx: List[int]) -> Dict:
    t0 = time.perf_counter()
    sets = load_sets(args.data_dir, args.dataset, args.model, args.seed, label, size)
    X = preprocess(sets, num_idx)
    score_df, y, failed = run_attackers(X)
    all_scores = ensembles(score_df)
    results = {col: metrics(y, all_scores[col].to_numpy(float)) for col in all_scores}
    individual = [c for c in score_df.columns]
    strongest = max(individual, key=lambda c: abs(results[c]["auc_roc"] - 0.5))
    ens = results[ENSEMBLE]
    seconds = time.perf_counter() - t0
    if args.save_scores:
        out = args.out_dir / args.dataset / args.model / f"seed_{args.seed}"
        out.mkdir(parents=True, exist_ok=True)
        all_scores.assign(is_member=y).to_csv(out / f"ensemble_{label}_a{size}_scores.csv",
                                              index=False)
    return {
        "dataset": args.dataset, "model": args.model, "seed": args.seed, "label": label,
        "attack_size": size, "n_members": len(sets["mem"]),
        "n_non_members": len(sets["non_mem"]), "n_reference": len(sets["ref"]),
        "n_synth": len(sets["synth"]), "numerical_features": num_idx,
        "seconds": seconds, "failed": failed,
        "rng_seed": attack_seed(args.seed, label, size),
        "headline": {
            "ensemble": ENSEMBLE,
            "ensemble_auc": ens["auc_roc"],
            "ensemble_adv": 2 * abs(ens["auc_roc"] - 0.5),
            "ensemble_tpr_at_fpr_0.01": ens["tpr_at_fpr_0.01"],
            # chosen after the fact on the same members: an optimistic,
            # worst-case-for-privacy figure
            # direction-free, max(AUC, 1 - AUC): the attacker may flip a score
            "strongest": strongest,
            "strongest_auc": 0.5 + abs(results[strongest]["auc_roc"] - 0.5),
            "strongest_adv": 2 * abs(results[strongest]["auc_roc"] - 0.5),
        },
        "results": results,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--labels", nargs="+", required=True,
                   help="released runs to attack (folders under the seed directory)")
    p.add_argument("--attack-sizes", nargs="+", type=int, default=[500])
    p.add_argument("--data-dir", type=Path, default=REPO / "ensemble_data")
    p.add_argument("--out-dir", type=Path, default=REPO / "mia_results")
    p.add_argument("--save-scores", action="store_true",
                   help="also write every per-record score (for ROC plots)")
    p.add_argument("--force", action="store_true", help="redo finished runs")
    args = p.parse_args(argv)

    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

    num_idx = numerical_features(args.data_dir, args.dataset)
    out_dir = args.out_dir / args.dataset / args.model / f"seed_{args.seed}"
    failures = 0
    for label in args.labels:
        for size in args.attack_sizes:
            path = out_dir / f"ensemble_{label}_a{size}.json"
            if path.exists() and not args.force:
                print(f"skip (done)  {label}  n={size}")
                continue
            reseed(attack_seed(args.seed, label, size))
            try:
                r = attack_one(args, label, size, num_idx)
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                print(f"FAILED       {label}  n={size}: {exc}", file=sys.stderr)
                failures += 1
                continue
            atomic_write_json(path, r)
            h = r["headline"]
            print(f"{label}  n={size}  |synth|={r['n_synth']}  "
                  f"ensemble AUC {h['ensemble_auc']:.3f}  "
                  f"strongest {h['strongest']} {h['strongest_auc']:.3f}  "
                  f"({r['seconds']:.0f}s" + (f", {len(r['failed'])} attacker(s) failed"
                                             if r["failed"] else "") + ")")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Generate counterfactuals for a random sample of eval-set instances.

    python generate_cf.py --dataset adult --model RF --seed 0 --instance-num 50

Loads the artifacts written by ``explainer_train.py`` — the dataset (for the
eval split and the feature metadata) and the fitted NICE explainer — and
explains ``--instance-num`` instances drawn at random from the eval split. The
eval split exists for exactly this and is never seen during training.

Output layout, under ``artifacts/<dataset>/<model>/``::

    cf_files/
      nice.csv                        counterfactuals from NICE
      <method>_epsilon_<e>_k_<k>.csv  one file per DP combination

``cf_files`` holds *valid* counterfactuals only — ones that flip the predicted
class. Two kinds of instance therefore have no row there: those the explainer
could not answer for at all, and those where it returned a candidate that
leaves the prediction unchanged. The search returns its best effort even when
it never reaches the target class, so the second kind is common at small
epsilon and is not a bug.

Both kinds stay on record in ``cf_results`` — ``found`` False for the first,
``valid`` False for the second — and both count against ``coverage`` (the
success rate) in the summary. Every other aggregate averages over the valid
counterfactuals alone, i.e. exactly the rows written to ``cf_files``.

The private methods' answers are projected onto the dataset's declared public
domain before anything is scored or saved — numerics clipped to the declared
range and rounded where declared integer, categoricals snapped to an allowed
code (see ``dataloader/domain.py``). Post-processing on a private release with
public bounds, so it costs no budget, and the prediction, the metrics and the
stored row all describe the same point. Which bounds were declared and which
fell back to observed values is recorded under ``public_domain`` in the
summary.
    cf_results/
      cf_results_<seed>.csv           every combination, one table
      cf_summary_<seed>.json          aggregates, keyed by combination

A run is identified by ``--cf-method`` / ``--epsilon`` / ``--k``. NICE has
neither a budget nor a k, so both record as ``-`` and its file is just
``nice.csv``. The ``cf_files`` entry is replaced wholesale each run; the
``cf_results`` table is **append-only** — every run adds its rows after the
last line, header written once, nothing already on disk touched. So NICE and
every DP variant end up side by side, joinable to their counterfactuals on
``eval_index``. Re-running the same combination appends a second set of rows
rather than replacing the first; filter on ``cf_method`` / ``epsilon`` / ``k``
when reading, and delete the file if you want a clean slate.

Note ``--k`` (the method's k, recorded in the filename) is *not* the same as
``--k-neighbours`` (the neighbourhood size behind ``avg_dist_knn``).

Metrics in ``cf_results``
-------------------------
valid                flips the predicted class
n_changed            features changed w.r.t. the query
distance             HEOM distance from the query (the explainer's own metric)
cost                 sum of `change_cost` over the changed features
n_identical_train    training rows exactly equal to the counterfactual
min_dist_train       distance to the *nearest* training row
avg_dist_knn         mean distance to the k nearest training rows
avg_dist_random_k    mean distance to k training rows drawn at random
immutable_violation  changed a feature marked immutable

The last four are the privacy-flavoured ones. NICE returns a real training
record whenever the search copies every differing feature, so ``in_train`` /
``n_identical_train`` measure verbatim disclosure directly, while
``min_dist_train`` against ``avg_dist_random_k`` shows how much closer to the
training data a counterfactual sits than an arbitrary point would.
"""
from __future__ import annotations

import argparse
import math
import contextlib
import fcntl
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dataloader import artifacts, list_datasets, public_domain_for
from eval_metric import metric_for_eval
from dataloader.loader import LoadedDataset
from models import (
    MODEL_NAMES, UNTUNED, all_tuning_names, default_n_estimators,
    supports_n_estimators, tuned_params,
)


# =========================================================================
def select_instances(
    data: LoadedDataset,
    model,
    instance_num: int,
    rng: np.random.Generator,
    only_unfavourable: bool,
) -> np.ndarray:
    """Pick row indices into the eval split.

    With ``only_unfavourable`` the pool is restricted to instances the model
    does *not* already put in the favourable class — the ones for which a
    counterfactual is a meaningful question at all.
    """
    pool = np.arange(len(data.y_eval))
    if only_unfavourable:
        predicted = model.predict_proba(data.X_eval.copy()).argmax(axis=1)
        pool = pool[predicted != data.favourable_class]
        if pool.size == 0:
            raise SystemExit(
                "no eval instances are predicted outside the favourable class "
                f"({data.favourable_class}); drop --only-unfavourable"
            )

    if instance_num > pool.size:
        print(
            f"warning: asked for {instance_num} instances, only {pool.size} available; "
            "using all of them"
        )
        instance_num = pool.size
    return rng.choice(pool, size=instance_num, replace=False)


def build_explainer(args, data: LoadedDataset, model, epsilon_selection, epsilon_cf, cf_k, domain=None):
    """Return the explainer for ``--cf-method``.

    ``nice`` reuses the artifact fitted by ``explainer_train.py``. The DP
    methods cannot: that artifact is a ``nice.NICE`` instance with no privacy
    machinery, so their explainers are fitted here on the same training split
    and the same model, which keeps the methods comparable.

    ``dp_nice`` returns per-call kwargs -- it spends its budget on every
    explanation. ``funcdpc`` returns none: its budget is spent once, inside the
    constructor, and the fitted object is the private release.
    """
    saved = artifacts.load_explainer_artifact(
        args.dataset, args.model, args.seed, args.artifact_dir, args.n_estimators,
        args.tuning,
    )
    if args.cf_method == "nice":
        return saved, {}

    if args.cf_method == "dpctgan":
        # Plain NICE, but its candidate pool is the DP synthetic training set
        # rather than the real one. The model is unchanged -- it is still the
        # classifier trained on real data -- so this privatises the data the
        # explainer draws from, where dp_nice privatises the search and funcdpc
        # privatises the model of the data. No real training record can be
        # copied into a counterfactual, because NICE never sees one.
        #
        # Built here rather than loaded, for the same reason the other private
        # methods are: the saved artifact is a NICE fitted on the real split.
        # Every other argument matches explainer_train.py's, so the only
        # difference between this and `nice` is the pool.
        from dpsynth import load_synthetic
        from dpsynth.artifact import split_fingerprint
        if args.epsilon is None:
            raise SystemExit(
                "--epsilon is required for --cf-method dpctgan: it names which "
                "synthetic pool to search"
            )
        X_synth, y_synth, synth_meta = load_synthetic(
            args.dataset, args.seed, args.epsilon, list(data.feature_names),
            artifact_dir=args.artifact_dir,
            # The pool must have been fitted on the split this run is using.
            # Same seed is necessary but not sufficient -- see split_fingerprint.
            expect_fingerprint=split_fingerprint(data.X_train, data.y_train),
        )
        import nice
        explainer = nice.NICE(
            predict_fn=model.predict_proba,
            X_train=X_synth.copy(),
            cat_feat=data.cat_feat,
            num_feat=data.num_feat,
            y_train=y_synth.copy(),
            optimization="sparsity",
            justified_cf=True,
        )
        # Metrics are measured against the REAL training split, with a metric
        # normalised by it -- not by the synthetic pool. The search keeps the
        # pool's own metric, since which synthetic neighbour it picks is part of
        # the method; everything reported is put on the real data's scale so it
        # is comparable with the other three methods. See eval_metric.py.
        from eval_metric import real_data_metric, repair_degenerate_scale
        explainer.eval_distance_metric = real_data_metric(data)

        # The search metric can still have a constant column from the pool, and
        # that is what blows distances up to ~1e10, so repair it there.
        repaired, stuck = repair_degenerate_scale(
            explainer.distance_metric, data, domain)
        if repaired:
            print(f"          ! constant in this pool, so the search "
                  f"normalises by the declared range instead: "
                  f"{', '.join(repaired)}")
        if stuck:
            print(f"          ! constant in this pool and no declared range to "
                  f"fall back on: {', '.join(stuck)}")

        tvd = synth_meta.get("mean_tvd")
        spent = synth_meta.get("epsilon_spent")
        print(f"          dpctgan pool: {len(X_synth)} synthetic rows at "
              f"epsilon={args.epsilon:g}"
              + (f" (accountant reported {spent:.4f}" if spent else "")
              + (f" at delta={synth_meta['delta']:.3g})"
                 if spent and synth_meta.get("delta") else ")" if spent else "")
              + (f", mean TVD {tvd:.3f} from the real marginals" if tvd else ""))
        if synth_meta.get("accounting_sound") is False:
            # Repeated here rather than left in the synthesis log: the pool may
            # have been fitted on another machine days earlier, and this is the
            # run whose numbers end up in a table.
            print("          ! this epsilon is a nominal setting, not a "
                  "certified bound -- see dpsynth/ACCOUNTING.md")
        if tvd is not None and tvd > 0.4:
            print(f"          ! this pool is far from the real data (TVD "
                  f"{tvd:.3f}); expect poor coverage. That is the method at a "
                  f"small budget, not a failure of this run.")
        return explainer, {}

    if args.cf_method == "funcdpc":
        # One release per (dataset, model, seed, epsilon, K), loaded if it has
        # been fitted before -- by `python -m dpc.fit` or an earlier run.
        from dpc.integration import obtain_explainer
        explainer, source = obtain_explainer(
            dataset=args.dataset, model_name=args.model, seed=args.seed,
            predict_fn=model.predict_proba, X_train=data.X_train, y_train=data.y_train,
            cat_feat=data.cat_feat, num_feat=data.num_feat,
            epsilon=args.epsilon, K=cf_k, public_domain=domain,
            artifact_dir=args.artifact_dir, n_estimators=args.n_estimators, tuning=args.tuning,
        )
        print(f"          funcdpc release: {source}")
        return explainer, {}

    import dpnice  # local import: only the DP path needs it

    explainer = dpnice.NICE(
        predict_fn=model.predict_proba,
        X_train=data.X_train.copy(),
        cat_feat=data.cat_feat,
        num_feat=data.num_feat,
        y_train=data.y_train.copy(),
        optimization=saved.optimization,
        justified_cf=True,
        random_state=args.seed,
        public_domain=domain,
        # Under the predictive manager the mechanism cap is H < Q (see
        # resolve_dp_nice_budget); otherwise it is --max-queries itself.
        max_queries=getattr(args, "mechanism_cap", None) or args.max_queries,
        allow_observed_bounds=args.allow_observed_bounds,
        prediction_radius=(
            None if args.prediction_radius is None
            else args.prediction_radius * data.X_train.shape[1]
        ),
    )
    # Fail here, once, rather than inside explain_one, whose catch-all would
    # turn a missing public bound into 10,000 silent "not found" rows.
    try:
        explainer._require_public_bounds()
    except ValueError as exc:
        raise SystemExit(f"dp_nice on {args.dataset}: {exc}")
    kwargs = dict(
        epsilon=float(epsilon_selection),
        k=int(cf_k),
        composition=args.composition,
        epsilon_cf=epsilon_cf,
    )
    return explainer, kwargs


def explain_one(
    explainer,
    x: np.ndarray,
    target_class,
    explain_kwargs=None,
    project=None,
) -> Optional[np.ndarray]:
    """Run the explainer on a single row, returning ``None`` on failure.

    ``x`` is copied because ``data_NICE.fit_to_X`` casts in place.

    ``project`` is the public-domain projection (``PublicDomain.project``):
    clip numerics to the declared range, round the integer-valued ones, snap
    categoricals to an allowed code. Laplace noise and DPC's decoder both leave
    values like ``38.42`` that no dataset contains; projecting here — before
    the model sees the counterfactual — means the prediction, the metrics and
    the saved row all describe the same point. It is post-processing on a
    private release using public bounds, so it costs no budget. It replaces an
    earlier blanket ``np.rint`` over every numeric column, which was wrong for
    continuous features (GiveMeSomeCredit's two ratios were being rounded to
    0 or 1).
    """
    try:
        cf = explainer.explain(x.copy(), target_class=target_class, **(explain_kwargs or {}))
    except Exception as exc:  # NICE raises bare IndexError when no candidate exists
        print(f"  ! explain failed: {type(exc).__name__}: {exc}")
        return None
    if cf is None:
        return None
    cf = np.asarray(cf, dtype=np.float64).reshape(1, -1)
    if project is not None:
        cf = project(cf)
    return cf


def train_distance_stats(
    explainer, data: LoadedDataset, cf: np.ndarray, k: int, rng: np.random.Generator
) -> Dict[str, Any]:
    """How close does this counterfactual sit to the training data?

    ``avg_dist_random_k`` is the baseline that makes ``avg_dist_knn``
    interpretable: the gap between them is how much the counterfactual is
    hugging real records rather than landing anywhere in the space.

    Measured with :func:`eval_metric.metric_for_eval`, not the explainer's
    search metric. They are the same object for every method whose pool is the
    real training split; for dpctgan the search metric is normalised by the
    synthetic pool, which would put these distances on a scale the other
    methods' numbers cannot be compared against.
    """
    distances = metric_for_eval(explainer).measure(cf, data.X_train)
    n_train = distances.size
    kk = int(min(k, n_train))

    nearest = np.partition(distances, kk - 1)[:kk] if kk < n_train else distances
    random_idx = rng.choice(n_train, size=kk, replace=False)

    return {
        "n_identical_train": int(np.sum(np.all(np.isclose(data.X_train, cf), axis=1))),
        "min_dist_train": float(distances.min()),
        "avg_dist_knn": float(nearest.mean()),
        "avg_dist_random_k": float(distances[random_idx].mean()),
    }


PROVENANCE_KEYS = ("eval_index", "call", "answer_source", "reused_from_eval_index",
                   "role", "rank", "train_index")


def record_provenance(explainer, data: LoadedDataset, eval_index: int,
                      x: np.ndarray, cf: Optional[np.ndarray]) -> None:
    """Keep what this answer was built from, on ``explainer.provenance_rows``.

    DP-NICE only (``last_provenance`` is set by dpnice.NICE.explain). One row
    per role, coded values (the codebook of the dataset artifact):

        query              the instance explained
        cf                 the counterfactual as released (projected), if any
        neighbour_raw      a training record the mechanism selected (train_index
                           is its row in X_train), as stored in the data
        neighbour_private  the same record after Laplace / randomised response,
                           i.e. what the search started from

    Answers from the cache (``prediction`` / ``cache``) carry no neighbours;
    ``reused_from_eval_index`` names the query whose released counterfactual
    was returned instead.

    These rows include raw training records: research bookkeeping for later
    analyses (e.g. a CF-only attack), never part of the release.
    """
    prov = getattr(explainer, "last_provenance", None)
    if prov is None:
        return
    rows = explainer.__dict__.setdefault("provenance_rows", [])
    call_eval = explainer.__dict__.setdefault("_call_eval", {})
    call_eval[prov["call"]] = eval_index
    reused = prov.get("reused_call")
    base = {"eval_index": eval_index, "call": prov["call"],
            "answer_source": getattr(explainer, "last_answer_source", None),
            "reused_from_eval_index": call_eval.get(reused) if reused is not None else None}
    names = list(data.feature_names)

    def add(role, values, rank=None, train_index=None):
        rows.append({**base, "role": role, "rank": rank, "train_index": train_index,
                     **dict(zip(names, np.asarray(values, dtype=np.float64).ravel()))})

    add("query", x)
    if cf is not None:
        add("cf", cf)
    idx = prov.get("neighbour_idx")
    if prov.get("neighbours_raw") is not None:
        for j, (raw, priv) in enumerate(zip(prov["neighbours_raw"], prov["neighbours_private"])):
            t = int(idx[j]) if idx is not None and j < len(idx) else None
            add("neighbour_raw", raw, j, t)
            add("neighbour_private", priv, j, t)


# =========================================================================
def generate(
    data: LoadedDataset,
    model,
    explainer,
    indices: np.ndarray,
    target_class,
    k: int,
    rng: np.random.Generator,
    explain_kwargs=None,
    project=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Explain each selected instance.

    Returns ``(counterfactuals, results)``. The first holds only the instances
    whose counterfactual is *valid* — it flips the predicted class — because a
    row that leaves the prediction alone is not a counterfactual. The second
    has one row per *requested* instance, so both the outright failures
    (``found`` False) and the returned-but-ineffective ones (``valid`` False)
    stay visible there. Join them on ``eval_index``.
    """
    cf_rows: List[Dict[str, Any]] = []
    result_rows: List[Dict[str, Any]] = []
    immutable = np.asarray(data.immutable_feat, dtype=int)
    # Budget-manager bookkeeping (dp_nice only; read, never acted on): how
    # each query was answered, and the query at which the mechanism cap was
    # reached. Kept on the explainer, so cf_results keeps its columns.
    sources: Dict[str, int] = {}
    explainer.budget_exhausted_at = None

    for n, idx in enumerate(indices, start=1):
        x = data.X_eval[idx : idx + 1].copy()
        proba_x = model.predict_proba(x)
        class_x = int(proba_x.argmax())

        start = time.perf_counter()
        if hasattr(explainer, "last_answer_source"):
            explainer.last_answer_source = None
        cf = explain_one(explainer, x, target_class, explain_kwargs, project)
        elapsed = time.perf_counter() - start
        record_provenance(explainer, data, int(idx), x, cf)
        if hasattr(explainer, "last_answer_source"):
            src = explainer.last_answer_source or "error"
            sources[src] = sources.get(src, 0) + 1
            if (explainer.budget_exhausted_at is None
                    and getattr(explainer, "budget_exhausted", False)):
                explainer.budget_exhausted_at = n
            explainer.answer_sources = dict(sources)

        row: Dict[str, Any] = {
            "eval_index": int(idx),
            "y_true": int(data.y_eval[idx]),
            "pred_query": class_x,
            "proba_query": float(proba_x[0, class_x]),
            "seconds": elapsed,
        }

        if cf is None:
            row.update(
                found=False, pred_cf=None, proba_cf=None, valid=False,
                n_changed=None, distance=None, cost=None,
                verbatim=None, immutable_violation=None, changed_features="",
                n_identical_train=None, min_dist_train=None,
                avg_dist_knn=None, avg_dist_random_k=None,
            )
        else:
            proba_cf = model.predict_proba(cf)
            class_cf = int(proba_cf.argmax())
            changed = np.flatnonzero(~np.isclose(cf[0], x[0]))
            stats = train_distance_stats(explainer, data, cf, k, rng)
            valid = bool(class_cf != class_x)

            row.update(
                found=True,
                pred_cf=class_cf,
                proba_cf=float(proba_cf[0, class_cf]),
                valid=valid,
                n_changed=int(changed.size),
                # Proximity, on the real data's scale -- see train_distance_stats.
                distance=float(
                    metric_for_eval(explainer).measure(x, cf)[0]
                ),
                cost=float(data.change_cost[changed].sum()),
                verbatim=bool(stats["n_identical_train"] > 0),
                immutable_violation=bool(np.intersect1d(changed, immutable).size > 0),
                changed_features="|".join(data.feature_names[j] for j in changed),
                **stats,
            )

            # -- file 1: the counterfactual itself -------------------------
            # Only if it flips the class. The search returns its best candidate
            # even when it never reached the target class (see
            # ``best_first.optimize``), so `cf is not None` says the explainer
            # answered, not that the answer works -- and a row that leaves the
            # prediction where it was is not a counterfactual. Those stay in
            # cf_results, where `valid` is False and the metrics explain why.
            cf_decoded = data.as_frame(cf).iloc[0]
            if valid:
                cf_rows.append(
                    {
                        "eval_index": int(idx),
                        **{f: cf_decoded[f] for f in data.feature_names},
                        "in_train": bool(stats["n_identical_train"] > 0),
                    }
                )

        # Decoded before/after, so the results file reads without the codebook.
        query_decoded = data.as_frame(x).iloc[0]
        for feature in data.feature_names:
            row[f"q_{feature}"] = query_decoded[feature]
        if cf is not None:
            for feature in data.feature_names:
                row[f"cf_{feature}"] = cf_decoded[feature]

        result_rows.append(row)
        if n % 25 == 0 or n == len(indices):
            print(f"  explained {n}/{len(indices)}")

    return pd.DataFrame.from_records(cf_rows), pd.DataFrame.from_records(result_rows)


@contextlib.contextmanager
def results_lock(path: Path):
    """Exclusive lock on ``<path>.lock`` while this run writes its results.

    cf_results_<seed>.csv is appended to and cf_summary_<seed>.json is
    read-modify-written; Slurm array tasks that share a seed (one per epsilon)
    write them concurrently, and without the lock rows interleave and summary
    entries are lost.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def append_results(results: pd.DataFrame, path: Path) -> int:
    """Append this run to the results table, leaving existing rows untouched.

    Rows are written after the last line, with the header emitted only when the
    file is new. Nothing already on disk is read back or rewritten, so earlier
    runs survive verbatim — including a re-run of the same combination, which
    appends a second set of rows rather than replacing the first.

    Returns the total row count after the append.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    has_data = path.exists() and path.stat().st_size > 0

    if not has_data:
        results.to_csv(path, index=False)
        return len(results)

    # Appending to a CSV is positional: if the header on disk does not match
    # what we are about to write, every later row would be silently misaligned.
    existing_columns = list(pd.read_csv(path, nrows=0).columns)
    if set(existing_columns) != set(results.columns):
        missing = sorted(set(existing_columns) - set(results.columns))
        extra = sorted(set(results.columns) - set(existing_columns))
        raise SystemExit(
            f"cannot append to {path}: its columns differ from this run's.\n"
            f"  only on disk : {missing or 'none'}\n"
            f"  only in run  : {extra or 'none'}\n"
            "Move or delete the old file, or re-run the earlier combinations."
        )

    results[existing_columns].to_csv(path, mode="a", header=False, index=False)
    # -1 for the header line.
    with path.open() as handle:
        return sum(1 for _ in handle) - 1


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` in one step, so no reader ever sees it half-written.

    Writing in place truncates first: a task killed by its time limit between
    the truncate and the write leaves an empty or partial file behind.
    """
    import os
    import socket
    import uuid

    # host + pid + random: PIDs repeat across compute nodes sharing a filesystem
    tmp = path.with_name(
        f".{path.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "x") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def merge_summary(path: Path, label: str, payload: Dict[str, Any]) -> None:
    """Keep one JSON object per seed, keyed by combination label."""
    import json

    existing: Dict[str, Any] = {}
    if path.exists() and path.stat().st_size > 0:
        try:
            existing = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            # Never start over from {}: that silently drops every other run's
            # entry. This run's rows are already in cf_results, so
            # rebuild_summaries.py can restore the file, this entry included.
            raise SystemExit(
                f"{path} is not valid JSON ({exc}); refusing to overwrite it. "
                "Run rebuild_summaries.py to restore it from cf_results."
            )
    existing[label] = payload
    atomic_write_text(path, json.dumps(existing, indent=2, default=str))


def summarise(results: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate a run.

    An instance ends in one of three states, and the counts name all three:
    the explainer raised or returned nothing (``n_failed``), it returned a
    candidate that does not flip the class (``n_explained - n_valid``), or it
    returned a working counterfactual (``n_valid``). Only the last kind reaches
    ``cf_files``, so ``n_valid`` is that file's row count.

    ``coverage`` is the success rate over every requested instance, and the
    only figure the two unsuccessful states affect. Every other aggregate
    averages over the *valid* counterfactuals, describing the ones that made it
    into the file rather than being dragged down by the ones that did not.
    ``validity`` is the share of returned candidates that work, so read it
    against ``coverage``: high validity with low coverage means the method
    answered rarely but well.
    """
    found = results[results["found"]]
    valid = results[results["valid"].fillna(False).astype(bool)]
    n_failed = int(len(results) - len(found))

    def mean(col: str) -> float:
        return float(valid[col].mean()) if len(valid) else float("nan")

    return {
        "n_instances": int(len(results)),
        "n_explained": int(len(found)),
        "n_valid": int(len(valid)),
        "n_failed": n_failed,
        # the success rate: a valid counterfactual per requested instance
        "coverage": float(len(valid) / len(results)) if len(results) else float("nan"),
        # of what the explainer did return, how much of it actually works
        "validity": float(len(valid) / len(found)) if len(found) else float("nan"),
        "sparsity": mean("n_changed"),
        "proximity": mean("distance"),
        "cost": mean("cost"),
        "in_train_rate": mean("verbatim"),
        "n_identical_train": mean("n_identical_train"),
        "min_dist_train": mean("min_dist_train"),
        "avg_dist_knn": mean("avg_dist_knn"),
        "avg_dist_random_k": mean("avg_dist_random_k"),
        "immutable_violations": int(valid["immutable_violation"].sum()) if len(valid) else 0,
        "seconds_per_instance": mean("seconds"),
    }


# =========================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate counterfactuals for random eval-set instances.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", default="adult", choices=list_datasets())
    p.add_argument("--model", default="RF", choices=list(MODEL_NAMES))
    p.add_argument("--seed", type=int, default=0,
                   help="identifies which trained artifacts to load")
    p.add_argument("--n-estimators", type=int, default=None,
                   help="forest size the artifacts were trained at, for RF and "
                        "XGBoost. Defaults to what --tuning specifies, else 300. "
                        "Must match explainer_train.py, since it is part of the "
                        "artifact filenames")
    p.add_argument("--tuning", default=UNTUNED, choices=all_tuning_names(),
                   help="which tuned model to explain. Must match the value "
                        "explainer_train.py was given: each setting has its own "
                        "artifact directory, and the counterfactuals go there too")
    p.add_argument("--instance-num", type=int, default=50,
                   help="how many eval instances to explain")
    # -- which counterfactual method this run represents -------------------
    # NICE has no privacy budget and no k; DP methods will set both, and the
    # triple picks the cf_files/ filename and tags the cf_results/ rows.
    p.add_argument("--cf-method", default="nice",
                   choices=("nice", "dp_nice", "funcdpc", "dpctgan"),
                   help="counterfactual method producing these explanations. "
                        "dp_nice privatises NICE's neighbour selection per "
                        "query; funcdpc is Yang et al.'s DPC -- a tied "
                        "autoencoder trained once under the functional "
                        "mechanism, whose counterfactuals are post-processing")
    p.add_argument("--epsilon", type=float, default=None,
                   help="privacy budget; a DP method needs this (or, for "
                        "dp_nice, --epsilon-total). Recorded as '-' for nice. "
                        "Spent by EVERY explanation for dp_nice; spent once "
                        "at fit time for funcdpc")
    p.add_argument("--k", type=int, default=None,
                   help="the method's k, recorded in the filename: neighbours "
                        "drawn for dp_nice (default 1), hidden width of the "
                        "autoencoder for funcdpc (default 8), '-' for nice")
    p.add_argument("--epsilon-split", type=float, default=0.5,
                   help="dp_nice only: fraction of --epsilon spent on selecting "
                        "the neighbours; the remainder privatises every "
                        "feature of each selected neighbour once (Laplace / "
                        "randomised response) before the search. 1.0 spends "
                        "everything on selection and copies values verbatim "
                        "(no guarantee for the values).")
    p.add_argument("--composition", default="sequential",
                   choices=("sequential", "parallel"),
                   help="dp_nice only: how --epsilon is split across the k draws. "
                        "'parallel' is an ablation that is not epsilon-DP for "
                        "k > 1 and is never used in reported results")
    p.add_argument("--max-queries", type=int, default=None,
                   help="dp_nice only: lifetime query budget Q. The first Q "
                        "explanations run the mechanism (total cost Q * epsilon) "
                        "and are cached; later ones return the cached "
                        "counterfactual closest to the query, with no model or "
                        "data access. Default: unlimited (one budget per query)")
    p.add_argument("--epsilon-total", type=float, default=None,
                   help="dp_nice only: total budget for the WHOLE run, in place "
                        "of --epsilon. Needs --max-queries Q; each of the at "
                        "most Q mechanism runs gets its share under "
                        "--accounting. Filed as dp_nice_q<Q> with epsilon = total")
    p.add_argument("--accounting", default="basic", choices=("basic", "zcdp"),
                   help="dp_nice only: how the total is divided over Q runs. "
                        "basic: total / Q, pure DP. zcdp: zero-concentrated DP "
                        "(Bun & Steinke 2016), (total, --delta)-DP, more per run "
                        "for large Q")
    p.add_argument("--delta", type=float, default=1e-5,
                   help="dp_nice with --accounting zcdp: the delta of the "
                        "(epsilon, delta) guarantee")
    p.add_argument("--prediction-radius", type=float, default=None,
                   help="dp_nice with --epsilon-total: predictive budget manager "
                        "(after Chatzikokolakis et al., arXiv:1311.4008). Before "
                        "running the mechanism, return a released counterfactual "
                        "if one is valid for the query and within HEOM distance "
                        "r * d (d = number of features: r is the average per-"
                        "feature difference allowed, as a fraction of its range). "
                        "Free: it reads no training data. Filed as "
                        "dp_nice_pred<r>_q<Q>")
    p.add_argument("--prediction-rate", type=float, default=0.5,
                   help="with --prediction-radius: the share PR of the Q queries "
                        "expected to be answered from the cache. The total is "
                        "divided over H = ceil((1 - PR) * Q) mechanism runs; "
                        "after H runs every query is answered from the cache. "
                        "PR changes quality only, never the guarantee")
    p.add_argument("--allow-observed-bounds", action="store_true",
                   help="dp_nice only: run even if the public domain falls back "
                        "to bounds observed in the data for some columns. Those "
                        "bounds are NOT covered by epsilon; ablation only")

    # Distinct from --k above: this one sizes the neighbourhood used by the
    # avg_dist_knn / avg_dist_random_k metrics.
    p.add_argument("--k-neighbours", type=int, default=5,
                   help="neighbourhood size for avg_dist_knn / avg_dist_random_k")

    p.add_argument("--sample-seed", type=int, default=None,
                   help="seed for choosing the instances (default: --seed)")
    p.add_argument("--artifact-dir", type=Path, default=None)
    p.add_argument("--target-class", default="other", choices=("other", "favourable"),
                   help="'favourable' forces the dataset's favourable_class")
    p.add_argument("--only-unfavourable", action="store_true",
                   help="sample only instances not already predicted favourable")
    p.add_argument("--no-save", action="store_true", help="print results, write nothing")
    p.add_argument("--skip-existing", action="store_true",
                   help="do nothing if this combination's counterfactual file and "
                        "summary entry both exist (lets a stage compute only the gaps)")
    return p.parse_args(argv)


def resolve_dp_nice_budget(args) -> Dict[str, Any]:
    """Work out what each dp_nice explanation spends, from either budget mode.

    ``--epsilon E`` (per query)
        Every explanation spends E. The run's cost grows with the number of
        mechanism runs N: N * E under basic composition.
    ``--epsilon-total T --max-queries Q`` (whole run)
        The run is held to T. Each of the at most Q mechanism runs spends
        ``per_query_epsilon(T, Q, accounting, delta)``; the explainer refuses
        to run the mechanism more than Q times and serves the rest from its
        cache, so the bound holds by construction. Results are filed under
        ``dp_nice_q<Q>`` (``_zcdp`` appended under zCDP accounting) with
        epsilon = T, so they never collide with per-query runs.

    Either way the explanation's budget is then divided by ``--epsilon-split``
    between selection and value noise.
    """
    from dpnice.utils.accounting import per_query_epsilon

    if not 0.0 < args.epsilon_split <= 1.0:
        raise SystemExit(
            f"--epsilon-split must be in (0, 1], got {args.epsilon_split}. "
            "The exponential mechanism needs a non-zero share; use 1.0 to "
            "give it everything and leave feature values unperturbed."
        )
    if args.k is None:
        args.k = 1  # one neighbour drawn, matching plain NICE's contract
    delta = args.delta if args.accounting == "zcdp" else None
    radius = getattr(args, "prediction_radius", None)
    rate = getattr(args, "prediction_rate", 0.5)

    if args.epsilon_total is not None:
        if args.epsilon is not None:
            raise SystemExit(
                "pass either --epsilon (per explanation) or --epsilon-total "
                "(whole run), not both")
        if args.max_queries is None:
            raise SystemExit(
                "--epsilon-total needs --max-queries Q: the total is divided "
                "over Q mechanism runs, and the explainer must stop at Q for "
                "the bound to hold. Use Q = --instance-num to run the "
                "mechanism for every query.")
        Q = int(args.max_queries)
        mode, eps_label = "total", args.epsilon_total
        method_name = f"dp_nice_q{Q}" + ("_zcdp" if args.accounting == "zcdp" else "")
        H = Q
        if radius is not None:
            if not 0.0 <= rate < 1.0:
                raise SystemExit(f"--prediction-rate must be in [0, 1), got {rate}")
            # At most H mechanism runs, fixed in advance; which queries get
            # one depends only on released outputs, so basic and zCDP
            # composition over H runs both hold as for the uniform manager.
            H = max(1, math.ceil((1.0 - rate) * Q))
            mode = "predictive"
            # PR = 0.5 keeps the original name; any other planned rate is in
            # the name, so PR-ablation runs never overwrite the PR = 0.5 ones.
            method_name = (f"dp_nice_pred{radius:g}_q{Q}"
                           + ("_zcdp" if args.accounting == "zcdp" else "")
                           + ("" if rate == 0.5 else f"_pr{rate:g}"))
        args.mechanism_cap = H
        eps0 = per_query_epsilon(args.epsilon_total, H, args.accounting, delta)
        guarantee = (f"({args.epsilon_total:g}, {delta:g})-DP" if delta
                     else f"{args.epsilon_total:g}-DP")
        describe = (f"total {guarantee} over at most {H} mechanism runs "
                    f"({args.accounting}) -> {eps0:.4g} per explanation"
                    + (f"; queries within r={radius:g} x d of a valid "
                       f"released CF are answered from the cache for free "
                       f"(expected rate {rate:g})"
                       if radius is not None else ""))
    else:
        if args.epsilon is None:
            raise SystemExit(
                "--cf-method dp_nice needs a budget: --epsilon E (spent by every "
                "explanation) or --epsilon-total T with --max-queries Q (for "
                "the whole run). Without one there is no guarantee to report."
            )
        if radius is not None:
            raise SystemExit(
                "--prediction-radius needs --epsilon-total T and --max-queries Q: "
                "the cache it answers from saves budget only when the run has a "
                "total to save")
        eps0 = args.epsilon
        mode, eps_label, method_name = "per_query", args.epsilon, "dp_nice"
        describe = (f"{eps0:g} per explanation; the run costs N * {eps0:g} "
                    "for N mechanism runs")

    # A share of 1.0 leaves nothing for the values: copy them verbatim rather
    # than add infinite noise -- hence None, not 0.
    eps_sel = eps0 * args.epsilon_split
    eps_cf = None if args.epsilon_split == 1.0 else eps0 * (1.0 - args.epsilon_split)
    return {
        "budget_mode": mode,
        "epsilon_total": args.epsilon_total if mode in ("total", "predictive") else None,
        "epsilon_per_query": eps0,
        "accounting": args.accounting,
        "delta": delta,
        "method_name": method_name,
        "epsilon_label": eps_label,
        "epsilon_selection": eps_sel,
        "epsilon_cf": eps_cf,
        "describe": describe,
    }


def run_guarantee(budget: Dict[str, Any], explainer) -> Dict[str, Any]:
    """What the finished run actually guarantees, from its mechanism-run count."""
    from dpnice.utils.accounting import total_epsilon

    n = int(getattr(explainer, "queries_answered", 0) or 0)
    eps = 0.0 if n == 0 else total_epsilon(
        budget["epsilon_per_query"], n, budget["accounting"], budget["delta"])
    return {"mechanism_runs": n, "run_epsilon": eps, "run_delta": budget["delta"] or 0.0}


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(
        args.sample_seed if args.sample_seed is not None else args.seed
    )

    # Resolve exactly as explainer_train.py did, so the filename matches what it
    # wrote: explicit flag, then the tuned setting, then the generic default.
    # None for models with no ensemble to size.
    if supports_n_estimators(args.model):
        try:
            tuned = tuned_params(args.dataset, args.model, args.tuning)
        except ValueError as exc:
            raise SystemExit(str(exc))
        args.n_estimators = (
            args.n_estimators
            or tuned.get("n_estimators")
            or default_n_estimators(args.model)
        )
    elif args.n_estimators is not None:
        raise SystemExit(
            f"--n-estimators does not apply to {args.model}: it is not an ensemble."
        )

    data: LoadedDataset = artifacts.load_dataset_artifact(
        args.dataset, args.seed, args.artifact_dir
    )
    model = artifacts.load_model_artifact(
        args.dataset, args.model, args.seed, args.artifact_dir, args.n_estimators,
        args.tuning,
    )
    epsilon_selection = epsilon_cf = None
    if args.cf_method != "dp_nice" and args.prediction_radius is not None:
        raise SystemExit("--prediction-radius is dp_nice's predictive budget manager")
    if args.cf_method != "dp_nice" and args.epsilon_total is not None:
        raise SystemExit("--epsilon-total is dp_nice's: the other methods spend "
                         "their budget once, at fit time")
    budget: Dict[str, Any] = {}
    method_name = args.cf_method          # what results / filenames call it
    if args.cf_method == "dp_nice":
        budget = resolve_dp_nice_budget(args)
        epsilon, cf_k = budget["epsilon_label"], args.k
        epsilon_selection, epsilon_cf = budget["epsilon_selection"], budget["epsilon_cf"]
        method_name = budget["method_name"]
    elif args.cf_method == "funcdpc":
        if args.epsilon is None:
            raise SystemExit(
                "--epsilon is MANDATORY for --cf-method funcdpc: it is the "
                "budget the functional mechanism spends, once, when the "
                "autoencoder is fitted. Pass e.g. --epsilon 1.0."
            )
        if args.k is None:
            from dpc.integration import DEFAULT_K
            args.k = DEFAULT_K
        if args.k <= 0:
            raise SystemExit(f"--k is the hidden width for funcdpc and must be positive, got {args.k}")
        # No split and no composition: the whole budget goes to one release.
        # These flags have dp_nice defaults, so only an explicit non-default
        # value can mean the caller expected them to do something here.
        if args.epsilon_split != 0.5 or args.composition != "sequential":
            raise SystemExit(
                "--epsilon-split and --composition are dp_nice's: funcdpc spends "
                "all of --epsilon at fit time and has no per-query budget to "
                "divide. Drop them."
            )
        epsilon, cf_k = args.epsilon, args.k
    elif args.cf_method == "dpctgan":
        if args.epsilon is None:
            raise SystemExit(
                "--epsilon is MANDATORY for --cf-method dpctgan: it names "
                "which synthetic pool to search. The budget was spent when the "
                "pool was fitted, not here. Pass e.g. --epsilon 1.0."
            )
        # k is DP-NICE's neighbour count and funcdpc's hidden width; the search
        # here is plain NICE, which draws exactly one neighbour.
        if args.k is not None:
            raise SystemExit(
                "--k does not apply to dpctgan: the search is plain NICE and "
                "draws one neighbour. The pool's own parameters live in its "
                "sidecar, next to the CSV. Drop --k."
            )
        if args.epsilon_split != 0.5 or args.composition != "sequential":
            raise SystemExit(
                "--epsilon-split and --composition are dp_nice's: dpctgan "
                "spends its whole budget when the pool is synthesised and has "
                "no per-query budget to divide. Drop them."
            )
        epsilon, cf_k = args.epsilon, artifacts.NO_VALUE
    else:
        # nice has neither a privacy budget nor a k. Accepting either would
        # produce a run whose label claims a guarantee the method never
        # provides, so refuse rather than silently ignore them.
        supplied = [
            flag for flag, value in (("--epsilon", args.epsilon), ("--k", args.k))
            if value is not None
        ]
        if supplied:
            raise SystemExit(
                f"--cf-method nice takes no privacy parameters, but "
                f"{' and '.join(supplied)} was given. Plain NICE has no budget "
                "and draws exactly one neighbour, so both record as '-'. Drop "
                "them, or use --cf-method dp_nice."
            )
        epsilon = cf_k = artifacts.NO_VALUE

    split_col = (
        args.epsilon_split if args.cf_method == "dp_nice" else artifacts.NO_VALUE
    )
    label = artifacts.combination_label(method_name, epsilon, cf_k, split_col)
    if args.skip_existing and not args.no_save:
        # The summary entry is written last, so both present = a finished run.
        done_cf = artifacts.cf_path(args.dataset, args.model, method_name, epsilon, cf_k,
                                    split_col, args.artifact_dir, args.tuning)
        done_summary = artifacts.cf_summary_path(args.dataset, args.model, args.seed,
                                                 args.artifact_dir, args.tuning)
        if done_cf.exists() and done_summary.exists():
            import json
            try:
                entry = json.loads(done_summary.read_text()).get(label)
            except json.JSONDecodeError:
                entry = None
            finished = entry is not None
            if finished and args.cf_method == "funcdpc":
                # A funcdpc run from before the mechanism fix (version 1) is
                # never reused, and never overwritten either (a rerun would
                # append its rows next to the old ones): stop, so a person
                # moves the old outputs to a backup first.
                from dpc.explainer import MECHANISM_VERSION
                if not isinstance(entry, dict) or entry.get("mechanism_version") != MECHANISM_VERSION:
                    raise SystemExit(
                        f"{label}: a finished run from DPC mechanism version "
                        f"{entry.get('mechanism_version') if isinstance(entry, dict) else '?'} "
                        f"(not {MECHANISM_VERSION}) is in {done_summary.parent.parent}; "
                        "move the old funcdpc outputs out before rerunning")
            if finished:
                print(f"skip (done) {label}")
                return 0

    # The public domain: every bound the private methods use, and the
    # projection their outputs pass through. Resolved once; its provenance
    # goes in the summary so a table can say which bounds the epsilon rests on.
    domain = public_domain_for(data)
    explainer, explain_kwargs = build_explainer(
        args, data, model, epsilon_selection, epsilon_cf, cf_k, domain
    )

    print(f"loaded    {data.summary()}")
    print(f"          model={args.model}  optimization={explainer.optimization}")
    print(f"          combination={label}  (k_neighbours={args.k_neighbours})")
    if args.cf_method == "dp_nice":
        privatised = "selection + feature values" if epsilon_cf else "selection only"
        print(
            f"          dp_nice: epsilon={epsilon} split={args.epsilon_split} "
            f"-> selection={epsilon_selection:g} "
            f"cf={'none' if epsilon_cf is None else format(epsilon_cf, 'g')}"
        )
        print(f"          k={cf_k}  composition={args.composition}  "
              f"privatised: {privatised}")
        print(f"          budget: {budget['describe']}")
        if args.max_queries is not None:
            cap = getattr(args, "mechanism_cap", None) or args.max_queries
            print(f"          after {cap} mechanism runs, queries are "
                  "answered from the cache at no further cost")
    # funcdpc: what the one-shot release looked like. Printed here and kept
    # for the summary; empty for the other methods rather than None-filled, so
    # a reader can tell "not recorded" from "not applicable".
    method_info: Dict[str, Any] = {}
    if args.cf_method == "funcdpc":
        from dpc.integration import describe
        method_info = describe(explainer)
        print(f"          funcdpc: epsilon={epsilon} spent once at fit; K={cf_k}  "
              f"trust_radius={method_info['trust_radius']:.4f} "
              f"({method_info['trust_radius_source']})")
        print(f"          reconstruction_mse={method_info['reconstruction_mse']:.4f}  "
              f"prototypes={method_info['n_prototypes']}")

    target_class = (
        "other" if args.target_class == "other" else [data.favourable_class]
    )
    indices = select_instances(
        data, model, args.instance_num, rng, args.only_unfavourable
    )
    print(f"sampled   {len(indices)} eval instances  target_class={target_class}")

    # Plain NICE copies values straight out of a training record, so its
    # answers are in the domain by construction and are left untouched. The
    # private methods are projected: dp_nice's Laplace step and funcdpc's
    # decoder both leave numerics off the integer grid.
    project = domain.project if args.cf_method in ("dp_nice", "funcdpc") else None
    if project is not None:
        n_int = int(sum(domain.integer[j] for j in data.num_feat))
        print(f"          projecting onto the public domain: clip {len(data.num_feat)} "
              f"numerics, round {n_int} integer-valued, snap {len(data.cat_feat)} categoricals")
        if not domain.all_declared():
            print(f"          ! bounds for {domain.describe()['observed_fallback']} are "
                  "observed, not declared -- not covered by the quoted epsilon")

    counterfactuals, results = generate(
        data, model, explainer, indices, target_class, args.k_neighbours, rng,
        explain_kwargs, project,
    )
    # Tag every results row with the combination it came from, so one table can
    # hold NICE alongside every DP variant. The seed is not among them: it is
    # already in the filename, and one file only ever holds one seed.
    results.insert(0, "cf_method", method_name)
    results.insert(1, "epsilon", epsilon)
    results.insert(2, "k", cf_k)
    # How the total budget divided: share to the exponential mechanism, the
    # rest to the Laplace / randomised-response step.
    results.insert(3, "epsilon_split", split_col)

    summary = summarise(results)

    print("\nsummary")
    for key, value in summary.items():
        print(f"  {key:22s} {value:.4f}" if isinstance(value, float) else f"  {key:22s} {value}")
    if summary["immutable_violations"]:
        print(
            f"  ! {summary['immutable_violations']} counterfactuals changed an immutable "
            "feature — NICE does not enforce the mask"
        )

    if not args.no_save:
        # cf_files/: one file per combination, replaced wholesale each run.
        cf_file = artifacts.cf_path(
            args.dataset, args.model, method_name, epsilon, cf_k, split_col,
            args.artifact_dir, args.tuning,
        )
        cf_file.parent.mkdir(parents=True, exist_ok=True)
        counterfactuals.to_csv(cf_file, index=False)
        # cf_provenance/: per query, what its answer was built from (see
        # record_provenance). A sibling of cf_files/, so the cf_files/*.csv
        # globs of the attack stages never pick it up.
        prov_rows = getattr(explainer, "provenance_rows", None)
        if prov_rows:
            prov_file = cf_file.parent.parent / "cf_provenance" / cf_file.name
            prov_file.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame.from_records(prov_rows)
            atomic_write_text(prov_file, frame.to_csv(index=False))
            print(f"provenance saved {prov_file}  ({len(frame)} rows)")
        dropped = len(results) - len(counterfactuals)
        print(
            f"\ncf        saved   {cf_file}  ({len(counterfactuals)} valid rows"
            + (f"; {dropped} instance(s) without a valid counterfactual, "
               "recorded in cf_results only)" if dropped else ")")
        )

        # cf_results/: one table per seed, accumulating over combinations.
        results_file = artifacts.cf_results_path(
            args.dataset, args.model, args.seed, args.artifact_dir, args.tuning
        )
        lock = results_lock(results_file)
        lock.__enter__()
        total = append_results(results, results_file)
        print(
            f"results   appended {results_file}  "
            f"(+{len(results)} rows, {total} total)"
        )

        summary_file = artifacts.cf_summary_path(
            args.dataset, args.model, args.seed, args.artifact_dir, args.tuning
        )
        merge_summary(
            summary_file,
            label,
            {
                "dataset": args.dataset,
                "model": args.model,
                "n_estimators": args.n_estimators,
                "tuning": args.tuning,
                "seed": args.seed,
                "cf_method": method_name,
                "epsilon": epsilon,
                "k": cf_k,
                # dp_nice: how the budget was set and what the run guarantees.
                **{k: v for k, v in budget.items()
                   if k not in ("epsilon_label", "epsilon_selection", "epsilon_cf",
                                "method_name", "describe")},
                **(run_guarantee(budget, explainer) if budget else {}),
                "epsilon_split": args.epsilon_split if args.cf_method == "dp_nice" else None,
                "epsilon_selection": epsilon_selection,
                "epsilon_cf": epsilon_cf,
                "composition": args.composition if args.cf_method == "dp_nice" else None,
                "max_queries": args.max_queries if args.cf_method == "dp_nice" else None,
                "mechanism_cap": getattr(args, "mechanism_cap", None),
                "prediction_radius_r": args.prediction_radius,
                "prediction_radius": getattr(explainer, "prediction_radius", None),
                "prediction_rate": (args.prediction_rate
                                    if args.prediction_radius is not None else None),
                "n_predicted": getattr(explainer, "n_predicted", None),
                "n_cache_fallback": getattr(explainer, "n_cache_fallback", None),
                # Mechanism runs; the remaining instances were answered from
                # the cache once --max-queries was spent.
                "queries_answered": getattr(explainer, "queries_answered", None),
                # How each query was answered: mechanism / prediction / cache
                # (after the cap) / cache_empty (no answer) / error; and the
                # query number at which the cap was reached (None: never).
                "answer_sources": getattr(explainer, "answer_sources", None),
                "budget_exhausted_at": getattr(explainer, "budget_exhausted_at", None),
                "epsilon_spent_total": getattr(explainer, "epsilon_spent", None),
                "allow_observed_bounds": (
                    args.allow_observed_bounds if args.cf_method == "dp_nice" else None
                ),
                "sample_seed": args.sample_seed if args.sample_seed is not None else args.seed,
                "instance_num": args.instance_num,
                "k_neighbours": args.k_neighbours,
                "target_class": args.target_class,
                "only_unfavourable": args.only_unfavourable,
                "optimization": explainer.optimization,
                "public_domain": domain.describe() if project is not None else None,
                **method_info,
                **summary,
            },
        )
        lock.__exit__(None, None, None)
        print(f"summary   saved   {summary_file}  (key {label!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

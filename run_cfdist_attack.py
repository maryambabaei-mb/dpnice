"""Counterfactual-distance membership inference (Pawelczyk, Lakkaraju & Neel, AISTATS 2023).

    python run_cfdist_attack.py --dataset compas --model NN --seed 0 --cf-method nice
    python run_cfdist_attack.py --dataset compas --model NN --seed 0 \
        --cf-method dp_nice --epsilon 1.0 --k 3 --epsilon-split 0.75 --n-candidates 500
    python run_cfdist_attack.py --dataset compas --model RF --seed 0 --cf-method funcdpc --epsilon 1.0

Supplementary evaluation, not a main result. The attack queries the explainer
with a candidate record r and scores membership by the counterfactual distance
HEOM(r, cf(r)), on the hypothesis of Pawelczyk et al. that the model sits
farther from its training points, so their recourse costs more. Two reasons it
is expected to be weak here, and why the main privacy evaluation is the
no-box ensemble MIA instead:

* its signal is the *model's* fit to its training data, which DP-NICE treats
  as public (assumption A2) and does not protect;
* NICE never returns the query record itself (it is in the wrong class), so
  the counterfactual distance carries little direct membership signal.

Protocol: ``--n-candidates`` members drawn uniformly from ``X_train`` and as
many non-members from ``X_test`` (seen by neither model nor explainer); one
query each. Reported: AUC and TPR at FPR 0.1% / 1% / 10% (Carlini et al.,
2022), coverage per group, and -- for dp_nice -- the budget the run spent.

A candidate with no counterfactual is scored as maximally far (``+inf``), the
direction the hypothesis assigns to members. Coverage per group is reported so
that choice can be checked, and AUC is also given over answered candidates only.

Every flag of generate_cf.py is accepted and means the same here (method,
epsilon, k, split, composition, query budget, tuning, artifact dir).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import generate_cf
from aia.roc import tpr_at_fpr
from dataloader import artifacts, public_domain_for
from eval_metric import metric_for_eval
from models import default_n_estimators, supports_n_estimators, tuned_params

REPO = Path(__file__).resolve().parent


def resolve_budgets(args):
    """Budget for this run, resolved exactly as generate_cf.main resolves it.

    With ``--epsilon-total T --max-queries Q`` the attack's whole run of 2m
    queries is held to T: at most Q of them run the mechanism and the rest are
    answered from the cache. Set Q = 2m to run the mechanism for every query.
    """
    if args.cf_method == "nice":
        if args.epsilon is not None or args.epsilon_total is not None:
            raise SystemExit("--cf-method nice takes no privacy budget")
        return {}, None, None, 1, "nice"
    if args.cf_method == "funcdpc":
        # DPC spends its whole budget once, at fit time; the release is loaded
        # (or fitted) exactly as generate_cf.py does, so both see one object.
        if args.epsilon is None:
            raise SystemExit("--cf-method funcdpc needs --epsilon (spent once, at fit time)")
        if args.k is None:
            from dpc.integration import DEFAULT_K
            args.k = DEFAULT_K
        return {}, None, None, args.k, "funcdpc"
    if args.cf_method != "dp_nice":
        raise SystemExit("run_cfdist_attack.py supports --cf-method nice, dp_nice or funcdpc")
    budget = generate_cf.resolve_dp_nice_budget(args)
    return (budget, budget["epsilon_selection"], budget["epsilon_cf"], args.k,
            budget["method_name"])


def dpc_describe(explainer) -> dict:
    from dpc.integration import describe
    return describe(explainer)


def run_label(args, budget, method_name, cf_k) -> str:
    """The run's label, exactly as generate_cf.py names the same run."""
    if args.cf_method == "dp_nice":
        return artifacts.combination_label(method_name, budget["epsilon_label"], cf_k,
                                           args.epsilon_split)
    if args.cf_method == "funcdpc":
        return artifacts.combination_label(method_name, args.epsilon, cf_k, artifacts.NO_VALUE)
    return artifacts.combination_label(method_name, artifacts.NO_VALUE, artifacts.NO_VALUE,
                                       artifacts.NO_VALUE)


def main(argv=None) -> int:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--n-candidates", type=int, default=500,
                     help="members and non-members each")
    own.add_argument("--out-dir", type=Path, default=REPO / "mia_results")
    own.add_argument("--skip-existing", action="store_true",
                     help="do nothing if this configuration's result file exists")
    mine, rest = own.parse_known_args(argv)
    args = generate_cf.parse_args(rest)

    if supports_n_estimators(args.model):
        tuned = tuned_params(args.dataset, args.model, args.tuning)
        args.n_estimators = (args.n_estimators or tuned.get("n_estimators")
                             or default_n_estimators(args.model))

    data = artifacts.load_dataset_artifact(args.dataset, args.seed, args.artifact_dir)
    model = artifacts.load_model_artifact(
        args.dataset, args.model, args.seed, args.artifact_dir, args.n_estimators, args.tuning)
    budget, eps_sel, eps_cf, cf_k, method_name = resolve_budgets(args)
    label = run_label(args, budget, method_name, cf_k)
    if mine.skip_existing:
        done = (mine.out_dir / args.dataset / args.model / f"seed_{args.seed}"
                / f"cfdist_{label}.json")
        stale = False
        if done.exists() and done.stat().st_size > 0 and args.cf_method == "funcdpc":
            # A result from before the DPC fix (version 1) is recomputed, not reused.
            from dpc.explainer import MECHANISM_VERSION
            try:
                old = json.loads(done.read_text())
            except json.JSONDecodeError:
                old = {}
            stale = (old.get("dpc") or {}).get("mechanism_version") != MECHANISM_VERSION
            if stale:
                raise SystemExit(f"{done}: a result from before DPC mechanism version "
                                 f"{MECHANISM_VERSION}; move the old funcdpc outputs out "
                                 "before rerunning (it is not overwritten)")
        if done.exists() and done.stat().st_size > 0 and not stale:
            print(f"skip (done) {done}")
            return 0
    domain = public_domain_for(data, warn=False)
    explainer, kwargs = generate_cf.build_explainer(
        args, data, model, eps_sel, eps_cf, cf_k, domain)
    project = domain.project if args.cf_method in ("dp_nice", "funcdpc") else None
    metric = metric_for_eval(explainer)

    rng = np.random.default_rng(args.seed)
    m = int(min(mine.n_candidates, len(data.X_train), len(data.X_test)))
    members = data.X_train[rng.choice(len(data.X_train), m, replace=False)]
    non_members = data.X_test[rng.choice(len(data.X_test), m, replace=False)]

    # Queries go out in a random order, members and non-members mixed. Under a
    # query budget Q < 2m the first Q run the mechanism and the rest are
    # answered from the cache; querying all members first would hand the
    # mechanism to members and the cache to non-members, and the AUC would
    # measure that split instead of membership.
    candidates = np.vstack([members, non_members])
    y = np.r_[np.ones(m), np.zeros(m)]
    order = rng.permutation(2 * m)
    scores = np.full(2 * m, np.inf)         # larger counterfactual distance -> member
    source = np.empty(2 * m, dtype=object)
    start = time.perf_counter()
    for i in order:
        r = candidates[i][None, :].astype(np.float64)
        cf = generate_cf.explain_one(explainer, r, "other", kwargs, project)
        source[i] = getattr(explainer, "last_answer_source", "mechanism")
        if cf is not None:
            scores[i] = float(metric.measure(r, cf)[0])
    elapsed = time.perf_counter() - start
    d_mem, d_non = scores[:m], scores[m:]
    answered = np.isfinite(scores)
    metrics = tpr_at_fpr(y, scores)
    metrics_answered = tpr_at_fpr(y[answered], scores[answered])

    result = {
        "attack": "cf_distance (Pawelczyk et al. 2023)",
        "dataset": args.dataset, "model": args.model, "seed": args.seed,
        "tuning": args.tuning, "combination": label,
        "epsilon_selection": eps_sel, "epsilon_cf": eps_cf, "k": cf_k,
        **({"epsilon": args.epsilon, "dpc": dpc_describe(explainer)}
           if args.cf_method == "funcdpc" else {}),
        "composition": args.composition if args.cf_method == "dp_nice" else None,
        "max_queries": args.max_queries if args.cf_method == "dp_nice" else None,
        "n_members": m, "n_non_members": m,
        # Share answered by the mechanism (vs the cache), per group: should
        # match, since the query order is random.
        "mechanism_share_members": float(np.mean(source[:m] == "mechanism")),
        "mechanism_share_non_members": float(np.mean(source[m:] == "mechanism")),
        "coverage_members": float(np.isfinite(d_mem).mean()),
        "coverage_non_members": float(np.isfinite(d_non).mean()),
        "mean_distance_members": float(d_mem[np.isfinite(d_mem)].mean()) if np.isfinite(d_mem).any() else None,
        "mean_distance_non_members": float(d_non[np.isfinite(d_non)].mean()) if np.isfinite(d_non).any() else None,
        **metrics,
        "answered_only": metrics_answered,
        # The attack is a run of 2m queries; this is what that run guarantees.
        "queries": 2 * m,
        **{k: v for k, v in budget.items()
           if k not in ("epsilon_label", "epsilon_selection", "epsilon_cf",
                        "method_name", "describe")},
        **(generate_cf.run_guarantee(budget, explainer) if budget else {}),
        "seconds": elapsed,
    }

    print(f"cf-distance MIA  {args.dataset}/{args.model} seed={args.seed}  {label}")
    print(f"  members={m} non-members={m}  coverage {result['coverage_members']:.2f} / "
          f"{result['coverage_non_members']:.2f}")
    print(f"  AUC={metrics['auc']:.3f}  " + "  ".join(
        f"{k}={v:.3f}" for k, v in metrics.items() if k.startswith("tpr@")))
    print(f"  answered only: AUC={metrics_answered['auc']:.3f}")

    if not args.no_save:
        out = (mine.out_dir / args.dataset / args.model / f"seed_{args.seed}"
               / f"cfdist_{label}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, default=float))
        print(f"saved    {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

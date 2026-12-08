"""Linear reconstruction attack (Annamalai et al., USENIX Sec '24) on counterfactuals.

    python run_recon.py --dataset adult --sensitive sex
    python run_recon.py --dataset adult --sensitive sex --cf-method dp_nice --epsilon 1 --k 5

This is the paper's privacy game (Sec. 4.1) with the synthetic-data generator
replaced by the explainer. Where the paper is silent, it follows the authors'
code (priv_game/gen_raw_data.py). One game runs as follows:

  1. Sample D: ``--n-records`` rows of the training split, n = 1000 in the
     paper. D is drawn afresh every game, as the code does with --randomize.
  2. Pick a target u uniformly among the records whose quasi-identifiers are
     unique in D. If no record is unique, resample D, as the code does.
  3. Draw u's secret uniformly from {0, 1}, independently of its real value,
     giving D'. A correct guess is then a coin flip unless the release leaks.
  4. Fit the explainer on D' and send it ``--n-queries`` eval rows. The
     counterfactuals it returns form S. This step replaces S ~ SDG(D', m).
  5. The attacker gets X, the quasi-identifiers of D, plus x_u and S. It runs
     Adv_recon, Adv_dcr and Adv_infer (:mod:`aia.recon`).

How this differs from the paper, by necessity:
  * Quasi-identifiers, ``--qi``: ``categorical`` (the default) uses only the
    categorical features other than the secret, with numeric features left out
    entirely. ``all`` uses every other feature, cutting numeric ones into
    ``--bins`` quantile bins of D. That is closer to the paper: its ACS data is
    all discrete, with AGEP binned into decades by the authors. ``all`` results
    carry ``_qiall_bins<B>`` in every filename, part files included, so the two
    settings never mix.
  * The secret must be binary, as in the paper (Sec. 3).
  * S is a set of counterfactuals, so m = |S| is about ``--n-queries``. The
    paper's main results use m = 10^6 synthetic rows.
  * The classifier is not retrained on D'. It stays the saved one, so only the
    explainer's candidate pool sees D', the same convention as run_aia.py.
    The paper retrains the generator every game.

``nice``, ``dp_nice`` and ``funcdpc`` are supported. ``funcdpc`` (DPC) is
refitted on D' in every game -- its release is a function of the data it is
fitted on, exactly like the other two -- with the whole budget (``--epsilon``)
spent once per game; ``--epsilon inf`` is the non-private reference.
``dpctgan`` would need one synthetic pool per game and is not supported.

Output goes to ``aia_results/<dataset>/<model>[/<tuning>]/seed_<seed>/`` as
``recon_<sensitive>_<combination>_seed<seed>.{json,csv}``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from aia import ProjectedExplainer
from aia.recon import (
    conditional_queries, dcr_attack, fit_grid, infer_attack, recon_guess,
    secret_bits, solve_reconstruction,
)
from dataloader import artifacts, list_datasets, public_domain_for
from dataloader.loader import LoadedDataset
from models import (
    MODEL_NAMES, UNTUNED, all_tuning_names, default_n_estimators,
    supports_n_estimators, tuned_params,
)

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "aia_results"

#: Draws of D allowed per game before giving up on finding a unique target.
MAX_RESAMPLES = 100


# =========================================================================
def resolve_budget(args) -> Dict[str, Any]:
    """dp_nice's budget, resolved by generate_cf exactly as the main runs are.

    Per-query (``--epsilon``), total (``--epsilon-total --max-queries``) or
    predictive (plus ``--prediction-radius``): the per-run epsilon, the cap H
    (``args.mechanism_cap``), the split and the method name all come from
    :func:`generate_cf.resolve_dp_nice_budget`, so a game's release is the
    same mechanism, at the same per-run budget, as the run it is compared to.
    """
    import generate_cf
    if args.epsilon_total is not None and args.max_queries is None:
        args.max_queries = args.n_queries     # one release of n_queries answers per game
    return generate_cf.resolve_dp_nice_budget(args)


def fit_explainer(args, data: LoadedDataset, X: np.ndarray, y: np.ndarray,
                  model, optimization: str, domain, seed: int,
                  budget: Optional[Dict[str, Any]] = None):
    """The explainer on D', built with the same arguments as run_aia.build_explainer.

    Built afresh every game, so the budget manager's counter and cache start
    empty: each game is one release of up to ``--n-queries`` answers about
    one dataset D', which is what the run guarantee bounds.
    """
    if args.cf_method == "funcdpc":
        from dpc.integration import build_explainer as build_dpc
        explainer = build_dpc(model.predict_proba, X, y, data.cat_feat, data.num_feat,
                              epsilon=args.epsilon, K=args.k, seed=seed,
                              public_domain=domain)
        return ProjectedExplainer(explainer, domain), {}

    if args.cf_method == "nice":
        import nice
        return nice.NICE(
            predict_fn=model.predict_proba, X_train=X.copy(),
            cat_feat=data.cat_feat, num_feat=data.num_feat, y_train=y.copy(),
            optimization=optimization, justified_cf=True,
        ), {}

    import dpnice
    radius = args.prediction_radius
    explainer = dpnice.NICE(
        predict_fn=model.predict_proba, X_train=X.copy(),
        cat_feat=data.cat_feat, num_feat=data.num_feat, y_train=y.copy(),
        optimization=optimization, justified_cf=True,
        random_state=seed, public_domain=domain,
        # Total / predictive manager: at most H mechanism runs, H from
        # resolve_budget; tau = r * d, as generate_cf.build_explainer sets it.
        max_queries=getattr(args, "mechanism_cap", None),
        prediction_radius=None if radius is None else radius * X.shape[1],
    )
    explainer._require_public_bounds()
    kwargs = dict(
        epsilon=float(budget["epsilon_selection"]),
        k=int(args.k),
        composition=args.composition,
        epsilon_cf=budget["epsilon_cf"],
    )
    # Every answer, from the mechanism, prediction or the cache, is projected.
    return ProjectedExplainer(explainer, domain), kwargs


def qi_bins(args) -> Optional[int]:
    """Bins for numeric quasi-identifiers, or None when there are none."""
    return args.bins if args.qi == "all" else None


def qi_tag(args) -> str:
    """The part of a result's filename that names the quasi-identifier set.

    It is empty for ``--qi categorical``, so those files keep the names the
    first runs used. ``--qi all`` files carry ``_qiall_bins<B>``, so the two
    settings can never overwrite or be merged with each other.
    """
    return "" if args.qi == "categorical" else f"_qiall_bins{args.bins}"


def single_thread(model) -> None:
    """Run the classifier on one thread; its predictions do not change.

    The saved forests are pickled with ``n_jobs=-1``. NICE calls predict_proba
    thousands of times on one or a few rows, and spreading each call over every
    core the node reports costs far more than the trees themselves. Measured
    locally on 14 cores: 14 ms vs 3.5 ms per one-row call. On a cluster node
    the gap is larger.
    """
    for _, step in getattr(model, "steps", [(None, model)]):
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1


def unique_rows(Q: np.ndarray) -> np.ndarray:
    """Indices of rows of ``Q`` that occur exactly once.

    This is the code's ``drop_duplicates(keep=False)``.
    """
    _, inverse, counts = np.unique(Q, axis=0, return_inverse=True, return_counts=True)
    return np.flatnonzero(counts[inverse.ravel()] == 1)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC, with ties counted as half. NaN if one class is absent."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


# =========================================================================
def play_game(args, data, model, optimization, domain, sensitive, qi,
              secret_domain, game: int,
              budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    seed = args.seed * 100_003 + game
    rng = np.random.default_rng(seed)

    # 1-2. D, and a target with unique quasi-identifiers in it
    n_total = len(data.y_train)
    n = n_total if args.n_records <= 0 else min(args.n_records, n_total)
    # The grid is fitted on D's quasi-identifiers, which the attacker knows, and
    # uniqueness is judged on the attacker's view of them: binned values when
    # numeric features are in. The secret is not a quasi-identifier, so the
    # grid is the same for D and D'.
    for draw in range(MAX_RESAMPLES):
        d_idx = rng.choice(n_total, size=n, replace=False)
        grid = fit_grid(data.X_train[d_idx], qi, data.cat_feat, qi_bins(args))
        eligible = unique_rows(grid.discretise(data.X_train[d_idx]))
        if len(eligible):
            break
    else:
        raise SystemExit(
            f"{MAX_RESAMPLES} draws of D ({n} rows) had no record with a unique "
            f"combination of {[data.feature_names[i] for i in qi]}; the game "
            "needs one")
    X = data.X_train[d_idx].copy()
    y = data.y_train[d_idx].copy()
    u = int(rng.choice(eligible))
    original_bit = int(secret_bits(X[u:u + 1, sensitive], secret_domain)[0])

    # 3. D': u's secret uniform on {0, 1}
    truth = int(rng.integers(2))
    X[u, sensitive] = secret_domain[truth]

    # 4. release S
    explainer, kwargs = fit_explainer(args, data, X, y, model, optimization,
                                      domain, seed, budget)
    try:
        in_pool = bool(explainer.data.candidates_mask[u])
    except AttributeError:
        in_pool = None
    q_idx = rng.choice(len(data.y_eval), size=min(args.n_queries, len(data.y_eval)),
                       replace=False)
    cfs, failed, first_error = [], 0, None
    sources: Dict[str, int] = {}             # dp_nice: how each query was answered
    exhausted_at = None                      # query number at which H was reached
    t0 = time.time()
    for n_q, i in enumerate(q_idx, start=1):
        if hasattr(explainer, "last_answer_source"):
            explainer.explainer.last_answer_source = None
        try:
            cf = explainer.explain(data.X_eval[i:i + 1].copy(), target_class="other",
                                   **kwargs)
        except Exception as exc:  # recorded, so a broken explainer is visible
            cf = None
            first_error = first_error or f"{type(exc).__name__}: {exc}"
        if args.cf_method == "dp_nice":
            src = explainer.last_answer_source or "error"
            sources[src] = sources.get(src, 0) + 1
            if exhausted_at is None and explainer.budget_exhausted:
                exhausted_at = n_q
        if cf is None or len(cf) == 0:
            failed += 1
            continue
        cfs.append(np.asarray(cf, dtype=float).reshape(-1, X.shape[1]))
    t_release = time.time() - t0
    if not cfs:
        raise SystemExit(f"game {game}: the explainer returned no counterfactual "
                         f"({failed} failures; first error: {first_error})")
    S = np.vstack(cfs)

    # 5. the attacks see X[:, qi], x_u and S only
    Xg, Sg = grid.encode(X), grid.encode(S)
    S_bits = secret_bits(S[:, sensitive], secret_domain)

    t0 = time.time()
    A, r, n_sets = conditional_queries(Xg, Sg, S_bits, grid, args.order, args.scale)
    t_hat, solved = solve_reconstruction(A, r, rng)
    t_lp = time.time() - t0
    rec = recon_guess(t_hat[u])

    # The baselines see the same attacker's view: quasi-identifiers as the grid
    # records them (raw codes, or bin indices for binned numeric columns), plus
    # the secret column for Adv_dcr.
    Xd, Sd = grid.discretise(X), grid.discretise(S)
    dcr, dcr_score = dcr_attack(
        np.append(Xd[u], X[u, sensitive]),
        np.column_stack([Sd, S[:, sensitive]]), len(qi), secret_domain)
    inf, inf_score = infer_attack(Sd, S_bits, Xd[u], seed)

    # Context only, not leakage: reconstruction accuracy on D's other records
    # against their real secrets, which base rates and correlations inflate.
    others = np.arange(n) != u
    real = secret_bits(X[others, sensitive], secret_domain)
    all_acc = float(np.mean((t_hat[others] >= 0.5).astype(int) == real))

    return {
        "game": game, "d_draws": draw + 1, "target_train_index": int(d_idx[u]),
        "original_bit": original_bit, "truth": truth,
        "target_in_candidate_pool": in_pool,
        "n_records": n, "n_eligible_targets": int(len(eligible)),
        "n_queries": int(len(q_idx)), "m_counterfactuals": int(len(S)),
        "n_failed": failed, "first_error": first_error,
        "n_secret_out_of_domain": int((S_bits < 0).sum()),
        "n_lp_queries": int(A.shape[0]), "n_attribute_sets": n_sets,
        "lp_solved": solved,
        "lp_l1_error": float(np.abs(A @ t_hat - r).sum()),
        "t_u": float(t_hat[u]),
        "recon_guess": rec, "recon_hit": rec == truth,
        "dcr_guess": dcr, "dcr_score": dcr_score, "dcr_hit": dcr == truth,
        "infer_guess": inf, "infer_score": inf_score, "infer_hit": inf == truth,
        "recon_accuracy_other_records": all_acc,
        "seconds_release": t_release, "seconds_lp": t_lp,
        # Budget manager (dp_nice): answers by route, mechanism runs, and the
        # query at which the cap H was reached (None if it never was).
        **({f"n_{s}": sources.get(s, 0)
            for s in ("mechanism", "prediction", "cache", "cache_empty", "error")}
           if args.cf_method == "dp_nice" else {}),
        **({"mechanism_runs": int(explainer.queries_answered),
            "mechanism_cap": getattr(args, "mechanism_cap", None),
            "budget_exhausted_at": exhausted_at}
           if args.cf_method == "dp_nice" else {}),
    }


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    df = pd.DataFrame(rows)
    labels = df.truth.to_numpy()
    out: Dict[str, Any] = {"n_games": len(df), "random_accuracy": 0.5}
    for name, score in (("recon", "t_u"), ("dcr", "dcr_score"),
                        ("infer", "infer_score")):
        acc = float(df[f"{name}_hit"].mean())
        out[f"{name}_accuracy"] = acc
        # Standard deviation of the mean, as the paper's "mean +/- s.d."
        out[f"{name}_accuracy_se"] = float(np.sqrt(acc * (1 - acc) / len(df)))
        out[f"{name}_auc"] = roc_auc(df[score].to_numpy(), labels)
    out["max_accuracy"] = max(out["recon_accuracy"], out["dcr_accuracy"],
                              out["infer_accuracy"])
    out["lp_solved_share"] = float(df.lp_solved.mean())
    out["mean_m_counterfactuals"] = float(df.m_counterfactuals.mean())
    out["mean_lp_queries"] = float(df.n_lp_queries.mean())
    out["recon_accuracy_other_records"] = float(df.recon_accuracy_other_records.mean())
    if "n_mechanism" in df:
        # Budget manager, as shares of the queries sent per game (mean over games).
        q = df.n_queries.astype(float)
        for s in ("mechanism", "prediction", "cache", "cache_empty", "error"):
            out[f"share_{s}"] = float((df[f"n_{s}"] / q).mean())
        exhausted = df.budget_exhausted_at.dropna()
        out["share_games_budget_exhausted"] = float(len(exhausted) / len(df))
        out["mean_budget_exhausted_at"] = (float(exhausted.mean()) if len(exhausted)
                                           else None)
    if df.target_in_candidate_pool.notna().any():
        in_pool = df.target_in_candidate_pool == True  # noqa: E712
        out["share_target_in_candidate_pool"] = float(in_pool.mean())
        out["recon_accuracy_target_in_pool"] = (
            float(df[in_pool].recon_hit.mean()) if in_pool.any() else None)
    return out


# =========================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default="adult", choices=list_datasets())
    p.add_argument("--model", default="RF", choices=list(MODEL_NAMES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tuning", default=UNTUNED, choices=all_tuning_names())
    p.add_argument("--n-estimators", type=int, default=None)
    p.add_argument("--sensitive", required=True,
                   help="the secret attribute; must be categorical and binary")
    p.add_argument("--cf-method", default="nice", choices=("nice", "dp_nice", "funcdpc"))
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--epsilon-split", type=float, default=0.5)
    p.add_argument("--composition", default="sequential",
                   choices=("sequential", "parallel"))
    # Budget managers, as in generate_cf.py. --epsilon is the per-query manager;
    # --epsilon-total selects the total manager, and --prediction-radius with
    # it the predictive one. The cap applies per game (one release of D').
    p.add_argument("--epsilon-total", type=float, default=None,
                   help="whole-release budget per game (total / predictive manager)")
    p.add_argument("--max-queries", type=int, default=None,
                   help="Q the total is planned over; default --n-queries")
    p.add_argument("--accounting", default="basic", choices=("basic", "zcdp"))
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--prediction-radius", type=float, default=None,
                   help="predictive manager: radius r (tau = r * d)")
    p.add_argument("--prediction-rate", type=float, default=0.5,
                   help="predictive manager: planned share PR answered by prediction")
    p.add_argument("--n-games", type=int, default=500,
                   help="games played, one target each (paper: 500)")
    p.add_argument("--n-records", type=int, default=1000,
                   help="|D| per game (paper: 1000); 0 = the whole training split")
    p.add_argument("--n-queries", type=int, default=1000,
                   help="eval rows sent per game; their counterfactuals form S")
    p.add_argument("--order", type=int, default=3,
                   help="marginal order including the secret (paper: 3)")
    p.add_argument("--qi", default="categorical", choices=("categorical", "all"),
                   help="quasi-identifiers: 'categorical' = categorical features "
                        "other than the secret; 'all' = every other feature, "
                        "numeric ones cut into --bins quantile bins (the paper's "
                        "setting). Results are filed apart: see qi_tag")
    p.add_argument("--bins", type=int, default=10,
                   help="with --qi all: quantile bins per numeric feature; a "
                        "feature with this many distinct values or fewer stays exact")
    p.add_argument("--scale", default="cond", choices=("cond", "normal"),
                   help="how S's answers are scaled: 'cond' is Adv_recon's "
                        "conditional queries, 'normal' is n/m (code's ablation)")
    p.add_argument("--game-start", type=int, default=0,
                   help="first game index; games are seeded by index, so slices "
                        "run separately add up to the same 500 games")
    p.add_argument("--part", action="store_true",
                   help="save this slice's rows under recon_parts/ for --merge")
    p.add_argument("--merge", action="store_true",
                   help="play nothing: merge the saved slices into the final result")
    p.add_argument("--artifact-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)
    if args.cf_method == "dp_nice" and (
            (args.epsilon is None and args.epsilon_total is None) or args.k is None):
        p.error("--cf-method dp_nice needs --k and a budget: --epsilon (per query) "
                "or --epsilon-total (total / predictive manager)")
    if args.cf_method == "funcdpc":
        if args.epsilon is None or args.epsilon <= 0:
            p.error("--cf-method funcdpc needs --epsilon > 0 (inf = non-private reference)")
        if args.epsilon_total is not None or args.prediction_radius is not None:
            p.error("--epsilon-total / --prediction-radius are dp_nice's budget managers")
        if args.k is None:
            from dpc.integration import DEFAULT_K
            args.k = DEFAULT_K
    if args.cf_method == "nice" and (args.epsilon is not None
                                     or args.epsilon_total is not None
                                     or args.prediction_radius is not None):
        p.error("--cf-method nice takes no privacy budget")
    if not 0.0 < args.epsilon_split <= 1.0:
        p.error("--epsilon-split must be in (0, 1]")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    args.artifact_dir = artifacts.resolve_artifact_dir(
        args.artifact_dir or DEFAULT_ARTIFACT_DIR, args.seed)
    data: LoadedDataset = artifacts.load_dataset_artifact(
        args.dataset, args.seed, args.artifact_dir)
    if args.sensitive not in data.feature_names:
        raise SystemExit(f"unknown feature {args.sensitive!r}; this dataset has "
                         f"{data.feature_names}")
    sensitive = data.index_of(args.sensitive)
    if sensitive not in data.cat_feat:
        raise SystemExit(f"{args.sensitive} is numeric; the attack needs a "
                         "categorical secret")
    secret_domain = np.unique(data.X_train[:, sensitive])
    if len(secret_domain) != 2:
        raise SystemExit(f"{args.sensitive} takes {len(secret_domain)} values; the "
                         "paper's attack needs a binary secret")
    qi = ([i for i in data.cat_feat if i != sensitive] if args.qi == "categorical"
          else [i for i in range(data.n_features) if i != sensitive])
    if len(qi) < args.order - 1:
        raise SystemExit(
            f"{args.dataset} has {len(qi)} categorical quasi-identifier(s) besides "
            f"{args.sensitive}; order-{args.order} marginals need {args.order - 1}")

    if supports_n_estimators(args.model):
        tuned = tuned_params(args.dataset, args.model, args.tuning)
        n_estimators = (args.n_estimators or tuned.get("n_estimators")
                        or default_n_estimators(args.model))
    else:
        n_estimators = None
    model = artifacts.load_model_artifact(
        args.dataset, args.model, args.seed, args.artifact_dir, n_estimators, args.tuning)
    single_thread(model)
    saved = artifacts.load_explainer_artifact(
        args.dataset, args.model, args.seed, args.artifact_dir, n_estimators, args.tuning)
    optimization = saved.optimization
    del saved
    domain = (public_domain_for(data) if args.cf_method in ("dp_nice", "funcdpc")
              else None)

    private = args.cf_method == "dp_nice"
    budget = resolve_budget(args) if private else None
    # Same naming as generate_cf: dp_nice (per query), dp_nice_q<Q>[_zcdp]
    # (total), dp_nice_pred<r>_q<Q>[_zcdp][_pr<PR>] (predictive), and
    # funcdpc_epsilon_<e>_k_<K>.
    if args.cf_method == "funcdpc":
        label = artifacts.combination_label("funcdpc", args.epsilon, args.k,
                                            artifacts.NO_VALUE)
    else:
        label = artifacts.combination_label(
            budget["method_name"] if private else args.cf_method,
            budget["epsilon_label"] if private else artifacts.NO_VALUE,
            args.k if private else artifacts.NO_VALUE,
            args.epsilon_split if private else artifacts.NO_VALUE,
        )
    print(f"loaded    {data.summary()}")
    print(f"          model={args.model} target={label} secret={args.sensitive} "
          f"(0={secret_domain[0]:g}, 1={secret_domain[1]:g})")
    if args.qi == "categorical":
        print(f"          categorical quasi-identifiers: "
              f"{[data.feature_names[i] for i in qi]} (numeric features unused)")
    else:
        print(f"          quasi-identifiers: all {len(qi)} other features; numeric "
              f"ones binned into <= {args.bins} quantile bins: "
              f"{[data.feature_names[i] for i in qi if i not in data.cat_feat]}")
    if budget:
        print(f"          budget: {budget['describe']}")
    print(f"          games={args.n_games} |D|={args.n_records or 'all'} "
          f"queries={args.n_queries} order={args.order} scale={args.scale}")

    out_dir = (args.out_dir or DEFAULT_OUT_DIR) / args.dataset / args.model
    if args.tuning != UNTUNED:
        out_dir = out_dir / args.tuning
    out_dir = out_dir / f"seed_{args.seed}"
    stem = f"recon_{args.sensitive}_{label}_{args.scale}{qi_tag(args)}_seed{args.seed}"
    parts_dir = out_dir / "recon_parts"

    if args.merge:
        parts = sorted(parts_dir.glob(f"{stem}_games*.csv"))
        if not parts:
            raise SystemExit(f"no slices matching {parts_dir / stem}_games*.csv")
        df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
        dup = df.game.duplicated()
        if dup.any():
            raise SystemExit(f"games played twice across slices: "
                             f"{sorted(df.game[dup].unique())[:10]}")
        missing = sorted(set(range(args.n_games)) - set(df.game))
        if missing:
            raise SystemExit(f"{len(missing)} of games 0..{args.n_games - 1} missing, "
                             f"e.g. {missing[:10]}; rerun those slices first")
        df = df[df.game < args.n_games].sort_values("game")
        rows = df.to_dict("records")
        print(f"merged    {len(parts)} slices, {len(rows)} games")
    else:
        games = range(args.game_start, args.game_start + args.n_games)
        rows = []
        for g in games:
            row = play_game(args, data, model, optimization, domain, sensitive, qi,
                            secret_domain, g, budget)
            rows.append(row)
            acc = np.mean([r["recon_hit"] for r in rows])
            print(f"  game {g:4d}  m={row['m_counterfactuals']:4d}  "
                  f"release {row['seconds_release']:5.0f}s  "
                  f"LP {row['n_lp_queries']:5d} q {row['seconds_lp']:5.1f}s  "
                  f"t_u={row['t_u']:.2f} truth={row['truth']}  "
                  f"recon/dcr/infer {int(row['recon_hit'])}{int(row['dcr_hit'])}"
                  f"{int(row['infer_hit'])}  recon acc {acc:.3f}"
                  + (f"  [{row['n_failed']} failed: {row['first_error']}]"
                     if row["first_error"] else ""),
                  flush=True)
        if args.part and not args.no_save:
            parts_dir.mkdir(parents=True, exist_ok=True)
            path = parts_dir / f"{stem}_games{games.start:04d}-{games.stop - 1:04d}.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"\nsaved     {path}  (slice; run --merge when all are done)")
            return 0

    summary = summarise(rows)
    print("\nresults")
    for key, value in summary.items():
        print(f"  {key:32s} {value:.4f}" if isinstance(value, float)
              else f"  {key:32s} {value}")

    if args.no_save:
        print("\n--no-save: nothing written")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(vars(args))
    report.update(combination=label,
                  budget=({k: v for k, v in budget.items() if k != "describe"}
                          if budget else None),
                  mechanism_cap=getattr(args, "mechanism_cap", None),
                  secret_domain=[float(v) for v in secret_domain],
                  quasi_identifiers=[data.feature_names[i] for i in qi],
                  numeric_quasi_identifiers_binned=[
                      data.feature_names[i] for i in qi if i not in data.cat_feat],
                  optimization=optimization, summary=summary)
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nsaved     {out_dir / (stem + '.csv')}")
    print(f"saved     {out_dir / (stem + '.json')}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

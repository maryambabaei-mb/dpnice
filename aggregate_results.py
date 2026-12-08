"""Aggregate every result over seeds: full tables and privacy-utility Pareto fronts.

    python aggregate_results.py                       # read everything, write results_aggregate/
    python aggregate_results.py --from-csv results_aggregate/all_results.csv   # redraw only
    python aggregate_results.py --all-configs         # tables/fronts for every configuration

By default the tables and Pareto fronts show the paper's configurations only:
NICE, and DP-NICE with k = 1, where the total and predictive managers use zCDP
accounting (basic accounting is left out). all_results.csv always keeps every
configuration.

Reads
-----
* counterfactual utility / disclosure metrics and both membership attacks,
  through ``collect_results.collect`` (unchanged): artifacts_tasks/seed_*/...
  cf_summary files, mia_results/.../ensemble_*.json and cfdist_*.json. Every
  metric is the mean over seeds, +- the population std over seeds.
* the reconstruction attribute-inference attack (Annamalai et al. 2024,
  run_recon.py), both campaigns, from aia_results/<ds>/<model>/seed_*/:
      recon_<secret>_<label>_cond_seed<s>.json               -> aia_cat_*  (categorical QIs)
      recon_<secret>_<label>_cond_qiall_bins<B>_seed<s>.json -> aia_all_*  (all QIs, numeric binned)
  500 games per seed. With one seed the +- is the standard error over games;
  with several, values are means over seeds and +- the std over seeds
  (aia_*_n_seeds); every table caption says which. v1: one seed, for NICE and
  per-query DP-NICE (k = 1, 3,
  split 0.75), and are blank everywhere else.

Writes (under --out, default results_aggregate/; nothing else is touched)
------
all_results.csv                     one row per (dataset, model, configuration)
tables/<ds>_<model>.{tex,md,csv}    ONE full table per dataset/model: every
                                    configuration (NICE, per-query, total,
                                    predictive; every eps, k, split), every metric
pareto/<set>/<mode>/<ds>_<model>_<family>.{png,pdf}
                                    grid: rows = utility metrics, columns =
                                    the family's privacy metrics, one Pareto
                                    front per panel. <family>:
                                      disclosure  d_min, M_0, M_1
                                      mia         ensemble MIA AUC / TPR@1%FPR,
                                                  cf-distance MIA AUC / TPR@1%FPR
                                      aia         recon, DCR, infer accuracy for
                                                  categorical and all QIs
                                    Every metric of a family keeps its panel;
                                    one with no DP-NICE result says "not run".
pareto/<set>/<mode>/<ds>_<model>_<family>_fronts.csv
                                    the configurations on each panel's front
pareto/README.md                    what is where

  <set>   k1    NICE + DP-NICE runs with k = 1
          allk  NICE + DP-NICE runs at every k (--all-configs only)
  <mode>  per_query    DP-NICE with a per-explanation budget
          total        whole-run budget, zCDP (and basic with --all-configs)
          predictive   whole-run budget with the predictive cache, zCDP
                       (and basic with --all-configs)

A Pareto front is the set of DP-NICE configurations that no other DP-NICE
configuration in the same panel beats on both axes. NICE, the non-private
baseline, is drawn as a red star for reference and is not part of the front.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent

#: metric -> (LaTeX header, plain label, higher is better, format)
METRICS: Dict[str, Tuple[str, str, bool, str]] = {
    "validity_pct":   (r"Valid.\ (\%)", "Validity %", True, "{:.1f}"),
    "coverage_pct":   (r"Cov.\ (\%)", "Coverage %", True, "{:.1f}"),
    "proximity":      (r"$d_{\mathrm{prox}}$", "d_prox", False, "{:.3f}"),
    "avg_dist_knn":   (r"$d_{\mathrm{plaus}}$", "d_plaus", False, "{:.3f}"),
    "sparsity":       (r"Spars.", "Sparsity", False, "{:.2f}"),
    "min_dist_train": (r"$d_{\min}$", "d_min", True, "{:.3f}"),
    "m0_pct":         (r"$M_0$ (\%)", "M_0 %", True, "{:.1f}"),
    "m1_pct":         (r"$M_1$ (\%)", "M_1 %", False, "{:.1f}"),
    "ens_auc":        (r"Ens.\ MIA AUC", "Ensemble MIA AUC", False, "{:.3f}"),
    "ens_tpr01":      (r"Ens.\ MIA TPR@1\%", "Ensemble MIA TPR@1%FPR", False, "{:.3f}"),
    "cfd_auc":        (r"cf-dist.\ MIA AUC", "cf-distance MIA AUC", False, "{:.3f}"),
    "cfd_tpr01":      (r"cf-dist.\ MIA TPR@1\%", "cf-distance MIA TPR@1%FPR", False, "{:.3f}"),
    # Reconstruction AIA (Annamalai et al.): the attack itself and the paper's two
    # baseline adversaries, for each quasi-identifier campaign. Accuracy, 0.5 = chance.
    # AIA success = the best of the three (max accuracy), the headline number.
    "aia_cat_success": (r"AIA success$_{\mathrm{cat}}$", "AIA success (cat. QIs)", False, "{:.3f}"),
    "aia_all_success": (r"AIA success$_{\mathrm{all}}$", "AIA success (all QIs)", False, "{:.3f}"),
    "aia_cat_acc":   (r"AIA$_{\mathrm{cat}}$ recon", "AIA recon acc (cat. QIs)", False, "{:.3f}"),
    "aia_cat_dcr":    (r"AIA$_{\mathrm{cat}}$ DCR", "AIA DCR acc (cat. QIs)", False, "{:.3f}"),
    "aia_cat_infer":  (r"AIA$_{\mathrm{cat}}$ infer", "AIA infer acc (cat. QIs)", False, "{:.3f}"),
    "aia_all_acc":    (r"AIA$_{\mathrm{all}}$ recon", "AIA recon acc (all QIs)", False, "{:.3f}"),
    "aia_all_dcr":    (r"AIA$_{\mathrm{all}}$ DCR", "AIA DCR acc (all QIs)", False, "{:.3f}"),
    "aia_all_infer":  (r"AIA$_{\mathrm{all}}$ infer", "AIA infer acc (all QIs)", False, "{:.3f}"),
}
UTILITY = ("validity_pct", "coverage_pct", "proximity", "avg_dist_knn", "sparsity")
#: privacy metrics, one Pareto figure per family
FAMILIES = {
    "disclosure": ("min_dist_train", "m0_pct", "m1_pct"),
    "mia": ("ens_auc", "ens_tpr01", "cfd_auc", "cfd_tpr01"),
    "aia": ("aia_cat_success", "aia_all_success",
            "aia_cat_acc", "aia_cat_dcr", "aia_cat_infer",
            "aia_all_acc", "aia_all_dcr", "aia_all_infer"),
}
FAMILY_TITLE = {"disclosure": "distance / exact-match disclosure",
                "mia": "membership inference (ensemble and cf-distance)",
                "aia": "attribute inference (reconstruction attack + DCR / infer baselines)"}
PRIVACY = tuple(m for f in FAMILIES.values() for m in f)
TABLE_COLUMNS = UTILITY + PRIVACY
#: recon JSON summary key -> our column suffix
RECON_KEYS = {"recon": "acc", "dcr": "dcr", "infer": "infer"}

MODE_GROUPS = {"per_query": ("per_query",),
               "total": ("total_basic", "total_zcdp"),
               "predictive": ("pred_basic", "pred_zcdp")}
MODE_TITLE = {"nice": "NICE", "per_query": "DP-NICE, per-query budget",
              "total_basic": "DP-NICE, total budget (basic)",
              "total_zcdp": "DP-NICE, total budget (zCDP)",
              "pred_basic": "DP-NICE, predictive cache (basic)",
              "pred_zcdp": "DP-NICE, predictive cache (zCDP)",
              "dpc": "DPC (functional mechanism, Yang et al. 2022)", "other": "other"}
MODE_ORDER = {"nice": 0, "per_query": 1, "total_basic": 2, "total_zcdp": 3,
              "pred_basic": 4, "pred_zcdp": 5, "dpc": 6, "other": 7}
#: predictive runs: radius, zCDP tag, planned rate PR when it is not 0.5
PRED = re.compile(r"dp_nice_pred([0-9.]+)_q\d+(_zcdp)?(?:_pr([0-9.]+))?")
#: recon result files of every manager: dp_nice (per query), dp_nice_q<Q>[_zcdp]
#: (total), dp_nice_pred<r>_q<Q>[_zcdp][_pr<PR>] (predictive), and DPC:
#: funcdpc_epsilon_<e>_k_<K> (no split; e may be inf, the non-private reference)
RECON = re.compile(r"recon_(?P<secret>[^_]+)_(?P<label>nice|(?P<method>dp_nice[\w.]*?)"
                   r"_epsilon_(?P<eps>[0-9.]+)_k_(?P<k>\d+)_split_(?P<split>[0-9.]+)"
                   r"|(?P<dmethod>funcdpc)_epsilon_(?P<deps>[0-9.]+|inf)_k_(?P<dk>\d+))"
                   r"_cond(?P<qi>_qiall_bins\d+)?_seed(?P<seed>\d+)\.json$")


# =========================================================================
# collecting
def collect_frame(args) -> pd.DataFrame:
    import collect_results as cr
    frame = cr.collect(args.datasets, args.models, args.artifact_dir, args.mia_dir,
                       args.attack_size, getattr(args, "manifest", None))
    # Older collect_results versions named the ensemble columns mia_*.
    frame = frame.rename(columns={c: "ens_" + c[4:] for c in frame.columns
                                  if c.startswith("mia_")})
    return frame


def _mode(method: str) -> str:
    if method == "nice":
        return "nice"
    if method == "dp_nice":
        return "per_query"
    if method == "funcdpc":
        return "dpc"
    if re.fullmatch(r"dp_nice_q\d+_zcdp", method):
        return "total_zcdp"
    if re.fullmatch(r"dp_nice_q\d+", method):
        return "total_basic"
    m = PRED.fullmatch(method)
    if m:
        return "pred_zcdp" if m[2] else "pred_basic"
    return "other"


def planned_pr(frame: pd.DataFrame) -> pd.Series:
    """PR of each row: from the column when present, else from the method name
    (predictive runs without _pr<PR> planned 0.5); NaN for other modes."""
    from_name = frame["method"].map(
        lambda x: (float(PRED.fullmatch(str(x))[3]) if PRED.fullmatch(str(x))[3] else 0.5)
        if PRED.fullmatch(str(x)) else np.nan)
    if "pr" in frame:
        return pd.to_numeric(frame["pr"], errors="coerce").fillna(from_name)
    return from_name


def radius_of(frame: pd.DataFrame) -> pd.Series:
    """Prediction radius r of each row (column, else method name); NaN if none."""
    from_name = frame["method"].map(
        lambda x: float(PRED.fullmatch(str(x))[1]) if PRED.fullmatch(str(x)) else np.nan)
    if "radius" in frame:
        return pd.to_numeric(frame["radius"], errors="coerce").fillna(from_name)
    return from_name


def paper_subset(frame: pd.DataFrame) -> pd.DataFrame:
    """The configurations in the paper's main results: NICE, plus DP-NICE with
    k = 1 and, for the total and predictive managers, zCDP accounting only;
    predictive runs at the planned PR = 0.5 (the PR ablation is reported apart)."""
    k = pd.to_numeric(frame["k"], errors="coerce")
    pr = planned_pr(frame)
    keep = (frame["mode"] == "nice") | (
        np.isclose(k, 1.0) & ~frame["mode"].isin(("total_basic", "pred_basic", "other"))
        & (pr.isna() | np.isclose(pr, 0.5)))
    return frame[keep]


def attach_recon(frame: pd.DataFrame, aia_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """Add the reconstruction attack (and its DCR / infer baselines), both campaigns.

    One result file per (configuration, seed). Over the seeds present:
    each adversary's accuracy -> mean; AIA success per seed = the best of the
    three adversaries' accuracies at that seed -> mean. The +- is the
    population std over seeds when there are two or more seeds, and the
    standard error over games of the (single) seed otherwise.
    ``<prefix>_n_seeds`` says which.
    """
    for prefix in ("aia_cat", "aia_all"):
        for col in RECON_KEYS.values():
            frame[f"{prefix}_{col}"] = np.nan
            frame[f"{prefix}_{col}_std"] = np.nan
            frame[f"{prefix}_{col}_auc"] = np.nan
        frame[f"{prefix}_success"] = np.nan
        frame[f"{prefix}_success_std"] = np.nan
        frame[f"{prefix}_success_by"] = None
        frame[f"{prefix}_games"] = np.nan
        frame[f"{prefix}_secret"] = None
        frame[f"{prefix}_n_seeds"] = np.nan
        frame[f"{prefix}_seeds"] = None
    num = {c: pd.to_numeric(frame[c], errors="coerce") for c in ("epsilon", "k", "split")}
    notes, unmatched = [], []
    count: Dict[Tuple[str, str, str], int] = {}
    paths = sorted(p for p in aia_dir.rglob("recon_*.json") if "recon_parts" not in p.parts)
    notes.append(f"reconstruction attack: {len(paths)} recon_*.json file(s) under {aia_dir}")
    groups: Dict[tuple, list] = {}
    for path in paths:
        m = RECON.search(path.name)
        if not m:
            unmatched.append(f"{path} (file name not recognised)")
            continue
        rel = path.relative_to(aia_dir).parts           # <ds>/<model>[/<tuning>]/seed_<s>/<file>
        ds, model = rel[0], rel[1]
        folder_seed = next((x[5:] for x in rel if x.startswith("seed_")), None)
        if folder_seed is not None and folder_seed != m["seed"]:
            unmatched.append(f"{path} (seed folder {folder_seed} != file seed {m['seed']})")
            continue
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            unmatched.append(f"{path} (unreadable: {exc})")
            continue
        prefix = "aia_all" if m["qi"] else "aia_cat"
        key = (ds, model, prefix, m["label"])
        groups.setdefault(key, []).append((int(m["seed"]), m, report))
    for (ds, model, prefix, label), items in sorted(groups.items()):
        items.sort(key=lambda t: t[0])
        m = items[0][1]
        # Configuration from the file name, which encodes the manager too.
        method = "nice" if m["label"] == "nice" else (m["dmethod"] or m["method"])
        sel = (frame["dataset"] == ds) & (frame["model"] == model) & (frame["method"] == method)
        if method == "funcdpc":
            for col, val in (("epsilon", m["deps"]), ("k", m["dk"])):
                sel &= np.isclose(num[col], float(val)).astype(bool)
        elif method != "nice":
            for col, val in (("epsilon", m["eps"]), ("k", m["k"]), ("split", m["split"])):
                sel &= np.isclose(num[col], float(val)).astype(bool)
        if sel.sum() != 1:
            unmatched.append(f"{ds}/{model} {label} ({int(sel.sum())} matching rows)")
            continue
        sums = [it[2].get("summary", {}) for it in items]
        n = len(sums)
        for name, col in RECON_KEYS.items():
            accs = [x.get(f"{name}_accuracy") for x in sums]
            if any(v is None for v in accs):
                continue
            frame.loc[sel, f"{prefix}_{col}"] = float(np.mean(accs))
            frame.loc[sel, f"{prefix}_{col}_std"] = (
                float(np.std(accs)) if n > 1 else sums[0].get(f"{name}_accuracy_se"))
            aucs = [x.get(f"{name}_auc") for x in sums]
            if all(v is not None for v in aucs):
                frame.loc[sel, f"{prefix}_{col}_auc"] = float(np.mean(aucs))
        best_per_seed, by = [], []
        for x in sums:
            acc = {a: x.get(f"{a}_accuracy") for a in RECON_KEYS}
            acc = {a: v for a, v in acc.items() if v is not None}
            if acc:
                b = max(acc, key=acc.get)
                best_per_seed.append(acc[b]); by.append(b)
        if best_per_seed and len(best_per_seed) == n:
            frame.loc[sel, f"{prefix}_success"] = float(np.mean(best_per_seed))
            frame.loc[sel, f"{prefix}_success_std"] = (
                float(np.std(best_per_seed)) if n > 1 else sums[0].get(f"{by[0]}_accuracy_se"))
            frame.loc[sel, f"{prefix}_success_by"] = max(set(by), key=by.count) if n > 1 else by[0]
        games = [x.get("n_games") for x in sums]
        frame.loc[sel, f"{prefix}_games"] = min(g for g in games if g is not None) \
            if any(g is not None for g in games) else np.nan
        frame.loc[sel, f"{prefix}_secret"] = items[0][2].get("sensitive", m["secret"])
        frame.loc[sel, f"{prefix}_n_seeds"] = n
        frame.loc[sel, f"{prefix}_seeds"] = " ".join(str(it[0]) for it in items)
        ck = (ds, model, prefix)
        count[ck] = count.get(ck, 0) + 1
    notes.append(f"reconstruction attack: {sum(count.values())} configuration(s) attached")
    for (ds, model, prefix), c in sorted(count.items()):
        notes.append(f"  {ds}/{model} {prefix}: {c} configuration(s)")
    notes += [f"  ! not attached: {u}" for u in unmatched]
    return frame, notes


def sort_frame(frame: pd.DataFrame) -> pd.DataFrame:
    radius = frame["method"].map(lambda x: float(PRED.fullmatch(str(x))[1])
                                 if PRED.fullmatch(str(x)) else -1.0)
    return (frame.assign(_m=frame["mode"].map(MODE_ORDER).fillna(9), _r=radius)
            .sort_values(["dataset", "model", "_m", "_r", "split", "epsilon", "k"],
                         na_position="first")
            .drop(columns=["_m", "_r"]).reset_index(drop=True))


# =========================================================================
# tables
def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _setting(row) -> Dict[str, str]:
    eps, k, split = _num(row.get("epsilon")), _num(row.get("k")), _num(row.get("split"))
    pred = PRED.fullmatch(str(row["method"]))
    return {"eps": "--" if eps is None else f"{eps:g}",
            "k": "--" if k is None else f"{int(k)}",
            "split": "--" if split is None or row["mode"] == "nice" else f"{split:g}",
            "r": pred[1] if pred else "--"}


def _cell(row, name: str, latex: bool) -> str:
    mean, std = _num(row.get(name)), _num(row.get(f"{name}_std"))
    if mean is None:
        return "--" if latex else "–"
    fmt = METRICS[name][3]
    if std is None or std == 0:
        return fmt.format(mean)
    return (rf"{fmt.format(mean)}{{\tiny$\pm${fmt.format(std)}}}" if latex
            else f"{fmt.format(mean)} ± {fmt.format(std)}")


def _arrow(name: str, latex: bool) -> str:
    up = METRICS[name][2]
    return (r"$\uparrow$" if up else r"$\downarrow$") if latex else ("↑" if up else "↓")


def _ens_name(block: pd.DataFrame) -> str:
    if "ens_name" in block and block["ens_name"].notna().any():
        return str(block["ens_name"].dropna().iloc[0])
    return "?"


def _aia_n_seeds(block: pd.DataFrame, prefix: str) -> int:
    col = f"{prefix}_n_seeds"
    if col not in block or not block[col].notna().any():
        return 1
    return int(pd.to_numeric(block[col], errors="coerce").max())


def _aia_seed_text(block: pd.DataFrame, prefix: str, latex: bool) -> str:
    pm = "$\\pm$" if latex else "±"
    n = _aia_n_seeds(block, prefix)
    lo = int(pd.to_numeric(block.get(f"{prefix}_n_seeds", pd.Series([1])),
                           errors="coerce").min()) if f"{prefix}_n_seeds" in block \
        and block[f"{prefix}_n_seeds"].notna().any() else 1
    if n <= 1:
        return f"at one seed, {pm} = standard error over games"
    some = "" if lo == n else f" (some configurations {lo}; see n_seeds)"
    return f"mean over {n} seeds{some}, {pm} = std over seeds"


def _caption(ds: str, model: str, block: pd.DataFrame, attack_size: int) -> str:
    seeds = sorted({int(n) for n in block["n_seeds"].dropna()})
    text = (f"{ds} / {model}: every configuration. Mean $\\pm$ population std over "
            f"{'/'.join(map(str, seeds)) or '?'} seeds. Ens.\\ MIA = no-box ensemble "
            f"membership attack ({attack_size} members vs {attack_size} non-members; "
            f"ensemble score \\texttt{{{_ens_name(block).replace('_', chr(92) + '_')}}}, "
            "chosen on NICE); cf-dist.\\ MIA = counterfactual-distance membership "
            "attack; AUC 0.5 = no signal.")
    for prefix, what in (("aia_cat", "categorical quasi-identifiers"),
                         ("aia_all", "all quasi-identifiers, numeric ones binned")):
        if f"{prefix}_acc" in block and block[f"{prefix}_acc"].notna().any():
            secret = block[f"{prefix}_secret"].dropna().iloc[0]
            games = int(block[f"{prefix}_games"].dropna().iloc[0])
            text += (f" AIA$_{{\\mathrm{{{prefix[4:]}}}}}$ = attribute inference on "
                     f"\\texttt{{{secret}}} with {what}: recon = reconstruction attack "
                     "(Annamalai et al.), DCR and infer = its two baseline adversaries; "
                     f"accuracy over {games} games {_aia_seed_text(block, prefix, True)}; "
                     "0.5 = chance.")
    return text + " -- = not run for this configuration."


def write_table(block: pd.DataFrame, out: Path, ds: str, model: str,
                attack_size: int) -> List[Path]:
    cols = [c for c in TABLE_COLUMNS if c in block and block[c].notna().any()]
    stem = out / f"{ds}_{model}"
    has_pred = block["mode"].isin(["pred_basic", "pred_zcdp"]).any()
    head_l = (["Mode", r"$\varepsilon$", "$k$", "split"] + (["$r$"] if has_pred else [])
              + [f"{METRICS[c][0]}{_arrow(c, True)}" for c in cols])
    head_m = (["Mode", "ε", "k", "split"] + (["r"] if has_pred else [])
              + [f"{METRICS[c][1]} {_arrow(c, False)}" for c in cols])
    short = {"nice": "NICE", "per_query": "per-query", "total_basic": "total, basic",
             "total_zcdp": "total, zCDP", "pred_basic": "pred., basic",
             "pred_zcdp": "pred., zCDP", "other": "other"}

    # LaTeX: landscape longtable; needs booktabs, longtable, pdflscape.
    lines = [f"% {ds} / {model}: written by aggregate_results.py",
             r"% needs \usepackage{booktabs,longtable,pdflscape}",
             r"\begin{landscape}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{l" + "r" * (len(head_l) - 1) + "}",
             rf"\caption{{{_caption(ds, model, block, attack_size)}}}"
             rf"\label{{tab:full_{ds}_{model}}}\\",
             r"\toprule", " & ".join(head_l) + r" \\", r"\midrule", r"\endfirsthead",
             r"\toprule", " & ".join(head_l) + r" \\", r"\midrule", r"\endhead",
             r"\bottomrule", r"\endfoot"]
    md = [f"### {ds} / {model} — all configurations", "",
          f"Mean ± std over seeds. Ensemble MIA = no-box ensemble membership attack "
          f"(score `{_ens_name(block)}`, chosen on NICE); cf-distance MIA = "
          "counterfactual-distance membership attack. AIA columns (recon = reconstruction "
          "attack, DCR / infer = its baselines; cat. / all = quasi-identifier campaign): "
          f"{_aia_seed_text(block, 'aia_all', False)}. – = not run.", "",
          "| " + " | ".join(head_m) + " |", "|" + "---|" * len(head_m)]
    last = None
    for _, row in block.iterrows():
        if last is not None and row["mode"] != last:
            lines.append(r"\midrule")
        last = row["mode"]
        s = _setting(row)
        setting = [short.get(row["mode"], row["method"]), s["eps"], s["k"], s["split"]] \
            + ([s["r"]] if has_pred else [])
        lines.append(" & ".join(setting + [_cell(row, c, True) for c in cols]) + r" \\")
        md.append("| " + " | ".join(setting + [_cell(row, c, False) for c in cols]) + " |")
    lines += [r"\end{longtable}", r"\end{landscape}", ""]
    stem.with_suffix(".tex").write_text("\n".join(lines))
    stem.with_suffix(".md").write_text("\n".join(md) + "\n")
    keep = ["dataset", "model", "method", "mode", "epsilon", "k", "split", "n_seeds"]
    keep += [x for c in cols for x in (c, f"{c}_std")]
    block[[c for c in keep if c in block]].to_csv(stem.with_suffix(".csv"), index=False)
    return [stem.with_suffix(e) for e in (".tex", ".md", ".csv")]


# =========================================================================
# Pareto fronts
def pareto_mask(x: np.ndarray, y: np.ndarray, x_high: bool, y_high: bool) -> np.ndarray:
    """True where no other point is at least as good on both axes and better on one."""
    xs, ys = (x if x_high else -x), (y if y_high else -y)
    keep = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        keep[i] = not ((xs >= xs[i]) & (ys >= ys[i]) & ((xs > xs[i]) | (ys > ys[i]))).any()
    return keep


MARKER_CYCLE = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
EPS_POSITION = {0.01: 0.0, 0.1: 0.25, 1.0: 0.5, 5.0: 0.72, 10.0: 0.9}


def _eps_colour(eps, cmap):
    e = _num(eps)
    if e is None:
        return cmap(0.5)
    return cmap(EPS_POSITION.get(e, float(np.clip((np.log10(e) + 2) / 3.2, 0, 0.9))))


def _variant(row, kset: str, group: str) -> str:
    """What the marker shape encodes in one figure."""
    if kset == "allk":
        return f"k = {int(row['k'])}" if _num(row.get("k")) is not None else "k = ?"
    if group == "predictive":
        pred = PRED.fullmatch(str(row["method"]))
        return f"r = {pred[1]}" if pred else "r = ?"
    split = _num(row.get("split"))
    return f"split = {split:g}" if split is not None else "split = ?"


def _variant_order(label: str):
    """Sort 'k = 3', 'split = 0.25', 'r = 0.02' by their number, not as text."""
    try:
        return (0, float(label.split("=")[1]))
    except (IndexError, ValueError):
        return (1, label)


def write_pareto(frame: pd.DataFrame, out: Path, formats: Sequence[str],
                 ksets: Sequence[str] = ("k1", "allk")) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 7,
                         "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
    cmap = plt.get_cmap("viridis")
    written: List[Path] = []
    index: List[str] = []
    for kset in ksets:
        for group, modes in MODE_GROUPS.items():
            folder = out / kset / group
            for (ds, model), block in frame.groupby(["dataset", "model"], sort=False):
                dp = block[block["mode"].isin(modes)]
                if kset == "k1":
                    dp = dp[np.isclose(pd.to_numeric(dp["k"], errors="coerce"), 1.0)]
                nice = block[block["mode"] == "nice"]
                xs = [m for m in UTILITY if m in dp and dp[m].notna().any()]
                if dp.empty or not xs:
                    continue
                for family, ys in FAMILIES.items():
                    ys = [m for m in ys if m in block]
                    # Draw a family when any DP-NICE point of this figure has one of
                    # its metrics; keep all its metrics, so a missing attack shows
                    # as an empty panel instead of vanishing.
                    if not ys or not dp[ys].notna().any().any():
                        continue
                    path = _pareto_figure(plt, Line2D, cmap, folder, dp, nice, xs, ys, kset,
                                          group, modes, family, ds, model, formats)
                    written += path
                    index.append(f"| {kset} | {group} | {family} | {ds} | {model} | {len(dp)} | "
                                 f"{len(xs)} × {len(ys)} | `{kset}/{group}/{ds}_{model}_{family}.png` |")
    readme = out / "README.md"
    readme.write_text(
        "# Pareto fronts\n\nOne figure per (set, budget mode, privacy family, dataset, model). "
        "Rows are utility metrics (x-axis), columns are the privacy metrics of the family "
        "(y-axis). In each panel the circled points, joined by a dashed line, are the "
        "Pareto front over the DP-NICE configurations in it, and the red star is NICE. "
        "Arrows in the axis labels point to better. Colour = ε; marker = k (`allk`), or "
        "split / prediction radius (`k1`); hollow markers = zCDP accounting. A panel that "
        "says 'not run' has no DP-NICE result for that attack in this figure. "
        "`<name>_fronts.csv` lists the configurations on every front.\n\n"
        "Families: `disclosure` = d_min, M_0, M_1; `mia` = ensemble MIA (AUC, TPR@1%FPR) "
        "and cf-distance MIA (AUC, TPR@1%FPR); `aia` = reconstruction attack and its DCR / "
        "infer baselines, for categorical and for all quasi-identifiers (accuracy, 0.5 = "
        "chance).\n\n"
        "| set | mode | family | dataset | model | DP-NICE points | panels | figure |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(index) + "\n")
    written.append(readme)
    return written


def _pareto_figure(plt, Line2D, cmap, folder: Path, dp: pd.DataFrame, nice: pd.DataFrame,
                   xs, ys, kset: str, group: str, modes, family: str, ds: str, model: str,
                   formats: Sequence[str]) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    variants = sorted({_variant(r, kset, group) for _, r in dp.iterrows()}, key=_variant_order)
    marker = {v: MARKER_CYCLE[i % len(MARKER_CYCLE)] for i, v in enumerate(variants)}
    fig, axes = plt.subplots(len(xs), len(ys), squeeze=False,
                             figsize=(1.9 * len(ys), 1.7 * len(xs)))
    fronts = []
    for r, xm in enumerate(xs):
        for c, ym in enumerate(ys):
            ax = axes[r][c]
            pts = dp.dropna(subset=[xm, ym])
            for _, p in pts.iterrows():
                colour = _eps_colour(p["epsilon"], cmap)
                zcdp = str(p["mode"]).endswith("zcdp")
                ax.scatter(p[xm], p[ym], s=14, marker=marker[_variant(p, kset, group)],
                           facecolors="none" if zcdp else [colour],
                           edgecolors=[colour] if zcdp else "k",
                           linewidths=0.8 if zcdp else 0.3, alpha=0.85, zorder=3)
            if len(pts):
                mask = pareto_mask(pts[xm].to_numpy(float), pts[ym].to_numpy(float),
                                   METRICS[xm][2], METRICS[ym][2])
                front = pts[mask].sort_values(xm)
                # Ring every front member (a one-point front is still visible)
                # and join them in order of the utility axis.
                ax.plot(front[xm], front[ym], ls="--", color="0.15", lw=0.8, zorder=2)
                ax.scatter(front[xm], front[ym], s=34, facecolors="none",
                           edgecolors="k", linewidths=0.7, zorder=4)
                fronts.append(front.assign(utility=xm, privacy=ym))
            else:
                ax.text(0.5, 0.95, "not run for these\nDP-NICE configurations", ha="center",
                        va="top", transform=ax.transAxes, color="0.45", fontsize=6)
            base = nice.dropna(subset=[xm, ym])
            ax.scatter(base[xm], base[ym], s=55, marker="*", color="#D62728",
                       edgecolors="k", linewidths=0.4, zorder=5)
            ax.grid(alpha=0.3, lw=0.4)
            small = {} if r == len(xs) - 1 else {"fontsize": 5, "color": "0.4"}
            ax.set_xlabel(f"{METRICS[xm][1]} {_arrow(xm, False)}", **small)
            small = {} if c == 0 else {"fontsize": 5, "color": "0.4"}
            ax.set_ylabel(f"{METRICS[ym][1]} {_arrow(ym, False)}", **small)
    handles = [Line2D([], [], marker="*", ls="", color="#D62728", mec="k", ms=9, label="NICE")]
    handles += [Line2D([], [], marker="o", ls="", color=_eps_colour(e, cmap), mec="k",
                       label=f"ε = {e:g}")
                for e in sorted(pd.to_numeric(dp["epsilon"], errors="coerce").dropna().unique())]
    handles += [Line2D([], [], marker=marker[v], ls="", color="0.55", mec="k", label=v)
                for v in variants]
    is_zcdp = dp["mode"].astype(str).str.endswith("zcdp")
    if is_zcdp.any() and (~is_zcdp).any():
        handles += [Line2D([], [], marker="o", ls="", mfc="0.55", mec="k", label="basic")]
    if is_zcdp.any():
        handles += [Line2D([], [], marker="o", ls="", mfc="none", mec="0.3",
                           label="zCDP (hollow)")]
    handles.append(Line2D([], [], color="0.15", lw=0.8, ls="--", marker="o", mfc="none",
                          mec="k", ms=7, label="Pareto front"))
    what = FAMILY_TITLE[family]
    if family == "mia":
        what += f"; ensemble score = {_ens_name(dp if 'ens_name' in dp else nice)}"
    if family == "aia":
        secret = next((str(dp[f"{p}_secret"].dropna().iloc[0]) for p in ("aia_cat", "aia_all")
                       if f"{p}_secret" in dp and dp[f"{p}_secret"].notna().any()), "?")
        n = max([_aia_n_seeds(dp, p) for p in ("aia_cat", "aia_all")] + [1])
        what += f"; secret = {secret}, {n} seed(s) × 500 games"
    title = (f"{ds} / {model} — {MODE_TITLE.get(modes[0], group).split(' (')[0]}"
             f" — {'k = 1' if kset == 'k1' else 'all k'}\n{what}"
             "   (x: utility, y: privacy; arrows point to better)")
    fig.suptitle(title, y=1.0 + 0.5 / (1.7 * len(xs)), fontsize=8)
    fig.legend(handles=handles, loc="upper center", frameon=False,
               ncol=min(len(handles), 9), bbox_to_anchor=(0.5, 1.0 + 0.12 / (1.7 * len(xs))))
    fig.tight_layout()
    for fmt in formats:
        path = folder / f"{ds}_{model}_{family}.{fmt}"
        fig.savefig(path)
        written.append(path)
    plt.close(fig)
    if fronts:
        keep = ["utility", "privacy", "method", "mode", "epsilon", "k", "split"]
        f = pd.concat(fronts)
        f = f[keep + [c for c in TABLE_COLUMNS if c in f]]
        path = folder / f"{ds}_{model}_{family}_fronts.csv"
        f.to_csv(path, index=False)
        written.append(path)
    return written


# =========================================================================
# v2: choosing s and r, the realised prediction rate, the PR ablation
# (docs/experiment_plan_v2.md, Sections 5 and 7)
SEL_X, SEL_Y = "proximity", "ens_auc"     # the s rule's Pareto axes (both lower = better)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(
            floatfmt.format(v) if isinstance(v, float) and v == v else
            ("–" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def choose_split(frame: pd.DataFrame) -> Tuple[Optional[float], pd.DataFrame, pd.DataFrame]:
    """The s rule: the split on the most (proximity, ensemble MIA AUC) Pareto fronts.

    One panel per dataset x model x manager x eps_tot (x radius for the
    predictive manager), over the splits present in it, using the means over
    seeds. Ties: higher mean validity over all of that split's rows.
    Returns (s*, counts per split, counts per dataset and split).
    """
    dp = paper_subset(frame)
    dp = dp[dp["mode"].isin(("total_zcdp", "pred_zcdp"))].dropna(subset=[SEL_X, SEL_Y, "split"])
    if dp.empty:
        return None, pd.DataFrame(), pd.DataFrame()
    dp = dp.assign(_r=radius_of(dp).fillna(-1))
    hits = []
    for _, panel in dp.groupby(["dataset", "model", "mode", "epsilon", "_r"]):
        if panel["split"].nunique() < 2:
            continue
        mask = pareto_mask(panel[SEL_X].to_numpy(float), panel[SEL_Y].to_numpy(float),
                           False, False)
        for (_, row), on in zip(panel.iterrows(), mask):
            hits.append({"dataset": row["dataset"], "split": float(row["split"]),
                         "on_front": bool(on)})
    hits = pd.DataFrame(hits)
    if hits.empty:
        return None, pd.DataFrame(), pd.DataFrame()
    val = dp.groupby("split")["validity_pct"].mean()
    overall = (hits.groupby("split")["on_front"].agg(fronts="sum", panels="count")
               .assign(mean_validity=val).reset_index()
               .sort_values(["fronts", "mean_validity"], ascending=False))
    per_ds = hits.pivot_table(index="dataset", columns="split", values="on_front",
                              aggfunc="sum").reset_index()
    return float(overall.iloc[0]["split"]), overall, per_ds


def choose_radius(frame: pd.DataFrame, split: float, pr: float = 0.5
                  ) -> Tuple[Optional[float], pd.DataFrame]:
    """Rule 1: the smallest r whose realised prediction rate reaches PR.

    Realised rate = the share of queries answered by prediction, per run
    (mean over seeds), then the median over datasets x models x eps_tot at
    the chosen split. If no radius reaches PR, the one with the highest
    median is returned and the table says so.
    """
    p = frame[(frame["mode"] == "pred_zcdp") & np.isclose(planned_pr(frame), pr)
              & np.isclose(pd.to_numeric(frame["k"], errors="coerce"), 1.0)]
    p = p[np.isclose(pd.to_numeric(p["split"], errors="coerce"), split)]
    if p.empty or "pred_share" not in p:
        return None, pd.DataFrame()
    t = (p.groupby("radius")
         .agg(median_pred_share=("pred_share", "median"),
              min_pred_share=("pred_share", "min"),
              median_stale_share=("stale_share", "median"),
              runs=("pred_share", "count"))
         .reset_index().sort_values("radius"))
    t["reaches_PR"] = t["median_pred_share"] >= pr
    ok = t[t["reaches_PR"]]
    r = float(ok["radius"].iloc[0]) if len(ok) else float(
        t.sort_values("median_pred_share").iloc[-1]["radius"])
    return r, t


def write_selection(frame: pd.DataFrame, out: Path, split: Optional[float],
                    radius: Optional[float]) -> List[Path]:
    """selection/: the s and r choices, the realised prediction rate, the PR ablation."""
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    frame = frame.assign(radius=radius_of(frame))
    s_auto, overall, per_ds = choose_split(frame)
    s = split if split is not None else s_auto
    lines = ["# Choosing the split s and the prediction radius r", "",
             f"**s rule.** Per panel (dataset × model × manager × ε_tot, × r for the "
             f"predictive manager), the Pareto front of ({SEL_X} ↓, ensemble MIA AUC ↓) "
             "over the splits, means over seeds. The chosen s is on the most fronts; "
             "ties go to the higher mean validity.", ""]
    if overall.empty:
        lines.append("No panel with two or more splits: nothing to choose from.")
    else:
        overall.to_csv(out / "s_selection.csv", index=False)
        per_ds.to_csv(out / "s_selection_per_dataset.csv", index=False)
        written += [out / "s_selection.csv", out / "s_selection_per_dataset.csv"]
        lines += [_md_table(overall), "", "Fronts per dataset:", "",
                  _md_table(per_ds, "{:.0f}"), "",
                  f"**Chosen by the rule: s = {s_auto:g}**"
                  + ("" if split is None or split == s_auto else
                     f" (overridden: s = {split:g} used below)"), ""]
    if s is not None:
        r_auto, rt = choose_radius(frame, s)
        r = radius if radius is not None else r_auto
        lines += [f"**r rule (rule 1).** At s = {s:g}, PR = 0.5: the smallest r whose "
                  "median realised prediction rate (share of queries answered by "
                  "prediction) reaches 0.5. Median over datasets × models × ε_tot.", ""]
        if rt.empty:
            lines.append("No predictive runs with diagnostics at this split.")
        else:
            rt.to_csv(out / "r_selection.csv", index=False)
            written.append(out / "r_selection.csv")
            lines += [_md_table(rt), "",
                      f"**Chosen by the rule: r = {r_auto:g}**"
                      + ("" if rt["reaches_PR"].any() else
                         " (no radius reaches PR = 0.5; highest median taken)")
                      + ("" if radius is None or radius == r_auto else
                         f" (overridden: r = {radius:g} used below)"), ""]
            written += _realised_pr(frame, out, s, lines)
            if r is not None:
                written += _pr_ablation(frame, out, s, r, lines)
                written += _k_ablation(frame, out, s, r, lines)
    (out / "README.md").write_text("\n".join(lines) + "\n")
    written.append(out / "README.md")
    return written


def _realised_pr(frame, out: Path, s: float, lines: List[str]) -> List[Path]:
    """Per dataset: r x eps_tot -> how the queries were answered, at split s, PR 0.5."""
    p = frame[(frame["mode"] == "pred_zcdp") & np.isclose(planned_pr(frame), 0.5)
              & np.isclose(pd.to_numeric(frame["k"], errors="coerce"), 1.0)
              & np.isclose(pd.to_numeric(frame["split"], errors="coerce"), s)]
    cols = [c for c in ("pred_share", "mech_share", "stale_share", "noanswer_share") if c in p]
    if p.empty or not cols:
        return []
    t = (p.groupby(["dataset", "radius", "epsilon"])
         .agg(**{c: (c, "mean") for c in cols},
              runs_exhausted=("exhausted_seeds", "sum"), seeds=("n_seeds", "sum"))
         .reset_index())
    t.to_csv(out / "realised_pr.csv", index=False)
    lines += ["## Realised vs planned prediction rate (PR = 0.5)", "",
              "Shares of the Q queries, mean over models and seeds: answered by "
              "prediction, by the mechanism, from the cache after the cap H was spent "
              "(stale), and not at all. runs_exhausted / seeds = how many runs used "
              "all H mechanism runs.", "", _md_table(t), ""]
    return [out / "realised_pr.csv"]


def _pr_ablation(frame, out: Path, s: float, r: float, lines: List[str]) -> List[Path]:
    """PR in {0.25, 0.5, 0.75} (and 0 = no reallocation, if run) at (s, r)."""
    pr = planned_pr(frame)
    p = frame[(frame["mode"] == "pred_zcdp")
              & np.isclose(pd.to_numeric(frame["k"], errors="coerce"), 1.0)
              & np.isclose(pd.to_numeric(frame["split"], errors="coerce"), s)
              & np.isclose(pd.to_numeric(frame["radius"], errors="coerce"), r)].assign(PR=pr)
    if p["PR"].nunique() < 2:
        return []
    keep = [c for c in ("validity_pct", "coverage_pct", "proximity", "ens_auc", "cfd_auc",
                        "aia_all_success", "pred_share", "stale_share", "mechanism_cap")
            if c in p]
    t = p[["dataset", "model", "epsilon", "PR"] + keep].sort_values(
        ["dataset", "model", "epsilon", "PR"])
    t.to_csv(out / "pr_ablation.csv", index=False)
    lines += [f"## PR ablation at s = {s:g}, r = {r:g}", "",
              "PR = planned share answered by prediction; H = ⌈(1 − PR)·Q⌉ mechanism "
              "runs. PR = 0 (if present) is prediction without reallocation.", "",
              _md_table(t), ""]
    written = [out / "pr_ablation.csv"]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = (p.groupby(["PR", "radius"])["pred_share"].mean().reset_index())
        fig, ax = plt.subplots(figsize=(2.6, 2.4))
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=0.8, label="realised = planned")
        ax.plot(g["PR"], g["pred_share"], marker="o", color="#1f77b4", label=f"r = {r:g}")
        ax.set_xlabel("planned PR"); ax.set_ylabel("realised prediction rate")
        ax.set_xlim(-0.02, 1); ax.set_ylim(-0.02, 1); ax.grid(alpha=0.3, lw=0.4)
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(out / f"realised_vs_planned_pr.{fmt}", dpi=300)
            written.append(out / f"realised_vs_planned_pr.{fmt}")
        plt.close(fig)
    except Exception as exc:  # the table is the result; the figure is a convenience
        lines.append(f"(figure not drawn: {exc})")
    return written


def _k_ablation(frame, out: Path, s: float, r: float, lines: List[str]) -> List[Path]:
    """k in {1, 3, 5, ...} for the predictive manager at (s, r), PR = 0.5."""
    p = frame[(frame["mode"] == "pred_zcdp") & np.isclose(planned_pr(frame), 0.5)
              & np.isclose(pd.to_numeric(frame["split"], errors="coerce"), s)
              & np.isclose(pd.to_numeric(frame["radius"], errors="coerce"), r)]
    if pd.to_numeric(p["k"], errors="coerce").nunique() < 2:
        return []
    keep = [c for c in ("validity_pct", "coverage_pct", "proximity", "avg_dist_knn",
                        "ens_auc", "cfd_auc", "aia_all_success", "aia_all_n_seeds",
                        "pred_share", "stale_share") if c in p]
    t = p[["dataset", "model", "epsilon", "k"] + keep].sort_values(
        ["dataset", "model", "epsilon", "k"])
    t.to_csv(out / "k_ablation.csv", index=False)
    lines += [f"## k ablation at s = {s:g}, r = {r:g}, PR = 0.5", "",
              "k = neighbours selected per explanation (one counterfactual released per "
              "query for every k).", "", _md_table(t), ""]
    return [out / "k_ablation.csv"]


# =========================================================================
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+",
                   default=["compas", "heloc", "adult", "acs_income", "GiveMeSomeCredit"])
    p.add_argument("--models", nargs="+", default=["RF", "NN", "XGBoost"])
    p.add_argument("--artifact-dir", type=Path, default=REPO / "artifacts_tasks")
    p.add_argument("--mia-dir", type=Path, default=REPO / "mia_results")
    p.add_argument("--aia-dir", type=Path, default=REPO / "aia_results")
    p.add_argument("--attack-size", type=int, default=500)
    p.add_argument("--out", type=Path, default=REPO / "results_aggregate")
    p.add_argument("--from-csv", type=Path, default=None,
                   help="skip collecting: redraw tables and fronts from an all_results.csv "
                        "this script wrote earlier")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--all-configs", action="store_true",
                   help="tables and fronts for every configuration (every k, basic "
                        "accounting too) instead of the paper's: NICE + DP-NICE with "
                        "k = 1 and zCDP for the total / predictive managers")
    p.add_argument("--v2", action="store_true",
                   help="the v2 campaign: read artifacts_v2/, mia_results_v2/, "
                        "aia_results_v2/ and results_v2/import_manifest.csv; write results_v2/")
    p.add_argument("--manifest", type=Path, default=None,
                   help="import manifest; rows copied from v1 get origin = v1-copied")
    p.add_argument("--chosen-s", type=float, default=None,
                   help="override the s rule's choice (selection/ is still written)")
    p.add_argument("--chosen-r", type=float, default=None,
                   help="override the r rule's choice")
    args = p.parse_args(argv)
    if args.v2:
        args.artifact_dir = REPO / "artifacts_v2"
        args.mia_dir = REPO / "mia_results_v2"
        args.aia_dir = REPO / "aia_results_v2"
        args.out = REPO / "results_v2" if args.out == REPO / "results_aggregate" else args.out
        args.manifest = args.manifest or REPO / "results_v2" / "import_manifest.csv"

    if args.from_csv:
        frame = pd.read_csv(args.from_csv)
        print(f"read {len(frame)} rows from {args.from_csv}")
    else:
        frame = collect_frame(args)
        if frame.empty:
            raise SystemExit(f"no cf_summary files found under {args.artifact_dir}")
        frame["mode"] = frame["method"].map(_mode)
    # Cheap (66 small files), so always re-read: --from-csv then picks up new AIA results.
    frame, notes = attach_recon(frame, args.aia_dir)
    print("\n".join(notes))
    frame = sort_frame(frame)

    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "all_results.csv", index=False)
    print(f"all results  {args.out / 'all_results.csv'}  ({len(frame)} rows, every configuration)")
    if args.v2 or args.chosen_s is not None:
        for path in write_selection(frame, args.out / "selection", args.chosen_s, args.chosen_r):
            print(f"selection    {path}")
    ksets: Sequence[str] = ("k1", "allk")
    if not args.all_configs:
        n = len(frame)
        frame = paper_subset(frame)
        ksets = ("k1",)
        print(f"paper subset {len(frame)} of {n} rows: NICE + DP-NICE k = 1, zCDP "
              f"for total / predictive, PR = 0.5 (--all-configs for everything)")
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for (ds, model), block in frame.groupby(["dataset", "model"], sort=False):
        for path in write_table(block, tables, ds, model, args.attack_size):
            print(f"table        {path}")
    written = write_pareto(frame, args.out / "pareto", args.formats, ksets)
    figs = [w for w in written if w.suffix == f".{args.formats[0]}"]
    print(f"pareto       {len(figs)} figures under {args.out / 'pareto'} "
          f"(index: {args.out / 'pareto' / 'README.md'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

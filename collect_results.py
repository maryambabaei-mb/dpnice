"""Gather the revised DP-NICE results into tables and privacy-utility Pareto plots.

    python collect_results.py                                   # every dataset/model found
    python collect_results.py --datasets adult heloc --models RF NN
    python collect_results.py --ks 1 --out results_summary_k1  # DP-NICE at k=1 only

Reads what the dp_2_generate / dp_3_attack jobs wrote:

    artifacts_tasks/seed_<s>/<ds>/<model>/cf_results/cf_summary_<s>.json   utility, M_0/M_1, d_min
    artifacts_tasks/seed_<s>/<ds>/<model>/cf_results/cf_results_<s>.csv    per-row match counts
    mia_results/<ds>/<model>/seed_<s>/ensemble_<label>_a<n>.json           ensemble MIA (main)
    mia_results/<ds>/<model>/seed_<s>/cfdist_<label>.json                  cf-distance MIA (appendix)

and writes, under --out (default results_summary/):

    all_results.csv                 one row per (dataset, model, configuration), every
                                    metric as mean and std over seeds, plus n_seeds
    tables/<ds>_<model>.{tex,md}    per-query budget, one split (--split): NICE + eps x k
    tables/<ds>_<model>_total.{tex,md}  total-budget runs (basic / zCDP), same split
    tables/<ds>_<model>_cfdist.{tex,md} cf-distance attack, the configurations it ran on
    pareto/<ds>.{png,pdf}           one figure per dataset: rows = models,
                                    columns = (utility, privacy) pairs
    pareto/<ds>_front.csv           the configurations on each Pareto front

Averaging follows make_table.py (whose loaders this reuses): every metric is
an unweighted mean over seeds, +- the population std, and a seed that did not
report a metric is left out of that metric only.

Metric directions (arrows in the tables and on the axes):

    utility   validity   higher   share of returned CFs that flip the class
              d_prox     lower    HEOM distance from the query
              d_plaus    lower    mean distance to the 5 nearest training rows
    privacy   d_min      higher   distance to the nearest training row
              M_0        higher   share of CFs that copy no training row
              MIA AUC    lower    no-box ensemble MIA (run_ensemble_mia.py) at
                                  attack size --attack-size: per (dataset, model)
                                  the ensemble with the highest NICE AUC, the
                                  same one for every row (column ens_name), and
                                  the strongest single score
                                  (chosen after the fact: optimistic for the
                                  attacker). 0.5 = a coin flip
              MIA adv.   lower    2|AUC - 0.5| of the ensemble
              cf-dist.   lower    counterfactual-distance attack (appendix)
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

import make_table
from dataloader import artifacts

REPO = Path(__file__).resolve().parent
DATASETS = ("compas", "heloc", "adult", "acs_income", "GiveMeSomeCredit")
MODELS = ("RF", "NN", "XGBoost")

#: metric -> (column header, higher is better, format)
METRICS: Dict[str, Tuple[str, bool, str]] = {
    "validity_pct":   (r"Validity (\%)", True, "{:.1f}"),
    "coverage_pct":   (r"Coverage (\%)", True, "{:.1f}"),
    "proximity":      (r"$d_{\mathrm{prox}}$", False, "{:.3f}"),
    "avg_dist_knn":   (r"$d_{\mathrm{plaus}}$", False, "{:.3f}"),
    "sparsity":       (r"Sparsity", False, "{:.2f}"),
    "min_dist_train": (r"$d_{\min}$", True, "{:.3f}"),
    "m0_pct":         (r"$M_0$ (\%)", True, "{:.1f}"),
    "m1_pct":         (r"$M_1$ (\%)", False, "{:.1f}"),
    "ens_auc":        (r"MIA AUC", False, "{:.3f}"),
    "ens_max_auc":    (r"MIA AUC$_{\max}$", False, "{:.3f}"),
    "ens_adv":        (r"MIA adv.", False, "{:.3f}"),
    "ens_tpr01":      (r"TPR@1\%", False, "{:.3f}"),
    "cfd_auc":        (r"cf-dist. AUC", False, "{:.3f}"),
    "cfd_adv":        (r"cf-dist. adv.", False, "{:.3f}"),
    "cfd_tpr01":      (r"cf-dist. TPR@1\%", False, "{:.3f}"),
}
TABLE_COLUMNS = ("validity_pct", "proximity", "avg_dist_knn", "min_dist_train",
                 "m0_pct", "m1_pct", "ens_auc", "ens_max_auc", "ens_tpr01")
CFDIST_COLUMNS = ("validity_pct", "proximity", "cfd_auc", "cfd_tpr01")
ATTACK_PREFIXES = ("ens_", "cfd_")
PLAIN = {"validity_pct": "Validity %", "coverage_pct": "Coverage %", "proximity": "d_prox",
         "avg_dist_knn": "d_plaus", "sparsity": "Sparsity", "min_dist_train": "d_min",
         "m0_pct": "M_0 %", "m1_pct": "M_1 %", "ens_auc": "MIA AUC",
         "ens_max_auc": "MIA AUC max", "ens_adv": "MIA adv.", "ens_tpr01": "TPR@1%",
         "cfd_auc": "cf-dist. AUC", "cfd_adv": "cf-dist. adv.",
         "cfd_tpr01": "cf-dist. TPR@1%"}

#: (utility on x, privacy on y) for the Pareto panels.
#: Validity is ~100% for almost every run, so it would collapse a panel onto
#: one vertical line; the attack is plotted against d_prox instead.
PARETO_PAIRS = (("proximity", "min_dist_train"),
                ("avg_dist_knn", "m0_pct"),
                ("proximity", "ens_adv"))

MODES = {"nice": "NICE", "per_query": "per query",
         "total_basic": "total (basic)", "total_zcdp": "total (zCDP)",
         "pred_basic": "predictive (basic)", "pred_zcdp": "predictive (zCDP)"}
#: predictive runs: radius, zCDP tag, and the planned rate PR when it is not 0.5
PRED = re.compile(r"dp_nice_pred([0-9.]+)_q\d+(_zcdp)?(?:_pr([0-9.]+))?")


# =========================================================================
def mode_of(method: str) -> str:
    if method == "nice":
        return "nice"
    if method == "dp_nice":
        return "per_query"
    if re.fullmatch(r"dp_nice_q\d+_zcdp", method):
        return "total_zcdp"
    if re.fullmatch(r"dp_nice_q\d+", method):
        return "total_basic"
    m = PRED.fullmatch(method)
    if m:
        return "pred_zcdp" if m[2] else "pred_basic"
    return "other"


def _label_part(value: Optional[float], integer: bool = False) -> str:
    if value is None:
        return artifacts.NO_VALUE
    return str(int(value)) if integer else str(float(value))


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        print(f"  ! unreadable {path}", file=sys.stderr)
        return None


def _ok(x) -> bool:
    return x is not None and x == x


#: the ensemble scores run_ensemble_mia.py records (ensemble_mia's set)
ENSEMBLES = (["mean", "median", "q25", "q75", "iqr", "max", "min", "range",
              "majority_vote_median"] + [f"majority_vote_{p}" for p in range(90, 99)])
DEFAULT_ENSEMBLE = "majority_vote_median"


def _ensemble_runs(mia_dir: Path, ds: str, model: str, label: str,
                   attack_size: int) -> List[Dict[str, Any]]:
    out = []
    for path in sorted((mia_dir / ds / model).glob(
            f"seed_*/ensemble_{label}_a{attack_size}.json")):
        r = _read(path)
        if r and r.get("results"):
            out.append(r)
    return out


def pick_ensemble(mia_dir: Path, ds: str, model: str, attack_size: int) -> str:
    """The ensemble score with the highest NICE AUC (mean over seeds).

    Chosen once per (dataset, model) on NICE -- the non-private baseline -- and
    then reported for every DP-NICE configuration too, so all rows of a table
    or Pareto plot are measured by the same attack.
    """
    runs = _ensemble_runs(mia_dir, ds, model, "nice", attack_size)
    best, best_auc = DEFAULT_ENSEMBLE, -1.0
    for name in ENSEMBLES:
        aucs = [r["results"][name]["auc_roc"] for r in runs
                if name in r["results"] and _ok(r["results"][name].get("auc_roc"))]
        if aucs and np.mean(aucs) > best_auc:
            best, best_auc = name, float(np.mean(aucs))
    return best


def attack_metrics(mia_dir: Path, ds: str, model: str, label: str,
                   attack_size: int, ensemble: str = DEFAULT_ENSEMBLE) -> Dict[str, List[float]]:
    """Both attacks' numbers for one configuration, one value per seed."""
    out: Dict[str, List[float]] = {name: [] for name in METRICS
                                   if name.startswith(ATTACK_PREFIXES)}
    base = mia_dir / ds / model
    for r in _ensemble_runs(mia_dir, ds, model, label, attack_size):
        e = r["results"].get(ensemble, {})
        if not _ok(e.get("auc_roc")):
            continue
        out["ens_auc"].append(float(e["auc_roc"]))
        out["ens_adv"].append(2.0 * abs(float(e["auc_roc"]) - 0.5))
        if _ok(e.get("tpr_at_fpr_0.01")):
            out["ens_tpr01"].append(float(e["tpr_at_fpr_0.01"]))
        h = r.get("headline", {})
        if _ok(h.get("strongest_auc")):
            out["ens_max_auc"].append(float(h["strongest_auc"]))
    for path in sorted(base.glob(f"seed_*/cfdist_{label}.json")):
        r = _read(path) or {}
        if not _ok(r.get("auc")):
            continue
        out["cfd_auc"].append(float(r["auc"]))
        out["cfd_adv"].append(2.0 * abs(float(r["auc"]) - 0.5))
        if _ok(r.get("tpr@fpr0.01")):
            out["cfd_tpr01"].append(float(r["tpr@fpr0.01"]))
    return out


def mechanism_cap(entry: Dict[str, Any]) -> Optional[int]:
    """H, the cap on mechanism runs. v1 total-manager entries predate the
    field; for them H = max_queries (the total manager runs the mechanism for
    every query up to Q), which is what the current code records."""
    if entry.get("mechanism_cap") is not None:
        return int(entry["mechanism_cap"])
    if entry.get("budget_mode") == "total" and entry.get("max_queries") is not None:
        return int(entry["max_queries"])
    return None


def manager_diagnostics(entry: Dict[str, Any], prov_path: Path) -> Dict[str, Any]:
    """How a total / predictive run answered its queries (one seed).

    Shares of the Q queries answered by the mechanism, by prediction (free
    cache test), from the cache after the cap H was spent (stale), or not at
    all (empty cache or error); and the query at which the H-th mechanism run
    happened (None: the cap was never reached). Read from the summary
    (``answer_sources``, ``budget_exhausted_at``, written since v2); for runs
    that predate them (copied from v1), from the per-query provenance file;
    failing that, from the summary's counters, without the exhaustion point.
    """
    if entry.get("budget_mode") not in ("total", "predictive"):
        return {}
    Q = int(entry.get("n_instances") or entry.get("instance_num") or 0)
    H = mechanism_cap(entry)
    src, exhausted, how = entry.get("answer_sources"), entry.get("budget_exhausted_at"), "summary"
    if src is None and prov_path.exists():
        df = pd.read_csv(prov_path, usecols=["call", "answer_source", "role"])
        q = df[df["role"] == "query"].drop_duplicates("call").sort_values("call")
        src = q["answer_source"].fillna("error").value_counts().to_dict()
        mech = q[q["answer_source"] == "mechanism"]
        exhausted = int(mech["call"].iloc[int(H) - 1]) if H and len(mech) >= int(H) else None
        how = "provenance"
    elif src is None:
        src = {"mechanism": entry.get("queries_answered") or 0,
               "prediction": entry.get("n_predicted") or 0,
               "cache": entry.get("n_cache_fallback") or 0}
        how = "counters"
    if not Q:
        return {}
    known = sum(int(src.get(k, 0)) for k in ("mechanism", "prediction", "cache"))
    return {"mech_share": src.get("mechanism", 0) / Q,
            "pred_share": src.get("prediction", 0) / Q,
            "stale_share": src.get("cache", 0) / Q,
            "noanswer_share": (Q - known) / Q,
            "exhausted_at": exhausted, "diag_source": how}


def read_manifest(path: Optional[Path]) -> set:
    """(dataset, model, seed, label) of every run imported from v1."""
    if path is None or not path.exists():
        return set()
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m = m[(m["kind"] == "cf") & m["status"].isin(["copied", "already"]) & (m["mode"] == "execute")]
    return {(r.dataset, r.model, int(r.seed), r.label) for r in m.itertuples()}


def collect(datasets, models, artifact_dir: Path, mia_dir: Path,
            attack_size: int = 500, manifest: Optional[Path] = None) -> pd.DataFrame:
    imported = read_manifest(manifest)
    rows = []
    for ds in datasets:
        for model in models:
            try:
                summaries = make_table.find_summaries(ds, model, artifact_dir, None)
            except SystemExit:
                continue
            ensemble = pick_ensemble(mia_dir, ds, model, attack_size)
            print(f"{ds}/{model}: {len(summaries)} seed(s); MIA ensemble = {ensemble} "
                  "(highest NICE AUC)")
            for key, entries in make_table.load_entries(summaries, strict=False).items():
                method, eps, k, split = key
                derived = [make_table.derive(e) for e in entries]
                row: Dict[str, Any] = {
                    "dataset": ds, "model": model, "method": method,
                    "mode": mode_of(method), "epsilon": eps, "k": k, "split": split,
                    "n_seeds": len(entries),
                    "accounting": entries[0].get("accounting"),
                    "epsilon_per_query": _mean([e.get("epsilon_per_query") for e in entries]),
                    "run_epsilon": _mean([e.get("run_epsilon") for e in entries]),
                    "ens_name": ensemble,
                    "radius": entries[0].get("prediction_radius_r"),
                    "pr": entries[0].get("prediction_rate"),
                    "mechanism_cap": mechanism_cap(entries[0]),
                }
                for name in METRICS:
                    if name.startswith(ATTACK_PREFIXES):
                        continue
                    _put(row, name, [d.get(name) for d in derived])
                label = artifacts.combination_label(
                    method, _label_part(eps), _label_part(k, integer=True),
                    _label_part(split) if method != "nice" else artifacts.NO_VALUE)
                # Budget manager: realised routes, as means over seeds.
                diags = [manager_diagnostics(e, artifacts.artifact_root(artifact_dir)
                                             / f"seed_{e['seed']}" / ds / model
                                             / "cf_provenance" / f"{label}.csv")
                         for e in entries]
                if any(diags):
                    for name in ("mech_share", "pred_share", "stale_share", "noanswer_share"):
                        _put(row, name, [d.get(name) for d in diags])
                    hit = [d["exhausted_at"] for d in diags if d.get("exhausted_at") is not None]
                    row["exhausted_at"] = float(np.mean(hit)) if hit else float("nan")
                    row["exhausted_seeds"] = len(hit)
                    row["diag_source"] = "/".join(sorted({d["diag_source"] for d in diags if d}))
                if imported:
                    n_imp = sum((ds, model, int(e["seed"]), label) in imported for e in entries)
                    row["origin"] = ("v1-copied" if n_imp == len(entries) else
                                     "v2-run" if n_imp == 0 else f"mixed ({n_imp}/{len(entries)} copied)")
                attacks = attack_metrics(mia_dir, ds, model, label, attack_size, ensemble)
                for name, values in attacks.items():
                    _put(row, name, values)
                row["ens_n_seeds"] = len(attacks["ens_auc"])
                row["cfd_n_seeds"] = len(attacks["cfd_auc"])
                rows.append(row)
    return pd.DataFrame(rows)


def _mean(values) -> float:
    v = np.array([x for x in values if x is not None], dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else float("nan")


def _put(row: Dict[str, Any], name: str, values) -> None:
    v = np.array([x for x in values if x is not None], dtype=float)
    v = v[~np.isnan(v)]
    row[name] = float(v.mean()) if v.size else float("nan")
    row[f"{name}_std"] = float(v.std(ddof=0)) if v.size else float("nan")


# =========================================================================
def _sort(frame: pd.DataFrame) -> pd.DataFrame:
    order = {"nice": 0, "per_query": 1, "total_basic": 2, "total_zcdp": 3,
             "pred_basic": 4, "pred_zcdp": 5, "other": 6}
    radius = frame["method"].map(lambda m: float(PRED.fullmatch(m)[1]) if PRED.fullmatch(m) else -1.0)
    return frame.assign(_m=frame["mode"].map(order), _r=radius).sort_values(
        ["_m", "_r", "epsilon", "k"], na_position="first").drop(columns=["_m", "_r"])


def _cell(row, name: str, latex: bool) -> str:
    mean, std = row.get(name), row.get(f"{name}_std")
    if mean is None or mean != mean:
        return "--" if latex else "–"
    fmt = METRICS[name][2]
    if std is None or std != std or std == 0:
        return fmt.format(mean)
    return (f"{fmt.format(mean)} $\\pm$ {fmt.format(std)}" if latex
            else f"{fmt.format(mean)} ± {fmt.format(std)}")


def write_tables(frame: pd.DataFrame, out: Path, split: float,
                 attack_size: int = 500) -> List[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for (ds, model), block in frame.groupby(["dataset", "model"], sort=False):
        at_split = block[(block["mode"] == "nice") | np.isclose(block["split"].astype(float), split)]
        cols = [c for c in TABLE_COLUMNS if c in block and block[c].notna().any()]
        for suffix, modes in (("", ("nice", "per_query")),
                              ("_total", ("nice", "total_basic", "total_zcdp",
                                          "pred_basic", "pred_zcdp"))):
            part = _sort(at_split[at_split["mode"].isin(modes)])
            if part["mode"].eq("nice").all():
                continue
            name = f"{ds}_{model}{suffix}"
            ens = block["ens_name"].iloc[0] if "ens_name" in block else None
            written += [_latex(part, cols, out / f"{name}.tex", ds, model, split, suffix, attack_size, ens),
                        _markdown(part, cols, out / f"{name}.md", ds, model, split, suffix)]
        # Appendix: the cf-distance attack, only where it was run.
        if "cfd_auc" in block and block["cfd_auc"].notna().any():
            part = _sort(block[block["cfd_auc"].notna()])
            cols = [c for c in CFDIST_COLUMNS if part[c].notna().any()]
            name = f"{ds}_{model}_cfdist"
            written += [_latex(part, cols, out / f"{name}.tex", ds, model, None, "_cfdist", attack_size),
                        _markdown(part, cols, out / f"{name}.md", ds, model, None, "_cfdist")]
    return written


def _arrow(name: str, latex: bool) -> str:
    up = METRICS[name][1]
    return (r" $\uparrow$" if up else r" $\downarrow$") if latex else (" ↑" if up else " ↓")


def _setting(row, latex: bool, with_split: bool = False) -> List[str]:
    mode = row["mode"]
    eps = "--" if row["epsilon"] != row["epsilon"] or row["epsilon"] is None else f"{row['epsilon']:g}"
    k = "--" if row["k"] != row["k"] or row["k"] is None else f"{int(row['k'])}"
    name = {"nice": r"\textsc{Nice}" if latex else "NICE",
            "per_query": r"\textsc{Dp-nice}" if latex else "DP-NICE",
            "total_basic": (r"\textsc{Dp-nice} (basic)" if latex else "DP-NICE total, basic"),
            "total_zcdp": (r"\textsc{Dp-nice} (zCDP)" if latex else "DP-NICE total, zCDP")}.get(mode, row["method"])
    pred = PRED.fullmatch(str(row["method"]))
    if pred:
        acc = "zCDP" if pred[2] else "basic"
        name = (rf"\textsc{{Dp-nice}} pred.\ $r{{=}}{pred[1]}$ ({acc})" if latex
                else f"DP-NICE predictive r={pred[1]}, {acc}")
    if not with_split:
        return [name, eps, k]
    split = "--" if row["mode"] == "nice" or row["split"] != row["split"] else f"{row['split']:g}"
    return [name, eps, k, split]


def _caption(ds, model, split, suffix, attack_size, ens=None) -> str:
    if suffix == "_cfdist":
        return (f"{ds} / {model}: counterfactual-distance MIA (Pawelczyk et al.), "
                "500 members and 500 non-members per seed. Mean $\\pm$ std over seeds; "
                "AUC 0.5 = no signal.")
    what = ("per-query budget $\\varepsilon$ per explanation" if not suffix else
            "total budget $\\varepsilon$ for the whole run of $Q$ explanations")
    return (f"{ds} / {model}: {what}, split {split:g}. Mean $\\pm$ std over seeds. "
            f"MIA = no-box ensemble attack on the released counterfactuals, "
            f"{attack_size} members vs {attack_size} non-members: the ensemble with the "
            "highest \\textsc{Nice} AUC, reported for every row, and the strongest single "
            "score chosen after the fact (AUC$_{\\max}$). AUC 0.5 = no signal."
            + (" Ensemble: \\texttt{" + ens.replace("_", "\\_") + "}." if ens else ""))


def _latex(part, cols, path: Path, ds, model, split, suffix, attack_size=500, ens=None) -> Path:
    with_split = suffix == "_cfdist"
    head = (["Method", r"$\varepsilon$", "$k$"] + (["split"] if with_split else [])
            + [METRICS[c][0] + _arrow(c, True) for c in cols])
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             rf"\caption{{{_caption(ds, model, split, suffix, attack_size, ens)}}}",
             rf"\label{{tab:dpnice_{ds}_{model}{suffix}}}",
             r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    last_mode = None
    for _, row in part.iterrows():
        if last_mode is not None and row["mode"] != last_mode:
            lines.append(r"\midrule")
        last_mode = row["mode"]
        lines.append(" & ".join(_setting(row, True, with_split) + [_cell(row, c, True) for c in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines))
    return path


def _markdown(part, cols, path: Path, ds, model, split, suffix) -> Path:
    with_split = suffix == "_cfdist"
    head = (["Method", "ε", "k"] + (["split"] if with_split else [])
            + [PLAIN[c] + _arrow(c, False) for c in cols])
    title = {"": f"per-query budget, split {split:g}" if split is not None else "",
             "_total": f"total budget over Q queries, split {split:g}" if split is not None else "",
             "_cfdist": "counterfactual-distance MIA (appendix)"}[suffix]
    lines = [f"### {ds} / {model} — {title}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, row in part.iterrows():
        lines.append("| " + " | ".join(_setting(row, False, with_split) + [_cell(row, c, False) for c in cols]) + " |")
    path.write_text("\n".join(lines) + "\n")
    return path


# =========================================================================
def pareto_mask(x: np.ndarray, y: np.ndarray, x_high: bool, y_high: bool) -> np.ndarray:
    """True where no other point is at least as good on both and better on one."""
    xs = x if x_high else -x
    ys = y if y_high else -y
    keep = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        dominated = (xs >= xs[i]) & (ys >= ys[i]) & ((xs > xs[i]) | (ys > ys[i]))
        keep[i] = not dominated.any()
    return keep


EPS_POSITION = {0.01: 0.0, 0.1: 0.25, 1.0: 0.5, 5.0: 0.72, 10.0: 0.9}
MARKERS = {"per_query": "o", "total_basic": "s", "total_zcdp": "^",
           "pred_basic": "D", "pred_zcdp": "v"}
BASELINE_COLOUR = "#D62728"


def _eps_colour(eps, cmap):
    if eps in EPS_POSITION:
        return cmap(EPS_POSITION[eps])
    return cmap(float(np.clip((np.log10(eps) + 2) / 3.2, 0, 0.9)))


def write_pareto(frame: pd.DataFrame, out: Path, formats: Sequence[str]) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7,
                         "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})
    cmap = plt.get_cmap("plasma")
    written = []
    for ds, block in frame.groupby("dataset", sort=False):
        models = [m for m in MODELS if m in set(block["model"])] + \
                 sorted(set(block["model"]) - set(MODELS))
        pairs = [p for p in PARETO_PAIRS if block[list(p)].notna().all(axis=1).any()]
        if not pairs:
            continue
        fig, axes = plt.subplots(len(models), len(pairs), squeeze=False,
                                 figsize=(2.4 * len(pairs), 2.1 * len(models)))
        fronts = []
        for r, model in enumerate(models):
            sub = block[block["model"] == model]
            for c, (xm, ym) in enumerate(pairs):
                ax = axes[r][c]
                pts = sub.dropna(subset=[xm, ym])
                dp = pts[pts["mode"].isin(MARKERS)]
                for mode, marker in MARKERS.items():
                    m = dp[dp["mode"] == mode]
                    ax.scatter(m[xm], m[ym], s=12, marker=marker, linewidths=0.3,
                               edgecolors="k", alpha=0.85,
                               c=[_eps_colour(e, cmap) for e in m["epsilon"]])
                if len(dp):
                    mask = pareto_mask(dp[xm].to_numpy(float), dp[ym].to_numpy(float),
                                       METRICS[xm][1], METRICS[ym][1])
                    front = dp[mask].sort_values(xm)
                    ax.step(front[xm], front[ym], where="post", color="0.2", lw=0.9,
                            zorder=1)
                    fronts.append(front.assign(x_metric=xm, y_metric=ym))
                nice = pts[pts["mode"] == "nice"]
                ax.scatter(nice[xm], nice[ym], s=60, marker="*", color=BASELINE_COLOUR,
                           edgecolors="k", linewidths=0.4, zorder=5)
                ax.set_xlabel(PLAIN[xm] + _arrow(xm, False))
                ax.set_ylabel(PLAIN[ym] + _arrow(ym, False))
                ax.grid(alpha=0.3, lw=0.4)
                if c == 0:
                    ax.set_title(model, loc="left", fontsize=8, fontweight="bold")
        handles = [Line2D([], [], marker="*", ls="", color=BASELINE_COLOUR, mec="k",
                          ms=9, label="NICE")]
        handles += [Line2D([], [], marker=mk, ls="", color="0.6", mec="k",
                           label=f"DP-NICE {MODES[mode]}") for mode, mk in MARKERS.items()
                    if (block["mode"] == mode).any()]
        handles += [Line2D([], [], marker="o", ls="", color=_eps_colour(e, cmap),
                           label=f"ε = {e:g}")
                    for e in sorted(block["epsilon"].dropna().unique())]
        handles.append(Line2D([], [], color="0.2", lw=0.9, label="Pareto front"))
        fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 6),
                   bbox_to_anchor=(0.5, 1.0 + 0.06 / max(len(models), 1)), frameon=False)
        fig.suptitle(ds, y=1.0 + 0.12 / max(len(models), 1), fontsize=9)
        fig.tight_layout()
        for fmt in formats:
            path = out / f"{ds}.{fmt}"
            fig.savefig(path)
            written.append(path)
        plt.close(fig)
        if fronts:
            keep = ["model", "x_metric", "y_metric", "method", "mode", "epsilon", "k",
                    "split"] + list(METRICS)
            f = pd.concat(fronts)
            f[[c for c in keep if c in f.columns]].to_csv(out / f"{ds}_front.csv", index=False)
            written.append(out / f"{ds}_front.csv")
    return written


# =========================================================================
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--artifact-dir", type=Path, default=REPO / "artifacts_tasks")
    p.add_argument("--mia-dir", type=Path, default=REPO / "mia_results")
    p.add_argument("--out", type=Path, default=REPO / "results_summary")
    p.add_argument("--ks", nargs="+", type=int, default=None,
                   help="keep only DP-NICE runs with these k (NICE is always kept, as the baseline); applies to the CSV, tables and Pareto plots. Use a separate --out to keep the full summary")
    p.add_argument("--split", type=float, default=0.75,
                   help="epsilon split shown in the tables (all splits are in the CSV "
                        "and on the Pareto plots)")
    p.add_argument("--attack-size", type=int, default=500,
                   help="ensemble MIA attack size reported (members = non-members)")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = p.parse_args(argv)

    frame = collect(args.datasets, args.models, args.artifact_dir, args.mia_dir,
                    args.attack_size)
    if frame.empty:
        raise SystemExit(f"no cf_summary files found under {args.artifact_dir}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ks is not None:
        keep = (frame["mode"] == "nice") | frame["k"].isin(args.ks)
        frame = frame[keep]
        print(f"kept k in {args.ks} (and NICE): {len(frame)} rows")
    frame = _sort(frame)
    frame.to_csv(args.out / "all_results.csv", index=False)
    print(f"\nall results   {args.out / 'all_results.csv'}  ({len(frame)} rows)")
    for path in write_tables(frame, args.out / "tables", args.split, args.attack_size):
        print(f"table         {path}")
    for path in write_pareto(frame, args.out / "pareto", args.formats):
        print(f"pareto        {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

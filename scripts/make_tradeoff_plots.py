"""Utility / privacy trends over eps_tot and the utility-privacy Pareto plane, per dataset x model.

    python scripts/make_tradeoff_plots.py --k 1        # also --k 3, --k 5
    python scripts/make_tradeoff_plots.py --k 1 --weights "coverage_pct=0.5,proximity=0.25,avg_dist_knn=0.25"

DP-NICE: predictive manager, zCDP, r* = 0.1, PR = 0.5, s* = 0.25 (as the paper
table), at the given k. NICE (non-private) is the reference in every panel.
For each dataset x model, three figures (PDF + PNG):

  <ds>_<model>_utility.*   Coverage, d_prox, d_plaus over eps (raw units)
  <ds>_<model>_privacy.*   d_min, Ensemble MIA AUC, Ensemble MIA TPR@1%FPR, AIA success
                           (AIA only where it exists: RF on adult, acs_income, compas)
  <ds>_<model>_tradeoff.*  (a) weighted utility and privacy scores over eps, NICE as
                           dashed lines; (b) the Pareto plane, NICE included

The trend figures leave out M_0, M_1 and the cf-distance MIA (as asked); the
scores use every privacy metric of the paper table (scripts/tradeoff_scores.py:
d_min, M_0, M_1, ensemble and cf-distance MIA AUC and TPR, AIA). Scores are
min-max normalised over NICE and DP-NICE at every k and eps of that dataset x
model, so the same point has the same score in every figure (and in
make_tradeoff_k_plots.py). Writes only into --out.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tradeoff_scores as ts  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EPS = [0.1, 1.0, 5.0, 10.0]
KS = [1, 3, 5]
NAMES = {"compas": "COMPAS", "heloc": "HELOC", "adult": "Adult",
         "acs_income": "ACS Income", "GiveMeSomeCredit": "GiveMeSomeCredit"}
# trend panels: (column, title, chance level or None)
UTILITY_PANELS = [("coverage_pct", "Coverage (%) ↑", None),
                  ("proximity", r"$d_{\mathrm{prox}}$ ↓", None),
                  ("avg_dist_knn", r"$d_{\mathrm{plaus}}$ ↓", None)]
PRIVACY_PANELS = [("min_dist_train", r"$d_{\min}$ ↑", None),
                  ("ens_auc", "Ensemble MIA AUC ↓", 0.5),
                  ("ens_tpr01", "Ensemble MIA TPR@1%FPR ↓", 0.01),
                  ("aia_all_success", "AIA success ↓", 0.5)]

BLUE, ORANGE, GREEN, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#666666", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.dpi": 200})


def setx(ax):
    ax.set_xscale("log")
    ax.set_xticks(EPS)
    ax.set_xticklabels([f"{e:g}" for e in EPS])
    ax.minorticks_off()
    ax.set_xlabel(r"$\varepsilon_{\mathrm{tot}}$")


def val(r, c):
    v = r.get(c)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def trend(ax, dp, nice, col, title, chance=None):
    y = dp[col].to_numpy(float)
    s = dp[col + "_std"].to_numpy(float) if col + "_std" in dp else np.zeros_like(y)
    ax.errorbar(EPS, y, yerr=s, color=BLUE, lw=2, marker="o", ms=5, capsize=2,
                elinewidth=1, label="DP-NICE")
    n = val(nice, col)
    ys = list(y + s) + list(y - s)
    if n is not None:
        ax.axhline(n, color=GREY, lw=1.5, ls="--", label="NICE")
        ys.append(n)
    if chance is not None:
        ax.axhline(chance, color="#aaaaaa", lw=1, ls=":", label="chance")
        ys.append(chance)
    lo, hi = np.nanmin(ys), np.nanmax(ys)
    pad = 0.08 * (hi - lo) if hi > lo else 0.05 * max(abs(hi), 1e-3)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(title, loc="left", color=INK)
    setx(ax)


def figure(panels, dp, nice, suptitle, path):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 0.4, 2.7), squeeze=False)
    for ax, (col, title, chance) in zip(axes[0], panels):
        trend(ax, dp, nice, col, title, chance)
    seen = {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen), loc="upper right", ncol=len(seen), frameon=False)
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}")
    plt.close(fig)


def candidates(f, sel, ds, model):
    """NICE + DP-NICE at every k and eps for one dataset x model, with k / eps columns."""
    nice = f[(f["mode"] == "nice") & (f["dataset"] == ds) & (f["model"] == model)]
    if len(nice) != 1:
        raise SystemExit(f"{ds} {model}: {len(nice)} NICE rows")
    parts = [nice.assign(kind="NICE", k=np.nan, epsilon=np.nan)]
    for k in KS:
        dp = sel[(sel["dataset"] == ds) & (sel["model"] == model) & (sel["k"] == k)]
        dp = dp.sort_values("epsilon")
        if list(dp["epsilon"]) != EPS:
            raise SystemExit(f"{ds} {model} k={k}: eps {list(dp['epsilon'])}, expected {EPS}")
        parts.append(dp.assign(kind="DP-NICE"))
    return pd.concat(parts, ignore_index=True)


def pareto_line(ax, pts):
    """Staircase through the Pareto points (x = S_P, y = S_U, both maximised)."""
    pts = pts.sort_values("S_P")
    xs, ys = [], []
    for x, y in zip(pts["S_P"], pts["S_U"]):
        if xs:
            xs.append(x); ys.append(ys[-1])
        xs.append(x); ys.append(y)
    ax.plot(xs, ys, color=INK, lw=1, ls="-", alpha=0.6, zorder=1, label="Pareto front")


def plane(ax, sc, ks, colors, marks, label_front=True, names=None):
    """Pareto plane of the candidates in sc (DP-NICE at ks, and NICE). ``names`` maps a
    k to its legend / label text (e.g. DPC rows carry k = their hidden width)."""
    names = names or {}
    nice = sc[sc["kind"] == "NICE"].iloc[0]
    pts = sc[(sc["kind"] == "NICE") | sc["k"].isin(ks)]
    front = pts[pts["pareto"]]
    pareto_line(ax, front)
    for k in ks:
        d = sc[sc["k"] == k]
        on = d["pareto"].to_numpy()
        lab = names.get(k, "DP-NICE" if len(ks) == 1 else f"k = {k}")
        ax.scatter(d["S_P"][~on], d["S_U"][~on], marker=marks[k], s=36, facecolor="white",
                   edgecolor=colors[k], lw=1.5, zorder=3, label=lab)
        ax.scatter(d["S_P"][on], d["S_U"][on], marker=marks[k], s=50, color=colors[k],
                   edgecolor=INK, lw=1, zorder=4, label=None if (~on).any() else lab)
    ax.scatter([nice["S_P"]], [nice["S_U"]], marker="^", s=70, color=GREY,
               edgecolor=INK if nice["pareto"] else "white", lw=1, zorder=4, label="NICE")
    if label_front:
        # one label per spot: front points closer than 0.06 share it ("k=5, ε=0.1/1/5")
        groups = []
        for _, r in front.sort_values("S_P").iterrows():
            for g in groups:
                if abs(g[0]["S_P"] - r["S_P"]) < 0.06 and abs(g[0]["S_U"] - r["S_U"]) < 0.06:
                    g.append(r); break
            else:
                groups.append([r])
        for i, g in enumerate(groups):
            parts = []
            if any(r["kind"] == "NICE" for r in g):
                parts.append("NICE")
            for k in ks:
                es = [f"{r['epsilon']:g}" for r in g if r["kind"] != "NICE" and r["k"] == k]
                if es:
                    tag = names[k] + ", " if k in names else ("" if len(ks) == 1 else f"k={k}, ")
                    parts.append(tag + "ε=" + "/".join(es))
            ax.annotate("\n".join(parts), (g[0]["S_P"], g[0]["S_U"]),
                        xytext=(7, 4 + 10 * (i % 2)), textcoords="offset points",
                        fontsize=7, color=INK2, va="bottom")
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("Privacy score $S_P$ ↑ (weighted)")
    ax.set_ylabel("Utility score $S_U$ ↑ (weighted)")


NORM_TEXT = {"minmax": "min-max over candidates, 1 = best candidate",
             "fixed": "fixed scale, 1 = best"}


def tradeoff(sc, k, wu, wp, suptitle, path, norm="minmax"):
    dp = sc[sc["k"] == k].sort_values("epsilon")
    nice = sc[sc["kind"] == "NICE"].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    a.axhline(nice["S_U"], color=BLUE, lw=1.3, ls="--", label="NICE utility score")
    a.axhline(nice["S_P"], color=ORANGE, lw=1.3, ls="--", label="NICE privacy score")
    a.plot(EPS, dp["S_U"], color=BLUE, lw=2, marker="o", ms=5, label="DP-NICE utility score $S_U$")
    a.plot(EPS, dp["S_P"], color=ORANGE, lw=2, marker="s", ms=5, label="DP-NICE privacy score $S_P$")
    a.set_ylim(-0.05, 1.1)
    a.set_title("(a) scores over $\\varepsilon_{\\mathrm{tot}}$ (" + NORM_TEXT[norm] + ")",
                loc="left", color=INK)
    setx(a)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7)
    plane(b, sc, [k], {k: BLUE}, {k: "o"})
    b.set_title("(b) Pareto plane (filled / outlined black = on the front)", loc="left", color=INK)
    b.legend(loc="lower left", frameon=False, fontsize=7)
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=10)
    fig.text(0.01, 0.01, f"normalisation: {norm}   weights - " + ts.weights_text(wu, wp),
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}")
    plt.close(fig)


def load(a):
    f = pd.read_csv(a.results)
    sel = f[(f["mode"] == "pred_zcdp") & (f["accounting"] == "zcdp")
            & np.isclose(f["radius"], a.radius) & np.isclose(f["pr"], a.pr)
            & np.isclose(f["split"], a.split)]
    return f, sel


def common_args(p):
    p.add_argument("--results", type=Path,
                   default=REPO / "results_v2/all_results.csv",
                   help="aggregate_results.py output (default: results_v2/all_results.csv, written by "
                        "aggregate_results.py --v2)")
    p.add_argument("--split", type=float, default=0.25)
    p.add_argument("--radius", type=float, default=0.1)
    p.add_argument("--pr", type=float, default=0.5)
    p.add_argument("--weights", default="",
                   help="metric weights, e.g. 'coverage_pct=0.5,proximity=0.25,avg_dist_knn=0.25,"
                        "min_dist_train=0.2,...'; a group none of whose metrics is named gets "
                        "equal weights; each group is rescaled to sum to 1")
    p.add_argument("--norm", choices=["minmax", "fixed"], default="minmax",
                   help="metric normalisation (scripts/tradeoff_scores.py)")


def score_rows(sc, ds, model, wu, wp):
    keep = ["kind", "k", "epsilon", "S_U", "S_P", "pareto"] + [c for c in sc if c.startswith("norm_")]
    out = sc[keep].assign(dataset=ds, model=model, weights=ts.weights_text(wu, wp))
    return out[["dataset", "model"] + keep + ["weights"]]


def default_out(norm, tail):
    return REPO / ("results/tradeoff_pareto"
                   + ("" if norm == "minmax" else "_" + norm) + "_" + tail)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    common_args(p)
    p.add_argument("--k", type=int, default=1, help="DP-NICE's k (1, 3 or 5)")
    p.add_argument("--out", type=Path, default=None,
                   help="default: results/tradeoff_pareto[_fixed]_k<k>")
    a = p.parse_args(argv)
    a.out = a.out or default_out(a.norm, f"k{a.k}")
    f, sel = load(a)
    w = ts.parse_weights(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (ds, model), _ in sel[sel["k"] == a.k].groupby(["dataset", "model"]):
        sc = candidates(f, sel, ds, model)
        sc, wu, wp = ts.scores(sc, w, w, norm=a.norm)
        dp = sc[sc["k"] == a.k].sort_values("epsilon")
        nice = sc[sc["kind"] == "NICE"].iloc[0].to_dict()
        title = (f"{NAMES.get(ds, ds)}, {model}: DP-NICE (predictive, zCDP"
                 + ("" if a.k == 1 else f", k = {a.k}") + ") vs NICE")
        stem = a.out / f"{ds}_{model}"
        figure(UTILITY_PANELS, dp, nice, title + " - utility", f"{stem}_utility")
        priv = [q for q in PRIVACY_PANELS if dp[q[0]].notna().all() and val(nice, q[0]) is not None]
        figure(priv, dp, nice, title + " - privacy", f"{stem}_privacy")
        sub = sc[(sc["kind"] == "NICE") | (sc["k"] == a.k)].copy()
        # the front among NICE and this k only (scores stay those of the full candidate set)
        u, pp = sub["S_U"].to_numpy(), sub["S_P"].to_numpy()
        sub["pareto"] = [not any(u[j] >= u[i] and pp[j] >= pp[i] and (u[j] > u[i] or pp[j] > pp[i])
                                 for j in range(len(sub)) if j != i) for i in range(len(sub))]
        tradeoff(sub, a.k, wu, wp, title + " - trade-off", f"{stem}_tradeoff", norm=a.norm)
        rows.append(score_rows(sub, ds, model, wu, wp))
    pd.concat(rows).to_csv(a.out / "scores.csv", index=False)
    print(f"{len(rows)} dataset x model pairs -> {a.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

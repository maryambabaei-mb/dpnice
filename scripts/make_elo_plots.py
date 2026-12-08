"""Elo ratings of the explanation methods: NICE, DP-NICE (k = 1, 3, 5) and DPC.

    python scripts/make_elo_plots.py --out results/elo

Players: NICE; DP-NICE (predictive, zCDP, s* = 0.25, r* = 0.1, PR = 0.5) at k = 1, 3, 5;
DPC (Yang et al., mechanism v2). DPC has no k and is labelled "DPC" only.

Matches: for every dataset x classifier x eps in {0.1, 1, 5, 10} x metric, every
pair of players plays one match on that metric. NICE has no eps and plays with
its single value at every eps. The better value wins, by the same rules as the
tables' bold / underline marks (scripts/make_paper_table.py: printed values are
compared, AUC is best closest to 0.5, otherwise by the column's arrow); equal
printed values are a draw. A metric missing for either player (the AIA outside
RF on Adult / ACS Income / COMPAS) is not played.

Ratings: Bradley-Terry maximum likelihood on the Elo scale,
    P(i beats j) = 1 / (1 + 10^((R_j - R_i) / 400)),
draws counted as half a win each, mean rating fixed at 1000. Unlike sequential
Elo this does not depend on the order of the matches. 95% intervals: bootstrap
(2000 resamples) over the dataset x classifier blocks, so they reflect how much
the ranking varies across datasets and classifiers.

Three groups of metrics: overall (all), utility (Coverage, d_prox, d_plaus) and
privacy (d_min, M_0, M_1, both MIAs' AUC and TPR@1%, AIA).

Writes only into --out (must not hold files yet):
  elo_methods.{pdf,png}       overall | utility | privacy, all classifiers
  elo_by_classifier.{pdf,png} the same per classifier (RF, NN, XGBoost)
  elo_ratings.csv             rating, 95% interval, matches, wins / draws / losses
  win_rates.csv               pairwise share of matches won (draw = 1/2), per group
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_table as mpt  # noqa: E402

REPO = mpt.REPO
PLAYERS = ["NICE", "DP-NICE k=1", "DP-NICE k=3", "DP-NICE k=5", "DPC"]
# Same colours and marker shapes as the Pareto planes (scripts/make_tradeoff_k_plots.py).
STYLE = {"NICE": ("#666666", "^"), "DP-NICE k=1": ("#257de0", "o"),
         "DP-NICE k=3": ("#f47230", "s"), "DP-NICE k=5": ("#00b894", "D"),
         "DPC": ("#7b4fd6", "P")}
INK, GRID = "#191919", "#e6e6e6"
UTIL = ["coverage_pct", "proximity", "avg_dist_knn"]
GROUPS = {"Overall": [c for c, _, _ in mpt.COLS], "Utility": UTIL,
          "Privacy": [c for c, _, _ in mpt.COLS if c not in UTIL]}
FMT = {c: f for c, _, f in mpt.COLS}
MODELS = ["RF", "NN", "XGBoost"]


def values(f: pd.DataFrame, a) -> pd.DataFrame:
    """One row per (dataset, model, eps, player) with every metric."""
    out = []
    for (ds, m), g in f.groupby(["dataset", "model"]):
        nice = g[g["mode"] == "nice"]
        if len(nice) != 1:
            continue
        for e in mpt.EPS:
            ev = float(e)
            rows = {"NICE": nice.iloc[0]}
            for k in (1, 3, 5):
                s = g[(g["mode"] == "pred_zcdp") & (g["accounting"] == "zcdp")
                      & np.isclose(g["split"].astype(float), a.split)
                      & np.isclose(g["radius"].astype(float), a.radius)
                      & np.isclose(g["pr"].astype(float), a.pr)
                      & np.isclose(g["k"].astype(float), k)
                      & np.isclose(g["epsilon"].astype(float), ev)]
                if len(s) != 1:
                    raise SystemExit(f"{ds} {m} eps={e} k={k}: {len(s)} rows")
                rows[f"DP-NICE k={k}"] = s.iloc[0]
            s = g[(g["mode"] == "dpc") & np.isclose(g["k"].astype(float), a.dpc_width)
                  & (g["epsilon"].astype(float) == ev)]
            if len(s) != 1:
                raise SystemExit(f"{ds} {m} DPC eps={e}: {len(s)} rows")
            rows["DPC"] = s.iloc[0]
            for p, r in rows.items():
                out.append({"dataset": ds, "model": m, "eps": e, "player": p,
                            **{c: mpt.num(r.get(c)) for c in GROUPS["Overall"]}})
    return pd.DataFrame(out)


def matches(v: pd.DataFrame, cols) -> pd.DataFrame:
    """Every pairwise match: (block, i, j, score of i in {1, 0.5, 0})."""
    out = []
    for (ds, m, e), g in v.groupby(["dataset", "model", "eps"]):
        g = g.set_index("player")
        for c in cols:
            for i, j in itertools.combinations(PLAYERS, 2):
                vi, vj = g.at[i, c], g.at[j, c]
                if vi is None or vj is None or pd.isna(vi) or pd.isna(vj):
                    continue
                gi = mpt.goodness(c, float(FMT[c].format(vi)))
                gj = mpt.goodness(c, float(FMT[c].format(vj)))
                out.append((f"{ds}|{m}", i, j, 1.0 if gi > gj else 0.5 if gi == gj else 0.0, c))
    return pd.DataFrame(out, columns=["block", "i", "j", "s", "metric"])


def bt_elo(mt: pd.DataFrame) -> np.ndarray:
    """Bradley-Terry MLE on the Elo scale, mean 1000 (small ridge keeps it finite)."""
    idx = {p: n for n, p in enumerate(PLAYERS)}
    I = mt["i"].map(idx).to_numpy(); J = mt["j"].map(idx).to_numpy(); S = mt["s"].to_numpy()
    c = math.log(10) / 400

    def nll(r):
        d = c * (r[I] - r[J])
        ll = S * -np.logaddexp(0, -d) + (1 - S) * -np.logaddexp(0, d)
        return -ll.sum() + 1e-6 * np.sum((r - r.mean()) ** 2)

    def grad(r):
        d = c * (r[I] - r[J]); p = 1 / (1 + np.exp(-d))
        g = np.zeros(len(PLAYERS)); w = c * (S - p)
        np.add.at(g, I, -w); np.add.at(g, J, w)
        return g + 2e-6 * (r - r.mean())

    r = minimize(nll, np.zeros(len(PLAYERS)), jac=grad, method="L-BFGS-B").x
    return r - r.mean() + 1000


def rate(mt: pd.DataFrame, n_boot: int, rng) -> pd.DataFrame:
    point = bt_elo(mt)
    blocks = mt["block"].unique()
    by = {b: g for b, g in mt.groupby("block")}
    boots = np.array([bt_elo(pd.concat([by[b] for b in rng.choice(blocks, len(blocks))]))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    rows = []
    for n, p in enumerate(PLAYERS):
        mine = mt[(mt.i == p) | (mt.j == p)]
        sc = np.where(mine.i == p, mine.s, 1 - mine.s)
        rows.append({"player": p, "elo": point[n], "lo": lo[n], "hi": hi[n],
                     "matches": len(mine), "wins": int((sc == 1).sum()),
                     "draws": int((sc == 0.5).sum()), "losses": int((sc == 0).sum())})
    return pd.DataFrame(rows)


def panel(ax, r: pd.DataFrame, title: str, xlim):
    r = r.set_index("player").loc[PLAYERS[::-1]]
    y = np.arange(len(r))
    ax.axvline(1000, color=GRID, lw=1, zorder=0)
    for yy, (p, row) in zip(y, r.iterrows()):
        col, mk = STYLE[p]
        ax.plot([row.lo, row.hi], [yy, yy], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([row.elo], [yy], marker=mk, s=46, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.text(row.hi + (xlim[1] - xlim[0]) * 0.02, yy, f"{row.elo:.0f}", va="center",
                fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(r.index, fontsize=8.5, color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(r) - 0.4)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.tick_params(axis="x", labelsize=7.5, colors="#555555", length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path,
                   default=REPO / "results_v2/all_results.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", type=float, default=0.25)
    p.add_argument("--radius", type=float, default=0.1)
    p.add_argument("--pr", type=float, default=0.5)
    p.add_argument("--dpc-width", type=int, default=8, help="which DPC release (never shown)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} already holds files; give a new --out (nothing is overwritten)")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    v = values(pd.read_csv(a.results, low_memory=False), a)

    ratings, wins, res = [], [], {}
    for scope in ["all"] + MODELS:
        vs = v if scope == "all" else v[v.model == scope]
        for gname, cols in GROUPS.items():
            mt = matches(vs, cols)
            r = rate(mt, a.n_boot, rng).assign(classifiers=scope, metrics=gname)
            res[(scope, gname)] = r; ratings.append(r)
            if scope == "all":
                for i, j in itertools.permutations(PLAYERS, 2):
                    m1 = mt[(mt.i == i) & (mt.j == j)]; m2 = mt[(mt.i == j) & (mt.j == i)]
                    s = np.concatenate([m1.s.to_numpy(), 1 - m2.s.to_numpy()])
                    wins.append({"metrics": gname, "player": i, "opponent": j,
                                 "win_rate": s.mean(), "matches": len(s)})
    pd.concat(ratings)[["classifiers", "metrics", "player", "elo", "lo", "hi", "matches",
                        "wins", "draws", "losses"]].round(1).to_csv(a.out / "elo_ratings.csv",
                                                                     index=False)
    pd.DataFrame(wins).round(3).to_csv(a.out / "win_rates.csv", index=False)

    allr = pd.concat(ratings)

    def glim(g):  # one x-range per metric group, shared by every classifier; room for labels
        r = allr[allr.metrics == g]
        lo, hi = r.lo.min(), r.hi.max()
        span = hi - lo
        return (math.floor((lo - 0.05 * span) / 50) * 50, math.ceil((hi + 0.18 * span) / 50) * 50)
    xlims = {g: glim(g) for g in GROUPS}
    n_blocks = v.groupby(["dataset", "model"]).ngroups

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), sharey=True, layout="constrained")
    for ax, g in zip(axes, GROUPS):
        panel(ax, res[("all", g)], f"{g} metrics", xlims[g])
    for ax in axes:
        ax.set_xlabel("Elo rating (95% bootstrap interval)", fontsize=8, color="#555555")
    fig.suptitle(f"Elo ratings of the explanation methods ({n_blocks} dataset × classifier pairs, "
                 "ε ∈ {0.1, 1, 5, 10})", fontsize=10, color=INK, x=0.01, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"elo_methods.{ext}", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10, 7.2), sharey=True, sharex="col", layout="constrained")
    for row, m in zip(axes, MODELS):
        for ax, g in zip(row, GROUPS):
            panel(ax, res[(m, g)], f"{m} · {g.lower()} metrics", xlims[g])
    for ax in axes[-1]:
        ax.set_xlabel("Elo rating (95% bootstrap interval)", fontsize=8, color="#555555")
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"elo_by_classifier.{ext}", dpi=300)
    plt.close(fig)
    print(pd.concat(ratings).round(0).to_string(index=False))
    print(f"-> {a.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""FINAL Pareto: NICE vs DP-NICE (k = 1, 3, 5) vs DPC, all privacy metrics against all
utility metrics, one figure per dataset (one row per model) plus one Pareto-plane
figure per dataset x model for the paper.

    python scripts/make_tradeoff_k_plots.py --norm fixed     # the paper's normalisation
    python scripts/make_tradeoff_k_plots.py --norm minmax
    python scripts/make_tradeoff_k_plots.py --weights "coverage_pct=0.5,proximity=0.25,avg_dist_knn=0.25"

Scores (scripts/tradeoff_scores.py): every utility metric (Coverage, d_prox,
d_plaus) -> S_U, every privacy metric of the paper table (d_min, M_0, M_1, ensemble
and cf-distance MIA AUC / TPR@1%FPR, AIA where every candidate has it) -> S_P,
weighted, each group's weights summing to 1. Candidates per dataset x model:
NICE, DP-NICE (predictive, zCDP, r*, PR, s*) at k = 1, 3, 5 x 4 eps, and DPC
(Yang et al., functional mechanism v2) at the same 4 eps (--no-dpc leaves it
out). DPC has no neighbour count k: it is labelled "DPC" everywhere and its k is
left empty in scores_k.csv. DPC at eps = inf (no noise) is not a private release
and is not a candidate (it is in the DPC tables). Under min-max normalisation
every candidate changes the others' scores (the ranges); the fixed scale does not
depend on the candidates.

Datasets and models are taken from the results (known ones first, in the paper's
order, then any new ones), so a new model gets its own row and plane figures.

Writes only into --out, which must not hold files yet:
  <dataset>_tradeoff_k.{pdf,png}      per model: S_U over eps, S_P over eps, Pareto plane
  planes/<dataset>_<model>_pareto.{pdf,png}   the Pareto plane alone, for the paper: drawn at
                                      print size (1.6 in, 8 pt text) so four fit one row at
                                      width=0.245\textwidth; no legend or eps labels
  planes/legend.{pdf,png}             the shared legend for a row of planes
  planes/legend.tex                   the same legend in LaTeX (TikZ), for under the figure
  planes/figure_<model>.tex           self-contained figure* of a model's planes (PNG file
                                      names only, legend inlined)
  planes/README.md                    normalisation and weights of every plane
  scores_k.csv                        every candidate's normalised metrics, S_U, S_P, front
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tradeoff_plots as mt  # noqa: E402
import tradeoff_scores as ts  # noqa: E402

plt = mt.plt
KCOL = {1: mt.BLUE, 3: mt.ORANGE, 5: mt.GREEN}      # categorical slots 1-3 (all-pairs safe)
KMARK = {1: "o", 3: "s", 5: "D"}
DPC_KEY = 0                      # internal key of the DPC family in the k column (never shown)
DPC_COL, DPC_MARK = "#7b4fd6", "P"
MODELS = ["RF", "NN", "XGBoost"]                     # known order; others follow
DATASETS = ["compas", "heloc", "adult", "acs_income", "GiveMeSomeCredit"]


def ordered(present, known):
    present = list(dict.fromkeys(present))
    return [x for x in known if x in present] + sorted(x for x in present if x not in known)


def dpc_rows(f, ds, model, width):
    """DPC at the four private eps of one dataset x model, as candidates."""
    e = pd.to_numeric(f["epsilon"], errors="coerce")
    d = f[(f["mode"] == "dpc") & (f["dataset"] == ds) & (f["model"] == model)
          & (pd.to_numeric(f["k"], errors="coerce") == width) & e.isin(mt.EPS)]
    d = d.assign(epsilon=e[d.index]).sort_values("epsilon")
    if list(d["epsilon"]) != mt.EPS:
        raise SystemExit(f"{ds} {model} DPC: eps {list(d['epsilon'])}, expected {mt.EPS}")
    return d.assign(kind="DPC", k=DPC_KEY)


def draw_plane(ax, sc, with_dpc):
    if with_dpc:
        mt.plane(ax, sc, mt.KS + [DPC_KEY], {**KCOL, DPC_KEY: DPC_COL},
                 {**KMARK, DPC_KEY: DPC_MARK}, names={DPC_KEY: "DPC"})
    else:
        mt.plane(ax, sc, mt.KS, KCOL, KMARK)


# Paper planes: drawn at their printed size so the text is true size. Four go in one
# row of the paper: \includegraphics[width=0.245\textwidth]{...} (6.5 in text width ->
# 1.6 in each). Every file has the same size and axes box, so the panels line up; the
# legend is one shared file (planes/legend.pdf) placed under the row.
PAPER_W, PAPER_H = 1.6, 1.62                                 # inches
PAPER_AX = (0.42 / PAPER_W, 0.30 / PAPER_H, 1.10 / PAPER_W, 1.13 / PAPER_H)
PAPER_RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2,
            "ytick.major.pad": 2, "axes.linewidth": 0.6}
NICE_MARK = "^"


def families(with_dpc):
    """(key in the k column, colour, marker, legend label) of each private family."""
    out = [(k, KCOL[k], KMARK[k], f"DP-NICE, $k={k}$") for k in mt.KS]
    return out + ([(DPC_KEY, DPC_COL, DPC_MARK, "DPC")] if with_dpc else [])


def x_from(scs) -> float:
    """Left end of the S_P axis shared by every paper plane of one run: the lowest S_P
    of any candidate, rounded down to 0.1, so all planes keep one scale."""
    return float(np.floor(min(sc["S_P"].min() for sc in scs) * 10) / 10)


def plane_figure(sc, ds, model, with_dpc, path: Path, x0: float = 0.0):
    """The Pareto plane of one dataset x model on its own, at paper size (see PAPER_W);
    the S_P axis runs from x0 (see x_from) to 1."""
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(PAPER_W, PAPER_H))
        ax = fig.add_axes(PAPER_AX)
        front = sc[sc["pareto"]].sort_values("S_P")
        xs, ys = [], []
        for x, y in zip(front["S_P"], front["S_U"]):          # staircase through the front
            if xs:
                xs.append(x); ys.append(ys[-1])
            xs.append(x); ys.append(y)
        ax.plot(xs, ys, color=mt.INK, lw=0.8, alpha=0.6, zorder=1)
        for key, col, mk, _ in families(with_dpc):
            d = sc[(sc["kind"] != "NICE") & (sc["k"] == key)]
            on = d["pareto"].to_numpy(bool)
            ax.scatter(d["S_P"][~on], d["S_U"][~on], marker=mk, s=14, facecolor="white",
                       edgecolor=col, lw=0.9, zorder=3)
            ax.scatter(d["S_P"][on], d["S_U"][on], marker=mk, s=20, color=col,
                       edgecolor=mt.INK, lw=0.6, zorder=4)
        nice = sc[sc["kind"] == "NICE"].iloc[0]
        ax.scatter([nice["S_P"]], [nice["S_U"]], marker=NICE_MARK, s=26, color=mt.GREY,
                   edgecolor=mt.INK if nice["pareto"] else "white", lw=0.6, zorder=4)
        pad = 0.05 * (1 - x0)
        ax.set_xlim(x0 - pad, 1 + pad)
        ax.set_ylim(-0.05, 1.05)
        xt = [x0, (x0 + 1) / 2, 1]
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{v:g}" for v in xt])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlabel("Privacy score $S_P$", labelpad=1.5)
        ax.set_ylabel("Utility score $S_U$", labelpad=1.5)
        title = ax.set_title(f"{mt.NAMES.get(ds, ds)}, {model}", color=mt.INK, pad=3)
        # A title wider than the panel (e.g. "GiveMeSomeCredit, XGBoost") is shrunk to fit;
        # titles that fit keep the standard size, so those planes are unchanged.
        renderer = fig.canvas.get_renderer()
        for _ in range(20):
            bb = title.get_window_extent(renderer)
            if bb.x0 >= 0 and bb.x1 <= fig.bbox.width:
                break
            title.set_fontsize(title.get_fontsize() - 0.25)
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", dpi=300)            # fixed size: no tight bbox
        plt.close(fig)


def legend_tex(with_dpc, path: Path = None) -> str:
    """The planes' legend as LaTeX (TikZ markers in the plots' colours and shapes), to be
    \\input under the figure so its text is set in the paper's own font."""
    shapes = {   # TikZ path of each marker, centred on (0,0), in pt
        "o": "(0,0) circle (2.3pt)",
        "s": "(-2.1pt,-2.1pt) rectangle (2.1pt,2.1pt)",
        "D": "(0,2.8pt) -- (2.8pt,0) -- (0,-2.8pt) -- (-2.8pt,0) -- cycle",
        "P": ("(-1pt,3pt) -- (1pt,3pt) -- (1pt,1pt) -- (3pt,1pt) -- (3pt,-1pt) -- (1pt,-1pt)"
              " -- (1pt,-3pt) -- (-1pt,-3pt) -- (-1pt,-1pt) -- (-3pt,-1pt) -- (-3pt,1pt)"
              " -- (-1pt,1pt) -- cycle"),
        "^": "(-2.9pt,-2.3pt) -- (2.9pt,-2.3pt) -- (0,2.7pt) -- cycle",
    }
    colours = {"plnice": mt.GREY, "plink": mt.INK}
    items = [r"\tikz[baseline=-0.6ex]\fill[plnice] " + shapes[NICE_MARK] + ";~NICE"]
    for i, (_, col, mk, lab) in enumerate(families(with_dpc)):
        colours[f"plc{i}"] = col
        items.append(r"\tikz[baseline=-0.6ex]\draw[plc%d, line width=0.9pt, fill=white] %s;~%s"
                     % (i, shapes[mk], lab))
    marks = [r"\tikz[baseline=-0.6ex]\draw[plink, line width=0.6pt, fill=plnice] "
              + shapes["o"] + ";~filled: on the Pareto front",
              r"\tikz[baseline=-0.6ex]\draw[plink, draw opacity=0.6, line width=0.8pt] "
              "(0,0) -- (14pt,0);~Pareto front"]
    eps = ", ".join(f"{e:g}" for e in mt.EPS)
    lines = [r"\begingroup\small"]
    lines += [r"\definecolor{%s}{HTML}{%s}" % (n, c.lstrip("#").upper())
              for n, c in colours.items()]
    lines += [r"\par\centering",
              r"\quad".join(r"\mbox{" + it + "}" for it in items) + r"\par",
              r"\vspace{2pt}" + r"\quad".join(r"\mbox{" + it + "}" for it in marks)
              + r"\quad\mbox{each private method at "
              + rf"$\varepsilon\in\{{{eps}\}}$}}\par",
              r"\endgroup"]
    body = "\n".join(lines) + "\n"
    if path is not None:
        path.write_text(
            "% Legend of the Pareto planes, generated by scripts/make_tradeoff_k_plots.py.\n"
            "% Needs \\usepackage{tikz} (and xcolor). Use inside the figure, under the planes:\n"
            "%   \\input{<this folder>/legend.tex}\n" + body)
    return body


def figure_tex(with_dpc, model, datasets, norm, path: Path):
    """A self-contained figure* of one model's planes: the PNGs by bare file name (put
    them next to the .tex, or set \\graphicspath), four per row, legend inlined."""
    files = [f"{ds}_{model}_pareto.png" for ds in datasets]
    rows = [files[i:i + 4] for i in range(0, len(files), 4)]
    body = []
    for j, row in enumerate(rows):
        cells = [r"\includegraphics[width=0.245\textwidth]{" + f + "}" for f in row]
        if len(row) < 4:
            cells.append(r"\mbox{}")
        body.append(r"\hfill".join(cells) + (r"\\[2pt]" if j < len(rows) - 1 else r"\\[4pt]"))
    eps = ", ".join(f"{e:g}" for e in mt.EPS)
    who = r"NICE, DP-NICE at $k\in\{1,3,5\}$" + (" and DPC" if with_dpc else "")
    norm_txt = {"fixed": "fixed-scale normalisation", "minmax": "min-max normalisation"}[norm]
    caption = (rf"Utility score $S_U$ against privacy score $S_P$ ({norm_txt}, equal weights) "
               rf"for {who}, each private method at $\varepsilon\in\{{{eps}\}}$, {model} model. "
               r"Filled markers with a black outline are on the Pareto front; points of one "
               r"method at different $\varepsilon$ largely overlap. The $S_P$ axis has the same "
               r"range in every panel.")
    path.write_text("\n".join([
        "% Generated by scripts/make_tradeoff_k_plots.py. Self-contained: needs only the PNGs",
        "% listed below in the same folder as this file (or on \\graphicspath), and",
        "% \\usepackage{graphicx,xcolor,tikz}. Use with \\input{" + path.name + "}.",
        "% Planes are drawn at print size (8 pt text): four per row at 0.245\\textwidth.",
        *[f"%   {f}" for f in files],
        r"\begin{figure*}[t]", r"\centering", *body, legend_tex(with_dpc).rstrip(),
        r"\caption{" + caption + "}", r"\label{fig:pareto-" + model.lower() + "}",
        r"\end{figure*}", ""]))


def legend_figure(with_dpc, path: Path):
    """One legend strip for a row of four paper planes (width of the row)."""
    L = plt.Line2D
    hs = [L([], [], marker=NICE_MARK, ls="", ms=6, color=mt.GREY, mec="white")]
    ls = ["NICE"]
    for _, col, mk, lab in families(with_dpc):
        hs.append(L([], [], marker=mk, ls="", ms=4.5, mfc="white", mec=col, mew=0.9))
        ls.append(lab)
    hs += [L([], [], marker="o", ls="", ms=4.5, color="#999999", mec=mt.INK, mew=0.6),
           L([], [], color=mt.INK, lw=0.8, alpha=0.6)]
    ls += ["filled: on the Pareto front", "Pareto front"]
    with plt.rc_context(PAPER_RC):
        fig = plt.figure(figsize=(4 * PAPER_W, 0.42))
        fig.legend(hs, ls, loc="center", ncol=4, frameon=False, handletextpad=0.3,
                   columnspacing=1.2, borderaxespad=0)
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", dpi=300)
        plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    mt.common_args(p)
    p.add_argument("--out", type=Path, default=None,
                   help="default: results/pareto/<norm>")
    p.add_argument("--no-dpc", action="store_true", help="leave DPC out of the candidates")
    p.add_argument("--dpc-width", type=int, default=8,
                   help="which DPC release to read (its hidden width; never shown)")
    a = p.parse_args(argv)
    with_dpc = not a.no_dpc
    a.out = a.out or mt.REPO / "results" / "pareto" / a.norm
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} already holds files; give a new --out (nothing is overwritten)")
    f, sel = mt.load(a)
    w = ts.parse_weights(a.weights)
    (a.out / "planes").mkdir(parents=True, exist_ok=True)
    rows, readme, planes = [], [], []
    for ds in ordered(sel["dataset"], DATASETS):
        models = ordered(sel.loc[sel["dataset"] == ds, "model"], MODELS)
        fig, axes = plt.subplots(len(models), 3, figsize=(13.5, 3.5 * len(models) + 0.9),
                                 squeeze=False)
        notes = []
        for row, model in zip(axes, models):
            cands = mt.candidates(f, sel, ds, model)
            if with_dpc:
                cands = pd.concat([cands, dpc_rows(f, ds, model, a.dpc_width)], ignore_index=True)
            sc, wu, wp = ts.scores(cands, w, w, norm=a.norm)
            out = mt.score_rows(sc, ds, model, wu, wp)
            out.loc[out["kind"] == "DPC", "k"] = np.nan          # DPC has no k
            rows.append(out)
            notes.append(f"{model} - " + ts.weights_text(wu, wp))
            nice = sc[sc["kind"] == "NICE"].iloc[0]
            aU, aP, aX = row
            for ax, col, title in ((aU, "S_U", "utility score $S_U$ ↑"),
                                   (aP, "S_P", "privacy score $S_P$ ↑")):
                ax.axhline(nice[col], color=mt.GREY, lw=1.5, ls="--", label="NICE")
                for k in mt.KS:
                    d = sc[(sc["kind"] == "DP-NICE") & (sc["k"] == k)].sort_values("epsilon")
                    ax.plot(mt.EPS, d[col], color=KCOL[k], lw=2, marker=KMARK[k], ms=5,
                            label=f"k = {k}")
                if with_dpc:
                    d = sc[sc["kind"] == "DPC"].sort_values("epsilon")
                    ax.plot(mt.EPS, d[col], color=DPC_COL, lw=2, ls="-.", marker=DPC_MARK,
                            ms=6, label="DPC")
                ax.set_ylim(-0.05, 1.1)
                ax.set_title(f"{model}: {title}", loc="left", color=mt.INK, fontsize=8.5)
                mt.setx(ax)
            draw_plane(aX, sc, with_dpc)
            aX.set_title(f"{model}: Pareto plane (black outline = on the front)", loc="left",
                         color=mt.INK, fontsize=8.5)
            stem = f"{ds}_{model}_pareto"
            planes.append((sc, ds, model, a.out / "planes" / stem))
            readme.append(f"- `{stem}.pdf/.png` - {mt.NAMES.get(ds, ds)}, {model}: "
                          + ts.weights_text(wu, wp))
        h, l = axes[0][0].get_legend_handles_labels()
        h += [plt.Line2D([], [], marker="^", color=mt.GREY, ls="", ms=8),
              plt.Line2D([], [], color=mt.INK, lw=1, alpha=0.6)]
        l += ["NICE (Pareto plane)", "Pareto front"]
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 0.025))
        uniq = list(dict.fromkeys(n.split(" - ", 1)[1] for n in notes))
        wtxt = f"normalisation: {a.norm} ({mt.NORM_TEXT[a.norm]})   " + (
            "weights (all models) - " + uniq[0] if len(uniq) == 1
            else "weights - " + "\n".join(notes))
        fig.text(0.01, 0.005, wtxt, fontsize=6.5, color=mt.INK2)
        fig.suptitle(f"{mt.NAMES.get(ds, ds)}: DP-NICE (predictive, zCDP) at k = 1, 3, 5 vs NICE"
                     + (" and DPC" if with_dpc else "")
                     + " - weighted utility / privacy trade-off", x=0.01, ha="left", color=mt.INK,
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.06, 1, 0.96))
        for ext in ("pdf", "png"):
            fig.savefig(a.out / f"{ds}_tradeoff_k.{ext}")
        plt.close(fig)
    x0 = x_from(sc for sc, *_ in planes)
    for sc, ds, model, path in planes:
        plane_figure(sc, ds, model, with_dpc, path, x0)
    legend_figure(with_dpc, a.out / "planes" / "legend")
    legend_tex(with_dpc, a.out / "planes" / "legend.tex")
    for model in ordered((m for _, _, m, _ in planes), MODELS):
        dss = [ds for _, ds, m, _ in planes if m == model]
        figure_tex(with_dpc, model, dss, a.norm, a.out / "planes" / f"figure_{model}.tex")
    pd.concat(rows).to_csv(a.out / "scores_k.csv", index=False)
    (a.out / "planes" / "README.md").write_text(
        "# Pareto planes (one per dataset x model)\n\n"
        f"Source: `{a.results}`  \nNormalisation: **{a.norm}** ({mt.NORM_TEXT[a.norm]}).  \n"
        "Candidates: NICE; DP-NICE (predictive, zCDP, "
        f"r = {a.radius:g}, PR = {a.pr:g}, s = {a.split:g}) at k = 1, 3, 5 and eps = "
        + ", ".join(f"{e:g}" for e in mt.EPS)
        + ("; DPC at the same eps" if with_dpc else "")
        + ".  \nPrint size 1.6 x 1.62 in, 8 pt text: four per row with "
        "`\\includegraphics[width=0.245\\textwidth]`, `legend.pdf` under the row. "
        "Filled / black outline = on the Pareto front. Weights per figure "
        "(utility | privacy, each summing to 1):\n\n" + "\n".join(readme) + "\n")
    print(f"{len(rows)} dataset x model pairs -> {a.out}/ (planes: {a.out / 'planes'}/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

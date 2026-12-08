"""Paper table: RF, NICE and DP-NICE (predictive, zCDP) at r*, PR = 0.5, s*.

    python scripts/make_paper_table.py                 # defaults below
    python scripts/make_paper_table.py --no-std        # means only

One block per dataset: NICE, then DP-NICE at every eps_tot. Reads only the v2
aggregate (all_results.csv); writes only into --out (a new folder):
    paper_table_rf.tex        the table (needs booktabs, graphicx)
    paper_table_rf_demo.tex   a standalone document that \\input's it
    paper_table_rf.csv        the same rows, raw numbers
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASETS = [("compas", "COMPAS"), ("heloc", "HELOC"), ("adult", "Adult"),
            ("acs_income", "ACS Income"), ("GiveMeSomeCredit", "GiveMeSomeCredit")]
# (column, LaTeX header, format)
COLS = [
    ("coverage_pct",    r"Cov.\,(\%)\,$\uparrow$",          "{:.1f}"),
    ("proximity",       r"$d_{\mathrm{prox}}\downarrow$",   "{:.3f}"),
    ("avg_dist_knn",    r"$d_{\mathrm{plaus}}\downarrow$",  "{:.3f}"),
    ("min_dist_train",  r"$d_{\min}\uparrow$",              "{:.3f}"),
    ("m0_pct",          r"$M_0$\,(\%)\,$\uparrow$",         "{:.1f}"),
    ("m1_pct",          r"$M_1$\,(\%)\,$\downarrow$",       "{:.1f}"),
    ("ens_auc",         r"AUC\,$\downarrow$",               "{:.3f}"),
    ("ens_tpr01",       r"TPR@1\%\,$\downarrow$",           "{:.3f}"),
    ("cfd_auc",         r"AUC\,$\downarrow$",               "{:.3f}"),
    ("cfd_tpr01",       r"TPR@1\%\,$\downarrow$",           "{:.3f}"),
    ("aia_all_success", r"Success\,$\downarrow$",           "{:.3f}"),
]
EPS = ["0.1", "1.0", "5.0", "10.0"]
# Column groups over COLS, in order (title, number of columns).
# Column groups. d_min, M_0 and M_1 describe disclosure, so they are privacy metrics.
GROUPS = [("Utility", 3), ("Disclosure", 3), ("Ensemble MIA", 2), ("cf-distance MIA", 2),
          ("AIA", 1)]
SUPER = [("Utility", 1), ("Privacy", 4)]      # top header row: how many GROUPS each spans
assert sum(w for _, w in GROUPS) == len(COLS)
assert sum(w for _, w in SUPER) == len(GROUPS)


# Bold = best, underline = second best value of a column within one dataset block
# (printed values compared, ties share). Higher is better for these, closest to
# chance (0.5) for the AUCs (as the Pareto scores treat them), lower otherwise.
HIGHER = {"coverage_pct", "min_dist_train", "m0_pct"}
TO_CHANCE = {"ens_auc", "cfd_auc"}
MARK_NOTE = (r" Bold / underlined: the best / second-best value of each column within a "
             r"dataset (by the column's arrow; for AUC, closest to $0.5$).")


def goodness(col, v):
    """Larger = better."""
    if col in TO_CHANCE:
        return -abs(v - 0.5)
    return v if col in HIGHER else -v


def ranks_of(rows, col, fmt):
    """[best, second best] distinct goodness of the printed values of ``rows`` (dicts)."""
    gs = sorted({goodness(col, float(fmt.format(m))) for r in rows
                 if (m := num(r.get(col))) is not None}, reverse=True)
    return gs[:2]


def marked(col, mean: str, ranks) -> str:
    if ranks:
        g = goodness(col, float(mean))
        if g == ranks[0]:
            return r"\textbf{" + mean + "}"
        if len(ranks) > 1 and g == ranks[1]:
            return r"\underline{" + mean + "}"
    return mean


def group_header(first: int) -> list:
    """Two header rows over the data columns (which start at column ``first``):
    Utility | Privacy, then Utility | Disclosure | Ensemble MIA | cf-distance MIA | AIA."""
    lead = " " + "& " * (first - 1)
    sp, out, g = spans(first), [], 0
    tops, rules = [], []
    for title, ng in SUPER:
        lo, hi = sp[g][0], sp[g + ng - 1][1]
        w = hi - lo + 1
        tops.append(rf"\multicolumn{{{w}}}{{c}}{{{title}}}" if w > 1 else title)
        rules.append(rf"\cmidrule(lr){{{lo}-{hi}}}")
        g += ng
    out.append(lead + " & ".join(tops) + r" \\")
    out.append("".join(rules))
    alone = {title for title, ng in SUPER if ng == 1}   # already named on the top row
    out.append(lead + " & ".join(
        " & ".join([""] * w) if t in alone
        else rf"\multicolumn{{{w}}}{{c}}{{{t}}}" if w > 1 else t
        for t, w in GROUPS) + r" \\")
    out.append("".join(rf"\cmidrule(lr){{{lo}-{hi}}}"
                       for (t, _), (lo, hi) in zip(GROUPS, sp) if t not in alone))
    return out


def spans(first: int):
    """(first, last) column index of each group, the data columns starting at ``first``."""
    out, lo = [], first
    for _, w in GROUPS:
        out.append((lo, lo + w - 1)); lo += w
    return out


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO / "results_v2/all_results.csv")
    p.add_argument("--out", type=Path, default=REPO / "results/tables/all_datasets")
    p.add_argument("--model", default="RF")
    p.add_argument("--split", type=float, default=0.25, help="s*")
    p.add_argument("--radius", type=float, default=0.1, help="r*")
    p.add_argument("--pr", type=float, default=0.5)
    p.add_argument("--ks", type=int, nargs="+", default=[1],
                   help="DP-NICE's k (neighbours per explanation); several = k-ablation table "
                        "with a k column")
    p.add_argument("--no-std", action="store_true", help="means only")
    p.add_argument("--with-dpc", action="store_true",
                   help="append DPC (Yang et al., mechanism version 2) at every eps and "
                        "eps = inf (no noise) to each dataset block; stem gets _dpc")
    p.add_argument("--dpc-k", type=int, default=8,
                   help="which DPC release to read (its hidden width; never shown)")
    a = p.parse_args(argv)

    rows = list(csv.DictReader(open(a.results)))

    multi_k = len(a.ks) > 1
    m = a.model.lower()          # file names / labels follow the model (RF names unchanged)
    stem = f"paper_table_{m}" if a.ks == [1] else f"paper_table_{m}_k" + "_".join(map(str, a.ks))
    stem += "_dpc" if a.with_dpc else ""

    def pick(ds, eps=None, k=1, dpc=False):
        if dpc:
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == a.model
                   and r["mode"] == "dpc" and math.isclose(float(r["k"]), a.dpc_k)
                   and float(r["epsilon"]) == float(eps)]
        elif eps is None:
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == a.model
                   and r["mode"] == "nice"]
        else:
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == a.model
                   and r["mode"] == "pred_zcdp" and r["accounting"] == "zcdp"
                   and math.isclose(float(r["radius"]), a.radius)
                   and math.isclose(float(r["pr"]), a.pr)
                   and math.isclose(float(r["split"]), a.split)
                   and math.isclose(float(r["k"]), k)
                   and math.isclose(float(r["epsilon"]), float(eps))]
        if len(sel) != 1:
            raise SystemExit(f"{ds} eps={eps} k={k}: {len(sel)} matching rows, expected 1")
        return sel[0]

    def cell(r, col, fmt, ranks=None):
        m = num(r.get(col))
        if m is None:
            return "--"
        mean = marked(col, fmt.format(m), ranks)
        s = num(r.get(col + "_std"))
        if a.no_std or s is None or s == 0:
            return mean
        return mean + r"{\tiny$\pm$" + fmt.format(s) + "}"

    a.out.mkdir(parents=True, exist_ok=True)
    body, raw = [], []
    for i, (ds, name) in enumerate(DATASETS):
        block = [("NICE", "--", "--", pick(ds))] + [
            ("DP-NICE", f"{float(e):g}", str(k), pick(ds, e, k)) for k in a.ks for e in EPS]
        n_dp = len(block)
        if a.with_dpc:
            block += [("DPC", r"$\infty$" if e == "inf" else f"{float(e):g}", "--",
                       pick(ds, e, dpc=True)) for e in EPS + ["inf"]]
        # the eps = inf DPC row is a no-noise reference: shown, never ranked
        ranked = [r for _, eps, _, r in block if eps != r"$\infty$"]
        ranks = {c: ranks_of(ranked, c, f) for c, _, f in COLS}
        for j, (method, eps, k, r) in enumerate(block):
            first = name if j == 0 else ""
            setting = [first, method, eps] + ([k] if multi_k else [])
            if a.with_dpc and j == n_dp:
                body.append(r"\cmidrule(lr){2-" + str(3 + len(COLS) + (1 if multi_k else 0)) + "}")
            rk = ranks if eps != r"$\infty$" else {}
            body.append(" & ".join(setting + [cell(r, c, f, rk.get(c)) for c, _, f in COLS])
                        + r" \\")
            if multi_k and j > 0 and j < len(block) - 1 and (j % len(EPS)) == 0:
                body.append(r"\cmidrule(lr){2-" + str(3 + len(COLS) + 1) + "}")
            raw.append([ds, method, "" if eps == "--" else eps.replace(r"$\infty$", "inf"),
                        "" if k == "--" else k]
                       + [r.get(c, "") for c, _, _ in COLS]
                       + [r.get(c + "_std", "") for c, _, _ in COLS]
                       + [r.get("n_seeds", ""), r.get("aia_all_games", ""),
                          r.get("aia_all_n_seeds", "")])
        if i < len(DATASETS) - 1:
            body.append(r"\midrule")

    n = len(COLS)
    # How many seeds the AIA values average (aia_all_n_seeds, written by aggregate_results).
    aia_seeds = sorted({int(float(r[-1])) for r in raw if r[-1] not in ("", None)})
    if not aia_seeds or aia_seeds == [1]:
        aia_note = r"for the AIA, $\pm$ is the standard error over 500 games at seed~0."
    else:
        span = (f"{aia_seeds[0]}" if len(aia_seeds) == 1 else f"{aia_seeds[0]}--{aia_seeds[-1]}")
        aia_note = (rf"the AIA (500 games per seed) is the mean$\pm$std over {span} seeds"
                    + (" (fewer where not all seeds are finished)" if len(aia_seeds) > 1 else "")
                    + ".")
    std_note = ("" if a.no_std else r" Values are mean$\pm$std over 5 seeds; " + aia_note)
    k_text = (r"$k=" + str(a.ks[0]) + "$" if not multi_k else
              r"$k$ = neighbours selected per explanation (one counterfactual released per query)")
    caption = (
        r"Utility and privacy of NICE and DP-NICE (" + a.model + r" model). DP-NICE uses the "
        r"predictive budget manager with zCDP accounting ($\delta=10^{-5}$), "
        rf"$\varepsilon$ is the whole-run budget $\varepsilon_{{\mathrm{{tot}}}}$ over $Q=1000$ queries, "
        rf"prediction radius $r^\ast={a.radius:g}$, planned prediction rate "
        rf"$\mathrm{{PR}}={a.pr:g}$ and budget split $s^\ast={a.split:g}$; " + k_text + "." + std_note +
        r" AIA: reconstruction attribute-inference attack on the binary attribute sex, "
        r"success $=\max$(reconstruction, DCR, inference), all quasi-identifiers; "
        + (r"run on Adult, ACS Income and COMPAS only (-- = not run). " if a.model == "RF" else
           r"run for the RF model only, so not reported here (--). ") +
        r"$0.5$ is chance for AUC and AIA success." + MARK_NOTE
        + (r" DPC: Yang et al.'s differentially private counterfactuals (functional mechanism; "
           r"$\varepsilon$ spent once on the autoencoder and "
           r"prototypes); $\varepsilon=\infty$ is the same pipeline without noise, the "
           r"method's own ceiling, not a private release." if a.with_dpc else ""))
    tex = [
        "% Generated by scripts/make_paper_table.py from " + str(a.results.relative_to(REPO)
                                                             if a.results.is_relative_to(REPO) else a.results),
        r"% needs \usepackage{booktabs,graphicx}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{tab:" + ("k-ablation-" if multi_k else "main-") + m + "}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * (2 if multi_k else 1) + "r" * n + "}",
        r"\toprule",
        *group_header(4 + (1 if multi_k else 0)),
        r"Dataset & Method & $\varepsilon$ & " + ("$k$ & " if multi_k else "")
        + " & ".join(h for _, h, _ in COLS) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    (a.out / f"{stem}.tex").write_text("\n".join(tex) + "\n")
    (a.out / f"{stem}_demo.tex").write_text("\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=1.5cm,landscape]{geometry}",
        r"\usepackage{booktabs,graphicx}",
        r"\begin{document}",
        r"\input{" + stem + "}",
        r"\end{document}", ""]))
    with open(a.out / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "epsilon", "k"] + [c for c, _, _ in COLS]
                   + [c + "_std" for c, _, _ in COLS] + ["n_seeds", "aia_games", "aia_n_seeds"])
        w.writerows(raw)
    print(f"{len(raw)} rows -> {a.out}/{stem}.tex  (AIA seeds per row: {aia_seeds or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

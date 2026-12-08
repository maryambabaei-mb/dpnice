"""One table per dataset: NICE, then per eps: DPC and DP-NICE at k = 1, 3, 5.

    python scripts/make_dataset_tables.py                  # RF (the paper's model)
    python scripts/make_dataset_tables.py --models RF NN XGBoost

Rows of each table:
    NICE
    DPC      eps = 0.1
    DP-NICE  eps = 0.1   k = 1
                         k = 3
                         k = 5
    DPC      eps = 1 ... (same for eps = 5, 10)
DP-NICE: predictive manager, zCDP, r*, PR, s* (as the paper table). DPC: Yang et
al.'s functional mechanism (corrected, version 2); it has no k. Same metric
columns as scripts/make_paper_table.py. Reads an aggregate_results.py
all_results.csv; writes only into --out, which must not hold files yet:
    <dataset>_<model>.tex / .csv, <dataset>_<model>_demo.tex
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_table as mpt  # noqa: E402

REPO = mpt.REPO
EPS = mpt.EPS
KS = [1, 3, 5]
# Bold / underline rules: shared with the paper tables (make_paper_table.py).
goodness = mpt.goodness


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path,
                   default=REPO / "results_v2/all_results.csv")
    p.add_argument("--out", type=Path, default=REPO / "results/tables/per_dataset")
    p.add_argument("--models", nargs="+", default=["RF"])
    p.add_argument("--split", type=float, default=0.25, help="s*")
    p.add_argument("--radius", type=float, default=0.1, help="r*")
    p.add_argument("--pr", type=float, default=0.5)
    p.add_argument("--dpc-width", type=int, default=8,
                   help="which DPC release to read (its hidden width; never shown)")
    p.add_argument("--no-std", action="store_true")
    a = p.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} already holds files; give a new --out (nothing is overwritten)")
    rows = list(csv.DictReader(open(a.results)))

    def pick(ds, model, kind, eps=None, k=None):
        if kind == "nice":
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == model
                   and r["mode"] == "nice"]
        elif kind == "dpc":
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == model
                   and r["mode"] == "dpc" and math.isclose(float(r["k"]), a.dpc_width)
                   and float(r["epsilon"]) == float(eps)]
        else:
            sel = [r for r in rows if r["dataset"] == ds and r["model"] == model
                   and r["mode"] == "pred_zcdp" and r["accounting"] == "zcdp"
                   and math.isclose(float(r["radius"]), a.radius)
                   and math.isclose(float(r["pr"]), a.pr)
                   and math.isclose(float(r["split"]), a.split)
                   and math.isclose(float(r["k"]), k)
                   and math.isclose(float(r["epsilon"]), float(eps))]
        if len(sel) != 1:
            raise SystemExit(f"{ds} {model} {kind} eps={eps} k={k}: {len(sel)} rows, expected 1")
        return sel[0]

    def cell(r, col, fmt, ranks=None):
        m = mpt.num(r.get(col))
        if m is None:
            return "--"
        mean = fmt.format(m)
        if ranks:
            g = goodness(col, float(mean))
            if g == ranks[0]:
                mean = r"\textbf{" + mean + "}"
            elif len(ranks) > 1 and g == ranks[1]:
                mean = r"\underline{" + mean + "}"
        s = mpt.num(r.get(col + "_std"))
        if a.no_std or s is None or s == 0:
            return mean
        return mean + r"{\tiny$\pm$" + fmt.format(s) + "}"

    def ranks_of(block, col, fmt):
        return mpt.ranks_of([r for *_, r in block], col, fmt)

    a.out.mkdir(parents=True, exist_ok=True)
    n = len(mpt.COLS)
    written = 0
    for ds, name in mpt.DATASETS:
        for model in a.models:
            if not any(r["dataset"] == ds and r["model"] == model and r["mode"] == "nice"
                       for r in rows):
                continue
            # (method, eps, k, row); eps / method printed on the first row of a group only
            block = [("NICE", "--", "--", pick(ds, model, "nice"))]
            for e in EPS:
                block.append(("DPC", f"{float(e):g}", "--", pick(ds, model, "dpc", e)))
                block += [("DP-NICE", f"{float(e):g}", str(k), pick(ds, model, "dp", e, k))
                          for k in KS]
            ranks = {c: ranks_of(block, c, f) for c, _, f in mpt.COLS}
            body, raw = [], []
            for j, (method, eps, k, r) in enumerate(block):
                if j > 0 and method == "DPC":
                    body.append(r"\midrule" if j == 1 else r"\cmidrule(lr){1-" + str(3 + n) + "}")
                show_m = method if (method != "DP-NICE" or k == str(KS[0])) else ""
                show_e = eps if method != "DP-NICE" else ""
                body.append(" & ".join([show_m, show_e, k]
                                       + [cell(r, c, f, ranks[c]) for c, _, f in mpt.COLS])
                            + r" \\")
                raw.append([ds, model, method, "" if eps == "--" else eps,
                            "" if k == "--" else k]
                           + [r.get(c, "") for c, _, _ in mpt.COLS]
                           + [r.get(c + "_std", "") for c, _, _ in mpt.COLS]
                           + [r.get("n_seeds", ""), r.get("aia_all_n_seeds", "")])
            caption = (
                rf"{name} ({model} model): NICE, DPC and DP-NICE at every $\varepsilon$. "
                r"DP-NICE uses the predictive budget manager with zCDP accounting "
                rf"($\delta=10^{{-5}}$), $\varepsilon$ is the whole-run budget over $Q=1000$ "
                rf"queries, $r^\ast={a.radius:g}$, $\mathrm{{PR}}={a.pr:g}$, $s^\ast={a.split:g}$; "
                r"$k$ = neighbours selected per explanation. DPC: Yang et al.'s differentially "
                r"private counterfactuals (functional mechanism; $\varepsilon$ spent once on the "
                r"autoencoder and prototypes). "
                + ("" if a.no_std else r"Values are mean$\pm$std over 5 seeds. ")
                + r"Bold / underlined: the best / second-best value of each column in this table "
                r"(by the column's arrow; for AUC, closest to $0.5$). "
                + r"$0.5$ is chance for AUC and AIA success; -- = not run "
                r"(the AIA is run for RF on Adult, ACS Income and COMPAS).")
            stem = f"{ds}_{model}"
            tex = [
                "% Generated by scripts/make_dataset_tables.py", r"% needs \usepackage{booktabs,graphicx}",
                r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}",
                r"\label{tab:" + ds.lower() + "-" + model.lower() + "-all}",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{lcc" + "r" * n + "}", r"\toprule",
                *mpt.group_header(4),
                r"Method & $\varepsilon$ & $k$ & " + " & ".join(h for _, h, _ in mpt.COLS) + r" \\",
                r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
            (a.out / f"{stem}.tex").write_text("\n".join(tex) + "\n")
            (a.out / f"{stem}_demo.tex").write_text("\n".join([
                r"\documentclass{article}", r"\usepackage[margin=1.5cm,landscape]{geometry}",
                r"\usepackage{booktabs,graphicx}", r"\begin{document}", r"\input{" + stem + "}",
                r"\end{document}", ""]))
            with open(a.out / f"{stem}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["dataset", "model", "method", "epsilon", "k"]
                           + [c for c, _, _ in mpt.COLS] + [c + "_std" for c, _, _ in mpt.COLS]
                           + ["n_seeds", "aia_n_seeds"])
                w.writerows(raw)
            written += 1
            print(f"{len(raw)} rows -> {a.out / stem}.tex")
    print(f"{written} table(s) under {a.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

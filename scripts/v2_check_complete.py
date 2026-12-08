"""Is a v2 stage complete? Lists what is missing, per dataset, model group and step.

    python scripts/v2_check_complete.py --stage main
    python scripts/v2_check_complete.py --stage pr --split 0.5 --radius 0.05
    python scripts/v2_check_complete.py --stage pr --split 0.5 --radius 0.05 --aia

The expected runs come from scripts/v2_grid.sh itself (v2_decode / v2_labels,
through bash), the same code the array tasks use, so the two lists cannot
drift apart. For every (dataset, model, seed, run label) it checks:

  generate  cf_files/<label>.csv exists and the cf_summary has the label;
  rows      cf_results holds exactly Q rows for the run (more = appended twice);
  cfdist    mia_results_v2/.../cfdist_<label>.json exists;
  ensemble  mia_results_v2/.../ensemble_<label>_a<size>.json exists;
  aia       (--aia) aia_results_v2/<ds>/RF/seed_<s>/recon_<secret>_<label>_cond_
            qiall_bins10_seed<s>.json for every seed in --aia-seeds (default 0):
            stages pr / pr0: NICE, total and predictive PR 0.25 / 0.5 / 0.75 at
            s*, r*, k = 1; stage k: predictive PR 0.5 at s*, r*, every k in V2_KS;
            stage dpc: funcdpc_epsilon_<e>_k_<V2_DPC_K> at every e in V2_DPC_EPS.

    python scripts/v2_check_complete.py --stage dpc --aia --aia-seeds 0 1 2 3 4

Writes a JSON report (--out) and exits 0 if complete, 1 if something is
missing (resubmittable: every stage skips finished work), 2 if result rows
are duplicated (needs a person: see the report).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SECRETS = {"adult": "sex", "acs_income": "SEX", "compas": "sex"}
DATASETS = ("compas", "heloc", "adult", "acs_income", "GiveMeSomeCredit")


def expected(ds: str, env: dict) -> list:
    """(seed, model, label) of every run the stage's array tasks produce."""
    script = """
source scripts/v2_grid.sh
n=$(v2_n_tasks "$DS")
for (( i = 0; i < n; i++ )); do
    v2_decode "$DS" $i
    for label in $(v2_labels 1); do echo "$SEED $MODEL $label"; done
done"""
    res = subprocess.run(["bash", "-c", script], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, **env, "DS": ds})
    if res.returncode != 0:
        raise SystemExit(f"v2_grid.sh failed for {ds}: {res.stderr}")
    return sorted({tuple(line.split()) for line in res.stdout.splitlines()})


def rows_per_run(path: Path) -> dict:
    """{(cf_method, epsilon, k, epsilon_split): row count} of a cf_results file."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     usecols=["cf_method", "epsilon", "k", "epsilon_split"])
    return df.value_counts().to_dict()


def run_key(entry: dict) -> tuple:
    if entry["cf_method"] == "nice":
        return ("nice", "-", "-", "-")
    split = entry.get("epsilon_split")       # None for funcdpc: written as "-" in the rows
    return (entry["cf_method"], str(float(entry["epsilon"])), str(entry["k"]),
            "-" if split is None else str(float(split)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("main", "pr", "pr0", "k", "dpc"), default="main")
    p.add_argument("--split", help="s* (pr / pr0 stages)")
    p.add_argument("--radius", help="r* (pr / pr0 stages)")
    p.add_argument("--aia", action="store_true", help="also check the AIA results at s*, r*")
    p.add_argument("--aia-seeds", nargs="+", default=["0"],
                   help="seeds whose AIA results must exist (default: 0)")
    p.add_argument("--no-runs", action="store_true",
                   help="check only the AIA (with --aia), not the CF / MIA runs")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--base", type=Path, default=REPO, help="folder holding the v2 roots")
    p.add_argument("--q", type=int, default=1000)
    p.add_argument("--attack-size", type=int, default=500)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    env = {"V2_STAGE": a.stage, "V2_Q": str(a.q)}
    if a.stage not in ("main", "dpc"):
        if not (a.split and a.radius):
            p.error("--split and --radius are required for the pr / pr0 / k stages")
        env.update(V2_SPLITS=a.split, V2_RADII=a.radius)

    missing = defaultdict(list)      # (dataset, group, step) -> [what]
    dupes, n_runs = [], 0
    for ds in a.datasets:
        rows_cache: dict = {}
        for seed, model, label in ([] if a.no_runs else expected(ds, env)):
            n_runs += 1
            group = "RF" if model == "RF" else "fast"
            tree = a.base / "artifacts_v2" / f"seed_{seed}" / ds / model
            mia = a.base / "mia_results_v2" / ds / model / f"seed_{seed}"
            where = f"{model}/seed{seed} {label}"
            summ_path = tree / "cf_results" / f"cf_summary_{seed}.json"
            try:
                entry = json.loads(summ_path.read_text()).get(label)
            except (OSError, json.JSONDecodeError):
                entry = None
            if entry is None or not (tree / "cf_files" / f"{label}.csv").exists():
                missing[(ds, group, "generate")].append(where)
            else:
                rp = tree / "cf_results" / f"cf_results_{seed}.csv"
                if rp not in rows_cache:
                    rows_cache = {rp: rows_per_run(rp)}       # one file at a time
                n = rows_cache[rp].get(run_key(entry), 0)
                if n > a.q:
                    dupes.append(f"{ds} {where}: {n} rows (want {a.q})")
                elif n < a.q:
                    missing[(ds, group, "generate")].append(f"{where} ({n} rows)")
            if not (mia / f"cfdist_{label}.json").exists():
                missing[(ds, group, "cfdist")].append(where)
            if not (mia / f"ensemble_{label}_a{a.attack_size}.json").exists():
                missing[(ds, group, "ensemble")].append(where)

    if a.aia:
        dpc_eps = os.environ.get("V2_DPC_EPS", "0.1 1.0 5.0 10.0 inf").split()
        dpc_k = os.environ.get("V2_DPC_K", "8")
        if a.stage == "dpc":
            specs, with_nice = [], False
        elif a.stage == "k":
            ks = os.environ.get("V2_KS", "3 5").split()
            specs = [(f"dp_nice_pred{a.radius}_q{a.q}_zcdp", k) for k in ks]
            with_nice = False
        else:
            specs = [(f"dp_nice_q{a.q}_zcdp", "1")] + [
                (f"dp_nice_pred{a.radius}_q{a.q}_zcdp" + ("" if pr == "0.5" else f"_pr{pr}"), "1")
                for pr in ("0.5", "0.25", "0.75")]
            with_nice = True
        for ds, secret in SECRETS.items():
            if ds not in a.datasets:
                continue
            for seed in a.aia_seeds:
                folder = a.base / "aia_results_v2" / ds / "RF" / f"seed_{seed}"
                labels = [f"{method}_epsilon_{eps}_k_{k}_split_{a.split}"
                          for method, k in specs for eps in ("0.1", "1.0", "5.0", "10.0")]
                if a.stage == "dpc":
                    labels = [f"funcdpc_epsilon_{eps}_k_{dpc_k}" for eps in dpc_eps]
                if with_nice:
                    labels.append("nice")
                for label in labels:
                    n_runs += 1
                    f = folder / f"recon_{secret}_{label}_cond_qiall_bins10_seed{seed}.json"
                    if not f.exists():
                        missing[(ds, "RF", "aia")].append(f"seed{seed} {label}")

    report = {"stage": a.stage, "split": a.split, "radius": a.radius, "runs_checked": n_runs,
              "complete": not missing and not dupes, "duplicated_rows": dupes,
              "missing": [{"dataset": d, "group": g, "step": s, "count": len(v), "items": v}
                          for (d, g, s), v in sorted(missing.items())]}
    print(f"v2 stage {a.stage}: {n_runs} expected items checked")
    for m in report["missing"]:
        print(f"  MISSING  {m['dataset']:17s} {m['group']:4s} {m['step']:9s} {m['count']:5d}"
              f"   e.g. {m['items'][0]}")
    for d in dupes[:20]:
        print(f"  DUPLICATE {d}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
    if dupes:
        print("duplicated result rows: a run was appended twice; needs a person (see report)")
        return 2
    if missing:
        return 1
    print("complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

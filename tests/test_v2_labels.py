"""The v2 run labels agree everywhere they are built.

A label names the CF file, the cf_summary entry, the MIA result files and the
AIA files. It is built in four places: scripts/v2_grid.sh (v2_labels),
scripts/v2_common.sh (dp_args, its inverse), generate_cf.py,
and scripts/recon_common.sh (method_args) with run_recon.py. If any two
disagree, a stage looks for files under a name nobody wrote and
skip-existing recomputes. These tests build every label of the v2 grid in the
shell and check that the Python side produces the same name and settings.
"""
from __future__ import annotations

import importlib.util
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

PRED = re.compile(r"dp_nice_pred(?P<r>[0-9.]+)_q1000_zcdp(?:_pr(?P<pr>[0-9.]+))?_epsilon_")

import generate_cf  # noqa: E402
import run_recon  # noqa: E402
from dataloader import artifacts  # noqa: E402


def _bash(script: str, env: dict | None = None) -> str:
    res = subprocess.run([BASH, "-c", script], cwd=REPO, capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", **(env or {})})
    assert res.returncode == 0, res.stderr
    return res.stdout


def _function(path: str, name: str) -> str:
    """The text of one shell function, so it can be sourced without its file's setup."""
    text = (REPO / path).read_text().splitlines()
    start = next(i for i, line in enumerate(text) if line.startswith(f"{name}()"))
    end = next(i for i in range(start, len(text)) if text[i] == "}")
    return "\n".join(text[start:end + 1])


def _v2_tasks(stage: str, extra: dict | None = None):
    """[EPS, SPLIT, label, flags, SEED, MODEL] per run of compas at one stage."""
    env = {"V2_STAGE": stage, **(extra or {})}
    script = f"""
source scripts/v2_grid.sh
{_function("scripts/v2_common.sh", "dp_args")}
n=$(v2_n_tasks compas)
for (( i = 0; i < n; i++ )); do
    v2_decode compas $i
    for label in $(v2_labels 1); do
        if [[ $label == nice ]]; then echo "$EPS|$SPLIT|nice||$SEED|$MODEL"; continue; fi
        dp_args "$label"; echo "$EPS|$SPLIT|$label|${{ARGS[*]}}|$SEED|$MODEL"
    done
done
"""
    rows = [line.split("|") for line in _bash(script, env).splitlines()]
    assert rows, "no tasks"
    return rows


def _generate_cf_label(flags: list[str]):
    args = generate_cf.parse_args(["--dataset", "compas", *flags])
    budget = generate_cf.resolve_dp_nice_budget(args)
    return artifacts.combination_label(budget["method_name"], budget["epsilon_label"],
                                       args.k, args.epsilon_split), budget, args


@pytest.mark.parametrize("stage, extra", [
    ("main", None),
    ("pr", {"V2_SPLITS": "0.5", "V2_RADII": "0.05"}),
    ("pr0", {"V2_SPLITS": "0.25", "V2_RADII": "0.02"}),
    ("k", {"V2_SPLITS": "0.25", "V2_RADII": "0.1"}),
    ("k", {"V2_SPLITS": "0.25", "V2_RADII": "0.1", "V2_KS": "3 5 10"}),
])
def test_v2_labels_match_generate_cf(stage, extra):
    rows = _v2_tasks(stage, extra)
    for eps, split, label, flags, _, _ in rows:
        if label == "nice":
            continue
        got, budget, args = _generate_cf_label(flags.split())
        assert got == label, (got, label)
        assert args.epsilon_total == float(eps) and args.epsilon_split == float(split)
        k_label = int(re.search(r"_k_(\d+)_split_", label)[1])
        assert args.accounting == "zcdp" and args.k == k_label and args.max_queries == 1000
        assert args.k == 1 if stage != "k" else args.k > 1
        pred = "_pred" in label
        assert budget["budget_mode"] == ("predictive" if pred else "total")
        if pred:
            rate = float(PRED.match(label)["pr"] or 0.5)
            assert args.prediction_rate == rate
            assert args.mechanism_cap == max(1, math.ceil((1 - rate) * 1000))
        else:
            assert args.mechanism_cap == 1000


def test_v2_main_grid_contents():
    rows = _v2_tasks("main")
    labels = [r[2] for r in rows]
    runs = [(r[4], r[5], r[2]) for r in rows]
    assert len(runs) == len(set(runs)), "a run is produced twice"
    assert {(r[4], r[5]) for r in rows} == {(s, m) for s in "01234" for m in ("RF", "NN", "XGBoost")}
    # 5 seeds x 3 models; per (seed, model): NICE + 4 eps x 3 splits x (total + 3 radii)
    per_seed_model = 1 + 4 * 3 * (1 + 3)
    assert len(rows) == 5 * 3 * per_seed_model
    assert {r[1] for r in rows} == {"0.25", "0.5", "0.75"}      # no s = 1
    assert {r[0] for r in rows} == {"0.1", "1.0", "5.0", "10.0"}
    assert not any(PRED.match(lab) and PRED.match(lab)["pr"] for lab in labels)


def test_pr_stages_have_no_nice_or_total():
    for stage, rate in (("pr", ("0.25", "0.75")), ("pr0", ("0",))):
        labels = {r[2] for r in _v2_tasks(stage, {"V2_SPLITS": "0.5", "V2_RADII": "0.05"})}
        assert labels and all(lab.startswith("dp_nice_pred0.05_q1000_zcdp_pr") for lab in labels)
        assert {PRED.match(lab)["pr"] for lab in labels} == set(rate)


@pytest.mark.parametrize("spec, k", [
    ("nice", 1), ("total:0.1", 1), ("total:10.0", 1), ("pred:0.05:1.0", 1),
    ("pred:0.02:5.0:0.25", 1), ("pred:0.1:0.1:0.75", 1),
    ("pred:0.1:0.1", 3), ("pred:0.1:10.0", 5),
])
def test_recon_specs_match_run_recon(spec, k):
    out = _bash(f"""
N_QUERIES=1000 RECON_ACCOUNTING=zcdp RECON_DELTA=1e-5 RECON_K={k} RECON_SPLIT=0.5
{_function("scripts/recon_common.sh", "method_args")}
method_args "{spec}"; echo "$LABEL"; echo "${{METHOD_ARGS[*]}}"
""").splitlines()
    label, flags = out[0], out[1].split()
    args = run_recon.parse_args(["--dataset", "compas", "--sensitive", "sex",
                                 "--n-queries", "1000", *flags])
    if args.cf_method == "nice":
        assert label == "nice"
        return
    budget = run_recon.resolve_budget(args)
    got = artifacts.combination_label(budget["method_name"], budget["epsilon_label"],
                                      args.k, args.epsilon_split)
    assert got == label
    # The AIA at (s*, r*) must attack exactly the run v2_labels names.
    gen, _, _ = _generate_cf_label(flags)
    assert gen == label


def test_stage_settings_reach_the_array_tasks(tmp_path):
    """V2_SPLITS / V2_RADII given at submission must reach the tasks.

    sbatch --export=ALL passes only exported *strings*; v2_grid.sh turns the
    lists into arrays, which bash cannot export. The 2026-12-03 PR-ablation
    submission lost them this way and its tasks ran the default 3 x 3 grid.
    Here a fake sbatch records the environment a job would get, and a clean
    shell holding only that environment decodes every task.
    """
    fake = tmp_path / "sbatch"
    envfile = tmp_path / "jobenv"
    fake.write_text(f"#!/bin/bash\nenv -0 > {envfile}\necho 4242\n")
    fake.chmod(0o755)
    import os
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "V2_STAGE": "pr",
           "V2_SPLITS": "0.25", "V2_RADII": "0.1", "V2_MODELS": "RF"}
    subprocess.run([BASH, "scripts/v2_submit.sh", "compas", "generate"], cwd=REPO, env=env,
                   check=True, capture_output=True, text=True)
    job_env = dict(kv.split("=", 1) for kv in envfile.read_text().split("\0") if "=" in kv)
    job_env = {k: v for k, v in job_env.items() if k.startswith("V2_") or k == "PATH"}
    script = ('source scripts/v2_grid.sh; n=$(v2_n_tasks compas); echo "n=$n"; '
              'for ((i=0;i<n;i++)); do v2_decode compas $i; for l in $(v2_labels 1); do echo "$SEED/$l"; done; done')
    out = subprocess.run([BASH, "-c", script], cwd=REPO, env=job_env, check=True,
                         capture_output=True, text=True).stdout.split()
    assert out[0] == "n=20"
    labels = out[1:]
    assert len(labels) == len(set(labels)) == 5 * 4 * 2
    assert {l.split("/")[0] for l in labels} == {"0", "1", "2", "3", "4"}
    assert all("_split_0.25" in l and "/dp_nice_pred0.1_" in l for l in labels)


def test_k_stage_contents():
    """Stage k: predictive only, PR = 0.5 (no _pr tag), r*, s*, k in {3, 5}."""
    rows = _v2_tasks("k", {"V2_SPLITS": "0.25", "V2_RADII": "0.1"})
    labels = [r[2] for r in rows]
    runs = [(r[4], r[5], r[2]) for r in rows]
    assert len(runs) == len(set(runs)) == 5 * 3 * 4 * 2     # seeds x models x eps x k
    assert {(r[4], r[5]) for r in rows} == {(s, m) for s in "01234" for m in ("RF", "NN", "XGBoost")}
    assert all(re.fullmatch(r"dp_nice_pred0\.1_q1000_zcdp_epsilon_(0\.1|1\.0|5\.0|10\.0)"
                            r"_k_[35]_split_0\.25", lab) for lab in labels), labels[:3]
    assert {re.search(r"_k_(\d+)_", lab)[1] for lab in labels} == {"3", "5"}
    # every other stage still runs k = 1 only
    for stage, extra in (("main", None), ("pr", {"V2_SPLITS": "0.25", "V2_RADII": "0.1"}),
                         ("pr0", {"V2_SPLITS": "0.25", "V2_RADII": "0.1"})):
        assert all("_k_1_split_" in r[2] for r in _v2_tasks(stage, extra) if r[2] != "nice")


@pytest.mark.parametrize("ks, want", [(None, {"3", "5"}), ("3", {"3"})])
def test_k_stage_settings_reach_the_array_tasks(tmp_path, ks, want):
    """As above, for stage k: V2_KS (and the split / radius) must reach the tasks."""
    import os
    fake = tmp_path / "sbatch"
    envfile = tmp_path / "jobenv"
    fake.write_text(f"#!/bin/bash\nenv -0 > {envfile}\necho 4242\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "V2_STAGE": "k",
           "V2_SPLITS": "0.25", "V2_RADII": "0.1", "V2_MODELS": "RF"}
    env.pop("V2_KS", None); env.pop("V2_KS_LIST", None)
    if ks is not None:
        env["V2_KS"] = ks
    subprocess.run([BASH, "scripts/v2_submit.sh", "compas", "generate"], cwd=REPO, env=env,
                   check=True, capture_output=True, text=True)
    job_env = dict(kv.split("=", 1) for kv in envfile.read_text().split("\0") if "=" in kv)
    job_env = {k: v for k, v in job_env.items() if k.startswith("V2_") or k == "PATH"}
    script = ('source scripts/v2_grid.sh; n=$(v2_n_tasks compas); echo "n=$n"; '
              'for ((i=0;i<n;i++)); do v2_decode compas $i; for l in $(v2_labels 1); do echo "$SEED/$l"; done; done')
    out = subprocess.run([BASH, "-c", script], cwd=REPO, env=job_env, check=True,
                         capture_output=True, text=True).stdout.split()
    assert out[0] == "n=20"                                  # 5 seeds x 4 eps x 1 split
    labels = out[1:]
    assert len(labels) == len(set(labels)) == 5 * 4 * len(want)
    assert {re.search(r"_k_(\d+)_", l)[1] for l in labels} == want
    assert all("_split_0.25" in l and "/dp_nice_pred0.1_q1000_zcdp_epsilon_" in l for l in labels)


def test_dp_args_refuses_a_label_without_k():
    res = subprocess.run([BASH, "-c", f"""
EPS=1.0 SPLIT=0.25 V2_Q=1000 V2_DELTA=1e-5
{_function("scripts/v2_common.sh", "dp_args")}
dp_args dp_nice_pred0.1_q1000_zcdp_epsilon_1.0_split_0.25"""],
                         cwd=REPO, capture_output=True, text=True)
    assert res.returncode != 0 and "no k in label" in res.stderr


def test_check_complete_lists_the_k_stage_aia(tmp_path):
    """--stage k --aia: predictive PR 0.5 at s*, r*, k = 3 and 5, every seed asked for."""
    import json, os, sys
    out = tmp_path / "r.json"
    res = subprocess.run([sys.executable, "scripts/v2_check_complete.py", "--stage", "k",
                          "--split", "0.25", "--radius", "0.1", "--aia", "--no-runs",
                          "--aia-seeds", "0", "1", "2", "3", "4", "--base", str(tmp_path),
                          "--out", str(out)], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "V2_KS": "3 5"})
    assert res.returncode == 1, res.stdout + res.stderr
    rep = json.loads(out.read_text())
    items = [i for m in rep["missing"] for i in m["items"]]
    assert {m["step"] for m in rep["missing"]} == {"aia"}
    assert len(items) == 3 * 5 * 2 * 4                   # datasets x seeds x k x eps
    assert all(re.fullmatch(r"seed[0-4] dp_nice_pred0\.1_q1000_zcdp_epsilon_[0-9.]+_k_[35]_split_0\.25", i)
               for i in items), items[:3]
    # and once the files exist, it is complete
    for i in items:
        seed, label = i.split()
        s = seed[4:]
        for ds, secret in (("adult", "sex"), ("acs_income", "SEX"), ("compas", "sex")):
            f = tmp_path / "aia_results_v2" / ds / "RF" / f"seed_{s}" / \
                f"recon_{secret}_{label}_cond_qiall_bins10_seed{s}.json"
            f.parent.mkdir(parents=True, exist_ok=True); f.write_text("{}")
    res = subprocess.run([sys.executable, "scripts/v2_check_complete.py", "--stage", "k",
                          "--split", "0.25", "--radius", "0.1", "--aia", "--no-runs",
                          "--aia-seeds", "0", "1", "2", "3", "4", "--base", str(tmp_path)],
                         cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "V2_KS": "3 5"})
    assert res.returncode == 0 and "complete" in res.stdout, res.stdout


def test_check_complete_pr_aia_includes_nice_per_seed(tmp_path):
    import json, os, sys
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, "scripts/v2_check_complete.py", "--stage", "pr",
                    "--split", "0.25", "--radius", "0.1", "--aia", "--no-runs",
                    "--aia-seeds", "1", "2", "--base", str(tmp_path), "--out", str(out)],
                   cwd=REPO, capture_output=True, text=True, env=dict(os.environ))
    items = [i for m in json.loads(out.read_text())["missing"] for i in m["items"]]
    assert len(items) == 3 * 2 * 17                      # datasets x seeds x (NICE + 16)
    assert sum(i.endswith(" nice") for i in items) == 3 * 2
    assert all("_k_1_split_0.25" in i for i in items if not i.endswith(" nice"))


# ----------------------------------------------------------------------------
# Stage dpc: Yang et al.'s DPC (funcdpc, mechanism version 2) over epsilon.

def _funcdpc_label(flags: list[str]) -> tuple[str, object]:
    args = generate_cf.parse_args(["--dataset", "compas", *flags])
    assert args.cf_method == "funcdpc"
    return artifacts.combination_label("funcdpc", args.epsilon, args.k, artifacts.NO_VALUE), args


def test_dpc_stage_contents():
    rows = _v2_tasks("dpc")
    runs = [(r[4], r[5], r[2]) for r in rows]
    assert len(runs) == len(set(runs)) == 5 * 3 * 5          # seeds x models x eps
    assert {(r[4], r[5]) for r in rows} == {(s, m) for s in "01234" for m in ("RF", "NN", "XGBoost")}
    assert {r[0] for r in rows} == {"0.1", "1.0", "5.0", "10.0", "inf"}
    for eps, _, label, flags, _, _ in rows:
        assert label == f"funcdpc_epsilon_{eps}_k_8"
        got, args = _funcdpc_label(flags.split())
        assert got == label and args.k == 8
        assert args.epsilon == float(eps)
        assert args.epsilon_total is None and args.prediction_radius is None
    # GiveMeSomeCredit: RF only
    gmsc = _bash('source scripts/v2_grid.sh; v2_n_tasks GiveMeSomeCredit', {"V2_STAGE": "dpc"})
    assert gmsc.strip() == "25"


def test_dpc_stage_does_not_change_other_stages():
    assert not any(r[2].startswith("funcdpc") for r in _v2_tasks("main"))
    assert not any(r[2].startswith("funcdpc")
                   for r in _v2_tasks("k", {"V2_SPLITS": "0.25", "V2_RADII": "0.1"}))


def test_dpc_stage_settings_reach_the_array_tasks(tmp_path):
    import os
    fake = tmp_path / "sbatch"
    envfile = tmp_path / "jobenv"
    fake.write_text(f"#!/bin/bash\nenv -0 > {envfile}\necho 4242\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "V2_STAGE": "dpc",
           "V2_DPC_EPS": "1.0 inf", "V2_MODELS": "RF"}
    subprocess.run([BASH, "scripts/v2_submit.sh", "compas", "generate"], cwd=REPO, env=env,
                   check=True, capture_output=True, text=True)
    job_env = dict(kv.split("=", 1) for kv in envfile.read_text().split("\0") if "=" in kv)
    job_env = {k: v for k, v in job_env.items() if k.startswith("V2_") or k == "PATH"}
    script = ('source scripts/v2_grid.sh; n=$(v2_n_tasks compas); echo "n=$n"; '
              'for ((i=0;i<n;i++)); do v2_decode compas $i; for l in $(v2_labels 1); do echo "$SEED/$l"; done; done')
    out = subprocess.run([BASH, "-c", script], cwd=REPO, env=job_env, check=True,
                         capture_output=True, text=True).stdout.split()
    assert out[0] == "n=10"
    assert sorted(out[1:]) == sorted(f"{s}/funcdpc_epsilon_{e}_k_8"
                                     for s in "01234" for e in ("1.0", "inf"))


@pytest.mark.parametrize("spec, label", [
    ("dpc:0.1", "funcdpc_epsilon_0.1_k_8"), ("dpc:inf", "funcdpc_epsilon_inf_k_8"),
    ("dpc:10.0:4", "funcdpc_epsilon_10.0_k_4"),
])
def test_recon_dpc_specs_match_run_recon(spec, label):
    out = _bash(f"""
{_function("scripts/recon_common.sh", "method_args")}
method_args "{spec}"; echo "$LABEL"; echo "${{METHOD_ARGS[*]}}"
""").splitlines()
    assert out[0] == label
    flags = out[1].split()
    args = run_recon.parse_args(["--dataset", "compas", "--sensitive", "sex", *flags])
    assert artifacts.combination_label("funcdpc", args.epsilon, args.k,
                                       artifacts.NO_VALUE) == label
    # ... the same name generate_cf and the v2 stage give that run
    assert _funcdpc_label(flags)[0] == label


def test_check_complete_lists_the_dpc_aia(tmp_path):
    import json, os, sys
    out = tmp_path / "r.json"
    res = subprocess.run([sys.executable, "scripts/v2_check_complete.py", "--stage", "dpc",
                          "--aia", "--no-runs", "--aia-seeds", "0", "1", "2", "3", "4",
                          "--base", str(tmp_path), "--out", str(out)],
                         cwd=REPO, capture_output=True, text=True, env=dict(os.environ))
    assert res.returncode == 1, res.stdout + res.stderr
    items = [i for m in json.loads(out.read_text())["missing"] for i in m["items"]]
    assert len(items) == 3 * 5 * 5                       # datasets x seeds x eps
    assert all(re.fullmatch(r"seed[0-4] funcdpc_epsilon_(0\.1|1\.0|5\.0|10\.0|inf)_k_8", i)
               for i in items), items[:3]


def test_aggregate_reads_dpc_recon_files():
    import aggregate_results as ar
    m = ar.RECON.search("recon_SEX_funcdpc_epsilon_inf_k_8_cond_qiall_bins10_seed3.json")
    assert m and m["dmethod"] == "funcdpc" and m["deps"] == "inf" and m["dk"] == "8"
    assert m["seed"] == "3" and m["qi"]
    assert ar._mode("funcdpc") == "dpc"
    # DP-NICE names still parse as before
    m = ar.RECON.search("recon_sex_dp_nice_pred0.1_q1000_zcdp_epsilon_1.0_k_3_split_0.25"
                        "_cond_qiall_bins10_seed1.json")
    assert m["method"] == "dp_nice_pred0.1_q1000_zcdp" and m["split"] == "0.25" and not m["dmethod"]

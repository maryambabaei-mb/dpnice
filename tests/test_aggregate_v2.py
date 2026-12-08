"""aggregate_results: AIA over several seeds, and k > 1 kept out of the k = 1 tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aggregate_results as ag

LABEL = "dp_nice_pred0.1_q1000_zcdp_epsilon_1.0_k_1_split_0.25"


def _frame():
    rows = []
    for k in (1, 3):
        rows.append({"dataset": "adult", "model": "RF", "method": "dp_nice_pred0.1_q1000_zcdp",
                     "mode": "pred_zcdp", "epsilon": 1.0, "k": k, "split": 0.25,
                     "radius": 0.1, "pr": 0.5, "pred_share": 0.2 if k == 1 else 0.9,
                     "stale_share": 0.3, "validity_pct": 90.0, "coverage_pct": 60.0,
                     "proximity": 1.0, "ens_auc": 0.5, "cfd_auc": 0.5,
                     "mech_share": 0.5, "noanswer_share": 0.0, "exhausted_seeds": 5,
                     "n_seeds": 5, "mechanism_cap": 500})
    rows.append({**rows[0], "method": "dp_nice_pred0.1_q1000_zcdp_pr0.25", "pr": 0.25,
                 "mechanism_cap": 750})
    rows.append({"dataset": "adult", "model": "RF", "method": "nice", "mode": "nice",
                 "epsilon": np.nan, "k": np.nan, "split": np.nan, "radius": np.nan, "pr": np.nan,
                 "n_seeds": 5})
    return pd.DataFrame(rows)


def _write(aia: Path, seed: int, label: str, acc: dict, folder_seed=None):
    folder = aia / "adult" / "RF" / f"seed_{seed if folder_seed is None else folder_seed}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"n_games": 500}
    for a, v in acc.items():
        summary[f"{a}_accuracy"] = v
        summary[f"{a}_accuracy_se"] = round(np.sqrt(v * (1 - v) / 500), 6)
        summary[f"{a}_auc"] = v
    (folder / f"recon_sex_{label}_cond_qiall_bins10_seed{seed}.json").write_text(
        json.dumps({"sensitive": "sex", "summary": summary}))


def test_one_seed_keeps_the_standard_error(tmp_path):
    _write(tmp_path, 0, LABEL, {"recon": 0.52, "dcr": 0.50, "infer": 0.54})
    f, notes = ag.attach_recon(_frame(), tmp_path)
    row = f[(f["k"] == 1) & (f["pr"] == 0.5)].iloc[0]
    assert row["aia_all_success"] == 0.54 and row["aia_all_success_by"] == "infer"
    assert row["aia_all_success_std"] == pytest.approx(np.sqrt(0.54 * 0.46 / 500), abs=1e-6)
    assert row["aia_all_n_seeds"] == 1 and row["aia_all_seeds"] == "0"


def test_several_seeds_average_and_std_over_seeds(tmp_path):
    accs = [{"recon": 0.52, "dcr": 0.50, "infer": 0.54},      # best 0.54 (infer)
            {"recon": 0.56, "dcr": 0.50, "infer": 0.48},      # best 0.56 (recon)
            {"recon": 0.50, "dcr": 0.53, "infer": 0.51}]      # best 0.53 (dcr)
    for s, a in enumerate(accs):
        _write(tmp_path, s, LABEL, a)
    f, _ = ag.attach_recon(_frame(), tmp_path)
    row = f[(f["k"] == 1) & (f["pr"] == 0.5)].iloc[0]
    best = [0.54, 0.56, 0.53]
    assert row["aia_all_success"] == pytest.approx(np.mean(best))
    assert row["aia_all_success_std"] == pytest.approx(np.std(best))
    assert row["aia_all_acc"] == pytest.approx(np.mean([0.52, 0.56, 0.50]))
    assert row["aia_all_acc_std"] == pytest.approx(np.std([0.52, 0.56, 0.50]))
    assert row["aia_all_n_seeds"] == 3 and row["aia_all_seeds"] == "0 1 2"
    # the k = 3 row and the PR 0.25 row got nothing
    other = f[(f["k"] == 3) | (f["pr"] == 0.25)]
    assert other["aia_all_success"].isna().all()


def test_k_label_goes_to_the_k_row(tmp_path):
    _write(tmp_path, 0, LABEL.replace("_k_1_", "_k_3_"), {"recon": 0.5, "dcr": 0.5, "infer": 0.6})
    f, _ = ag.attach_recon(_frame(), tmp_path)
    assert f.loc[f["k"] == 3, "aia_all_success"].iloc[0] == 0.6
    assert f.loc[(f["k"] == 1) & (f["pr"] == 0.5), "aia_all_success"].isna().all()


def test_seed_folder_must_match_file_seed(tmp_path):
    _write(tmp_path, 1, LABEL, {"recon": 0.5, "dcr": 0.5, "infer": 0.6}, folder_seed=0)
    f, notes = ag.attach_recon(_frame(), tmp_path)
    assert f["aia_all_success"].isna().all()
    assert any("seed folder 0 != file seed 1" in n for n in notes)


def test_selection_tables_use_k1_only(tmp_path):
    f = _frame()
    r, t = ag.choose_radius(f, 0.25)
    assert t["median_pred_share"].iloc[0] == pytest.approx(0.2)     # the k = 3 row (0.9) left out
    lines = []
    ag._realised_pr(f, tmp_path, 0.25, lines)
    assert pd.read_csv(tmp_path / "realised_pr.csv")["pred_share"].iloc[0] == pytest.approx(0.2)
    ag._pr_ablation(f.assign(radius=ag.radius_of(f)), tmp_path, 0.25, 0.1, lines)
    pra = pd.read_csv(tmp_path / "pr_ablation.csv")
    assert len(pra) == 2 and set(pra["PR"]) == {0.25, 0.5}
    ag._k_ablation(f.assign(radius=ag.radius_of(f)), tmp_path, 0.25, 0.1, lines)
    ka = pd.read_csv(tmp_path / "k_ablation.csv")
    assert sorted(ka["k"]) == [1, 3]

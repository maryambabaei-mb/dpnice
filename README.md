# DP-NICE: differentially private counterfactual explanations

DP-NICE is a differentially private version of the NICE counterfactual explainer.
A query is answered in three phases:

1. **Selection.** `k` distinct training neighbours are drawn with the exponential mechanism, at ε_sel / k per draw.
2. **Privatisation.** Each selected record is privatised at ε_cf.
3. **Search.** NICE's best-first search runs over the noisy records.

The whole run is accounted for in zCDP, and a predictive budget manager answers repeated or similar queries from earlier released answers. This repository contains:
- the code for the mechanism, the baselines (NICE and DPC), and the attacks used to evaluate it (an ensemble membership-inference attack, a counterfactual-distance membership-inference attack, and a reconstruction attribute-inference attack);
- the scripts that build every table and figure of the paper;
- those tables and figures, in [`results/`](results/).

## Repository layout

| Path | Contents |
|---|---|
| [`dpnice/`](dpnice/) | DP-NICE. [`dpnice/__init__.py`](dpnice/__init__.py) holds the explainer and the budget managers; [`dpnice/utils/distance.py`](dpnice/utils/distance.py) the exponential-mechanism selection; [`dpnice/utils/privacy.py`](dpnice/utils/privacy.py) record privatisation; [`dpnice/utils/accounting.py`](dpnice/utils/accounting.py) the privacy accounting. |
| [`nice/`](nice/) | The non-private NICE baseline (vendored, Apache-2.0, see [`nice/LICENSE.txt`](nice/LICENSE.txt)). |
| [`dpc/`](dpc/) | The DPC baseline (differentially private counterfactuals via a functional-mechanism autoencoder). |
| [`dataloader/`](dataloader/) | Dataset specifications and the public feature domains every private bound is taken from ([`dataloader/registry.py`](dataloader/registry.py)). |
| [`aia/`](aia/) | Reconstruction attribute-inference attack ([`aia/recon.py`](aia/recon.py)). |
| [`models.py`](models.py), [`explainer_train.py`](explainer_train.py) | Classifiers (RF, NN, XGBoost) and their training. |
| [`generate_cf.py`](generate_cf.py) | Generates the counterfactuals of one run (NICE, DP-NICE or DPC) and its utility/disclosure metrics. |
| [`run_ensemble_mia.py`](run_ensemble_mia.py), [`run_cfdist_attack.py`](run_cfdist_attack.py), [`run_recon.py`](run_recon.py) | The ensemble MIA, the counterfactual-distance MIA and the AIA game. |
| [`aggregate_results.py`](aggregate_results.py) | Collects every run into one `all_results.csv`, and writes the choice of s and r and the PR and k ablations. |
| [`scripts/`](scripts/) | Experiment drivers (Slurm) and the table/figure scripts. |
| [`tests/`](tests/), [`dpc/tests/`](dpc/tests/) | Unit tests (`python -m pytest tests dpc/tests`). |
| [`results/`](results/) | Tables and figures of the paper (see below). |

## Setup

```bash
python -m venv .venv                 # tested with Python 3.11 and 3.13
.venv/bin/pip install -r requirements.txt
# Ensemble MIA only: install Synth-MIA (https://github.com/joshward96/Synth-MIA) by its
# instructions, so that `import synth_mia` works in this environment.
.venv/bin/python -m pytest tests dpc/tests
```

Datasets are not redistributed. Put the CSVs in [`datasets/`](datasets/) as described in [`datasets/README.md`](datasets/README.md). The datasets are Adult, COMPAS, HELOC, ACS Income (folktables) and GiveMeSomeCredit.

## Reproducing the experiments

The experiments run as Slurm job arrays. Run every command from the repository root.
- **Virtual environment:** the scripts use the venv at `$VENV` (default `~/envs/dp-cf-env`).
- **Cluster modules:** if your cluster needs modules, set `MODULE_SETUP` (for example `MODULE_SETUP="module load python/3.13"`).
- **Account:** add your own account with `sbatch -A <account>`, or with `SBATCH_ACCOUNT` in the environment.
- **Dry runs:** every submit script accepts `DRY_RUN=1`, which prints the `sbatch` calls without submitting them.

Each stage is per dataset (`compas`, `heloc`, `adult`, `acs_income`, `GiveMeSomeCredit`), uses seeds 0–4 and skips work that is already done.

```bash
# 1. Splits (60/20/20) and models: 5 seeds x {RF, NN, XGBoost}
sbatch --array=0-14 scripts/dp_1_train.sh <dataset>

# 2. Main grid: NICE, and DP-NICE with the total and predictive managers (PR = 0.5, k = 1),
#    eps_tot in {0.1, 1, 5, 10}, split s in {0.25, 0.5, 0.75}, radius r in {0.02, 0.05, 0.1};
#    counterfactual generation, ensemble MIA and cf-distance MIA
bash scripts/v2_submit.sh <dataset>

# 3. Choose s* and r* (paper: s* = 0.25, r* = 0.1) -> results_v2/selection/
python aggregate_results.py --v2

# 4. At (s*, r*): k in {3, 5}; PR in {0.25, 0.75}; PR = 0; and DPC (eps in {0.1, 1, 5, 10, inf})
V2_STAGE=k   V2_SPLITS=0.25 V2_RADII=0.1 bash scripts/v2_submit.sh <dataset>
V2_STAGE=pr  V2_SPLITS=0.25 V2_RADII=0.1 bash scripts/v2_submit.sh <dataset>
V2_STAGE=pr0 V2_SPLITS=0.25 V2_RADII=0.1 bash scripts/v2_submit.sh <dataset>
V2_STAGE=dpc bash scripts/v2_submit.sh <dataset>
```

The attribute-inference attack (RF, on Adult, ACS Income and COMPAS, 500 games per configuration) is submitted once per seed. The k = 1 specs below cover NICE, the total manager, the predictive manager at PR ∈ {0.25, 0.5, 0.75}, and DPC:

```bash
export RECON_QI=all RECON_OUT=aia_results_v2 RECON_SPLIT=0.25
export RECON_DATASETS="adult:sex acs_income:SEX compas:sex"
specs="nice"
for e in 0.1 1.0 5.0 10.0; do specs+=" total:$e pred:0.1:$e pred:0.1:$e:0.25 pred:0.1:$e:0.75 dpc:$e"; done
specs+=" dpc:inf"
for s in 0 1 2 3 4; do
  RECON_SEED=$s RECON_K=1 RECON_SPECS="$specs" RECON_JOB_PREFIX=recon_k1_s$s bash scripts/recon_submit.sh
  for k in 3 5; do   # predictive manager, PR = 0.5, at k = 3 and 5
    RECON_SEED=$s RECON_K=$k RECON_SPECS="pred:0.1:0.1 pred:0.1:1.0 pred:0.1:5.0 pred:0.1:10.0" \
      RECON_JOB_PREFIX=recon_k${k}_s$s bash scripts/recon_submit.sh
  done
done
```

`python scripts/v2_check_complete.py --stage <main|k|pr|pr0|dpc> [--aia --aia-seeds 0 1 2 3 4]` lists anything still missing. Once everything is complete, aggregate the runs and build the tables and figures:

```bash
python aggregate_results.py --v2 --chosen-s 0.25 --chosen-r 0.1        # results_v2/all_results.csv, selection/, tables/
for m in RF NN XGBoost; do
  python scripts/make_paper_table.py --model $m                        --out results/tables/all_datasets
  python scripts/make_paper_table.py --model $m --with-dpc             --out results/tables/all_datasets
  python scripts/make_paper_table.py --model $m --ks 1 3 5             --out results/tables/all_datasets
  python scripts/make_paper_table.py --model $m --ks 1 3 5 --with-dpc  --out results/tables/all_datasets
done
python scripts/make_dataset_tables.py --models RF NN XGBoost --out results/tables/per_dataset
python scripts/make_dpc_results.py --results results_v2/all_results.csv --out results/tables/dpc
python scripts/make_tradeoff_k_plots.py --norm fixed  --out results/pareto/fixed
python scripts/make_tradeoff_k_plots.py --norm minmax --out results/pareto/minmax
python scripts/make_elo_plots.py --out results/elo
```

`make_tradeoff_k_plots.py` and `make_elo_plots.py` refuse to write into a folder that already holds files, so give them a new `--out` to regenerate.

A single run can also be made without Slurm. For example, DP-NICE with the predictive manager at (s*, r*), PR = 0.5, k = 3 and ε_tot = 1 on COMPAS with RF, seed 0:

```bash
python explainer_train.py --dataset compas --model RF --seed 0
python generate_cf.py --dataset compas --model RF --seed 0 --instance-num 1000 \
  --cf-method dp_nice --epsilon-total 1.0 --max-queries 1000 --accounting zcdp --delta 1e-5 \
  --k 3 --epsilon-split 0.25 --prediction-radius 0.1 --prediction-rate 0.5
```

## Results

Everything below was generated by the scripts above from the aggregated results of all runs: 5 datasets × 3 classifiers, 5 seeds. The per-run outputs are not included. Tables come as LaTeX (`.tex`) and CSV; `*_demo.tex` files compile a table on its own. Figures come as PDF and PNG.

| Folder | Contents |
|---|---|
| [`results/tables/all_datasets/`](results/tables/all_datasets/) | One table per classifier with every dataset: NICE and DP-NICE at each ε. `paper_table_<model>`: k = 1; `_k1_3_5`: k ∈ {1, 3, 5}; `_dpc`: with DPC. |
| [`results/tables/per_dataset/`](results/tables/per_dataset/) | One table per dataset × classifier: NICE, then per ε DPC and DP-NICE at k = 1, 3, 5. |
| [`results/tables/dpc/`](results/tables/dpc/) | DPC's ε ablation: every metric at ε ∈ {0.1, 1, 5, 10, ∞} (ε = ∞ is the noise-free release) for every dataset (`dpc_table_<model>.csv/.tex`, mean and std over seeds; AIA for RF on Adult, ACS Income and COMPAS), and its trend over ε per dataset (`dpc_trend_<dataset>`). |
| [`results/pareto/fixed/`](results/pareto/fixed/) | Utility vs privacy trade-off with fixed normalisation (the paper's version). `<dataset>_tradeoff_k` shows the scores over ε and the Pareto plane per classifier. [`planes/`](results/pareto/fixed/planes/) has one plane per dataset × classifier, LaTeX figures `figure_<model>.tex`, a shared legend and the metric weights ([`planes/README.md`](results/pareto/fixed/planes/README.md)). `scores_k.csv` lists every score. |
| [`results/pareto/minmax/`](results/pareto/minmax/) | The same with min-max normalisation. |
| [`results/elo/`](results/elo/) | Elo (Bradley–Terry) ratings of NICE, DP-NICE (k = 1, 3, 5) and DPC from pairwise per-metric comparisons, with 95% bootstrap intervals: overall, utility and privacy metrics (`elo_methods`) and per classifier (`elo_by_classifier`). Also `elo_ratings.csv` and `win_rates.csv`. |
| [`results/ablations/`](results/ablations/) | Ablations, summarised in [`README.md`](results/ablations/README.md). |

The ablation files:

| File | Contents |
|---|---|
| [`s_selection.csv`](results/ablations/s_selection.csv), [`s_selection_per_dataset.csv`](results/ablations/s_selection_per_dataset.csv) | Choice of the budget split s: Pareto fronts won per split. |
| [`r_selection.csv`](results/ablations/r_selection.csv) | Choice of the prediction radius r: realised prediction rate per r. |
| [`pr_ablation.csv`](results/ablations/pr_ablation.csv) | Planned prediction rate PR ∈ {0, 0.25, 0.5, 0.75}. |
| [`realised_pr.csv`](results/ablations/realised_pr.csv), [`realised_vs_planned_pr.pdf`](results/ablations/realised_vs_planned_pr.pdf) | Realised against planned prediction rate. |
| [`k_ablation.csv`](results/ablations/k_ablation.csv) | Number of neighbours k ∈ {1, 3, 5}. |
| DPC ε ablation ([`results/tables/dpc/`](results/tables/dpc/)) | DPC's privacy budget ε ∈ {0.1, 1, 5, 10, ∞}, per classifier: [`dpc_table_RF.csv`](results/tables/dpc/dpc_table_RF.csv), [`dpc_table_NN.csv`](results/tables/dpc/dpc_table_NN.csv), [`dpc_table_XGBoost.csv`](results/tables/dpc/dpc_table_XGBoost.csv), with trend plots `dpc_trend_<dataset>`. |
| [`all_configurations/`](results/ablations/all_configurations/) | Every NICE and DP-NICE configuration per dataset × classifier (each s, r, manager, PR and k), mean ± std over seeds. DPC is in [`results/tables/dpc/`](results/tables/dpc/). |

## Third-party code

- [`nice/`](nice/) is the NICE implementation (Apache License 2.0, [`nice/LICENSE.txt`](nice/LICENSE.txt)), and [`dpnice/`](dpnice/) is derived from it.
- The ensemble MIA ([`run_ensemble_mia.py`](run_ensemble_mia.py)) uses the attackers of [Synth-MIA](https://github.com/joshward96/Synth-MIA) (Ward et al., arXiv:2509.18014), which is not included here; see Setup.
- [`aia/recon.py`](aia/recon.py) reimplements the reconstruction attack of Annamalai, Gadotti and Rocher (USENIX Security 2024).

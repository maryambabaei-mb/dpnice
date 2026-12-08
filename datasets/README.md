# Datasets folder

Put the raw CSVs here, named after the registry key. Nothing in this folder is
generated — the loader only reads.

| `--dataset` | file | target column | source |
|---|---|---|---|
| `adult` | `adult.csv` | `income` (`>50K`) | UCI Adult / Census Income |
| `heloc` | `heloc.csv` | `RiskPerformance` (`Good`) | FICO HELOC challenge |
| `compas` | `compas.csv` | `two_year_recid` | ProPublica COMPAS |
| `acs_income` | `acs_income.csv` | `PINCP` | folktables `ACSIncome` |
| `acs_pub_coverage` | `acs_pub_coverage.csv` | `PUBCOV` | folktables `ACSPublicCoverage` |
| `GiveMeSomeCredit` | `GiveMeSomeCredit.csv` | `SeriousDlqin2yrs` | Kaggle Give Me Some Credit |

Expected column names are the canonical ones for each release; they are listed
per dataset in [`dataloader/registry.py`](../dataloader/registry.py). If your
copy uses different names, either rename the CSV columns or edit the spec — the
loader raises with the columns it actually found, so mismatches are obvious
rather than silent.

The two ACS datasets are normally produced by `folktables` rather than
downloaded; dump the frame it returns to CSV, keeping the feature columns and
the target column named as above.

Files are gitignored: `*.csv` here is data, not source.

# Pareto planes (one per dataset x model)

Source: `all_results.csv (aggregate_results.py --v2)`  
Normalisation: **minmax** (min-max over candidates, 1 = best candidate).  
Candidates: NICE; DP-NICE (predictive, zCDP, r = 0.1, PR = 0.5, s = 0.25) at k = 1, 3, 5 and eps = 0.1, 1, 5, 10; DPC at the same eps.  
Print size 1.6 x 1.62 in, 8 pt text: four per row with `\includegraphics[width=0.245\textwidth]`, `legend.pdf` under the row. Filled / black outline = on the Pareto front. Weights per figure (utility | privacy, each summing to 1):

- `compas_RF_pareto.pdf/.png` - COMPAS, RF: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.12, M_0 0.12, M_1 0.12, Ens. AUC 0.12, Ens. TPR@1% 0.12, cf-dist. AUC 0.12, cf-dist. TPR@1% 0.12, AIA 0.12
- `compas_NN_pareto.pdf/.png` - COMPAS, NN: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `compas_XGBoost_pareto.pdf/.png` - COMPAS, XGBoost: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `heloc_RF_pareto.pdf/.png` - HELOC, RF: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `heloc_NN_pareto.pdf/.png` - HELOC, NN: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `heloc_XGBoost_pareto.pdf/.png` - HELOC, XGBoost: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `adult_RF_pareto.pdf/.png` - Adult, RF: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.12, M_0 0.12, M_1 0.12, Ens. AUC 0.12, Ens. TPR@1% 0.12, cf-dist. AUC 0.12, cf-dist. TPR@1% 0.12, AIA 0.12
- `adult_NN_pareto.pdf/.png` - Adult, NN: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `adult_XGBoost_pareto.pdf/.png` - Adult, XGBoost: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `acs_income_RF_pareto.pdf/.png` - ACS Income, RF: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.12, M_0 0.12, M_1 0.12, Ens. AUC 0.12, Ens. TPR@1% 0.12, cf-dist. AUC 0.12, cf-dist. TPR@1% 0.12, AIA 0.12
- `acs_income_NN_pareto.pdf/.png` - ACS Income, NN: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `acs_income_XGBoost_pareto.pdf/.png` - ACS Income, XGBoost: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `GiveMeSomeCredit_RF_pareto.pdf/.png` - GiveMeSomeCredit, RF: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `GiveMeSomeCredit_NN_pareto.pdf/.png` - GiveMeSomeCredit, NN: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14
- `GiveMeSomeCredit_XGBoost_pareto.pdf/.png` - GiveMeSomeCredit, XGBoost: utility: Coverage 0.33, d_prox 0.33, d_plaus 0.33  |  privacy: d_min 0.14, M_0 0.14, M_1 0.14, Ens. AUC 0.14, Ens. TPR@1% 0.14, cf-dist. AUC 0.14, cf-dist. TPR@1% 0.14

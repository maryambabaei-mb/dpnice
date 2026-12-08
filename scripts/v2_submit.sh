#!/bin/bash
# Submit the v2 campaign for one dataset.
#
#     bash scripts/v2_submit.sh <dataset>                       # generate, ensemble, cfdist
#     bash scripts/v2_submit.sh <dataset> generate ensemble     # chosen stages only
#     DRY_RUN=1 bash scripts/v2_submit.sh <dataset>             # print the sbatch calls only
#     V2_STAGE=pr V2_SPLITS=<s*> V2_RADII=<r*> bash scripts/v2_submit.sh <dataset>   # PR ablation
#     V2_STAGE=pr0 V2_SPLITS=<s*> V2_RADII=<r*> bash scripts/v2_submit.sh <dataset>  # stage E
#     ARRAY_LIMIT=50 bash scripts/v2_submit.sh <dataset>        # at most 50 tasks at once
#     TIME_GENERATE=00:40:00 TIME_ENSEMBLE=00:15:00 TIME_CFDIST=00:50:00 bash scripts/v2_submit.sh <dataset>
#         per-stage --time, sized from measured sacct Elapsed (default: the #SBATCH
#         line of each stage script, a generous upper bound)
#     MEM_GENERATE=2G MEM_ENSEMBLE=2G MEM_CFDIST=2G ...         per-stage --mem-per-cpu (from MaxRSS)
#     V2_MODELS="RF" ... / V2_MODELS="NN XGBoost" ...           submit models separately (own limits)
#
# The ensemble MIA waits for generation (afterany: a task whose CFs are
# missing fails on its own, the others run); the cf-distance MIA builds
# its own runs and starts at once. Every stage skips work that is already done
# so re-submitting after a
# failure only computes what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
DATASET="${1:?usage: bash scripts/v2_submit.sh <dataset> [generate] [ensemble] [cfdist]}"
shift
stages=("$@"); (( ${#stages[@]} )) || stages=(generate ensemble cfdist)
source scripts/v2_grid.sh

n=$(v2_n_tasks "$DATASET")
array="0-$(( n - 1 ))${ARRAY_LIMIT:+%$ARRAY_LIMIT}"
echo "v2 stage=$V2_STAGE $DATASET: seeds=${V2_SEEDS[*]} models=$(v2_models_for "$DATASET")" \
     "eps_tot=${V2_TOTALS[*]} splits=${V2_SPLITS[*]} radii=${V2_RADII[*]} PR=${V2_RATES[*]}" \
     "-> $n tasks per stage"

submit() { if [[ -n "${DRY_RUN:-}" ]]; then echo "  sbatch $*" >&2; echo DRY; else sbatch "$@"; fi; }
tag="v2${V2_STAGE/main/}${V2_MODELS:+_${V2_MODELS// /}}"
gen_job=""
for stage in "${stages[@]}"; do
    case "$stage" in
        generate) script=scripts/v2_generate.sh; dep=(); t=${TIME_GENERATE:-}; mem=${MEM_GENERATE:-} ;;
        ensemble) script=scripts/v2_ensemble.sh; t=${TIME_ENSEMBLE:-}; mem=${MEM_ENSEMBLE:-}
                  dep=(); [[ -n "$gen_job" && "$gen_job" != DRY ]] && dep=(--dependency="afterany:$gen_job") ;;
        cfdist)   script=scripts/v2_cfdist.sh; dep=(); t=${TIME_CFDIST:-}; mem=${MEM_CFDIST:-} ;;
        *) echo "unknown stage $stage (generate | ensemble | cfdist)" >&2; exit 2 ;;
    esac
    jid=$(submit --parsable --export=ALL --job-name="${tag}_${stage}_${DATASET}" \
                 --array="$array" ${t:+--time=$t} ${mem:+--mem-per-cpu=$mem} \
                 ${dep[@]+"${dep[@]}"} "$script" "$DATASET")
    echo "$stage  array=$array${t:+  time=$t}${mem:+  mem=$mem}  job $jid"
    if [[ "$stage" == generate ]]; then gen_job=$jid; fi
done
exit 0

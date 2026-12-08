#!/bin/bash
# Submit the reconstruction attack and, after it, the merge.
#
#     bash scripts/recon_submit.sh                     # full grid (see recon_common.sh)
#     RECON_EPSILONS="1.0" N_GAMES=20 bash scripts/recon_submit.sh   # pilot
#     bash scripts/recon_submit.sh merge               # only the merge
#     DRY_RUN=1 bash scripts/recon_submit.sh           # print the sbatch calls only
#     RECON_TIME=00:40:00 bash scripts/recon_submit.sh # --time per slice task (default: recon_slurm.sh's)
#     RECON_MEM=2G bash scripts/recon_submit.sh        # --mem-per-cpu per slice task
#     RECON_QI=all bash scripts/recon_submit.sh        # numeric features binned too
#
# Grids larger than MAX_ARRAY tasks go out as several arrays, each with
# ARRAY_OFFSET set. The merge waits for all of them with afterany, so it runs
# even if some slices failed, and reports which pairs are incomplete.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PROJECT_ROOT="$(pwd)"
RECON_SUBMIT_ONLY=1 source scripts/recon_common.sh

submit() { if [[ -n "${DRY_RUN:-}" ]]; then echo "sbatch $*" >&2; echo DRY; else sbatch "$@"; fi; }

n_tasks=$(( ${#R_DATASETS[@]} * ${#R_METHODS[@]} * N_SLICES ))
echo "quasi-identifiers: $RECON_QI${QI_TAG:+ (files tagged $QI_TAG)}"
echo "${#R_DATASETS[@]} dataset(s) x ${#R_METHODS[@]} method(s) x $N_SLICES slice(s)" \
     "of $GAMES_PER_TASK games = $n_tasks tasks"

jobs=()
if [[ "${1:-}" != merge ]]; then
    for (( offset = 0; offset < n_tasks; offset += MAX_ARRAY )); do
        size=$(( n_tasks - offset < MAX_ARRAY ? n_tasks - offset : MAX_ARRAY ))
        jid=$(submit --parsable --export=ALL,ARRAY_OFFSET=$offset --job-name="$JOB_PREFIX" \
                     ${RECON_TIME:+--time=$RECON_TIME} ${RECON_MEM:+--mem-per-cpu=$RECON_MEM} \
                     --array="0-$(( size - 1 ))${ARRAY_LIMIT:+%$ARRAY_LIMIT}" \
                     scripts/recon_slurm.sh)
        echo "attack  tasks $offset..$(( offset + size - 1 ))  job $jid"
        jobs+=("$jid")
    done
fi
dep=()
(( ${#jobs[@]} )) && dep=(--dependency="afterany:$(IFS=:; echo "${jobs[*]}")")
mid=$(submit --parsable --export=ALL --job-name="${JOB_PREFIX}_merge" ${dep[@]+"${dep[@]}"} \
             scripts/recon_merge_slurm.sh)
echo "merge   job $mid"

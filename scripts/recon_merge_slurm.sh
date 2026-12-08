#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/%x_%j.out
# Merge the slices of every (dataset, method) into the final result:
#   aia_results/<dataset>/<model>/seed_<seed>/recon_<secret>_<label>_cond[_qiall_bins<B>]_seed<seed>.{json,csv}
# (the _qiall_bins<B> tag only with RECON_QI=all).
# A (dataset, method) with missing games is reported and left unmerged; rerun
# its slices (the array skips finished ones) and then this job again.
set -uo pipefail
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/recon_common.sh"

failed=0
for pair in "${R_DATASETS[@]}"; do
    DATASET=${pair%%:*}; SENSITIVE=${pair#*:}
    for method in "${R_METHODS[@]}"; do
        method_args "$method"
        echo "== merge qi=$RECON_QI $DATASET $SENSITIVE $LABEL"
        "$PYTHON" run_recon.py --dataset "$DATASET" --sensitive "$SENSITIVE" \
            --model "$RECON_MODEL" --seed "$RECON_SEED" "${METHOD_ARGS[@]}" \
            --n-games "$N_GAMES" --n-queries "$N_QUERIES" ${QI_ARGS[@]+"${QI_ARGS[@]}"} --merge \
            --out-dir "$PROJECT_ROOT/$RECON_OUT" \
            | grep -E "merged|_accuracy |_auc |saved" \
            || { echo "FAILED merge $DATASET $LABEL" >&2; failed=$(( failed + 1 )); }
    done
done
echo "done: $failed merge(s) failed"
(( failed == 0 ))

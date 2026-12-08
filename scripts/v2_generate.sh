#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/%x_%A_%a.out
# v2: generate counterfactuals for one (seed, model, eps_tot, split) task.
# Submit with scripts/v2_submit.sh. Runs that already finished (their CF file
# and summary entry exist) are skipped.
set -uo pipefail
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/v2_common.sh" "${1:-}"

Q=$(queries_for_seed)
if [[ "$Q" != "$V2_Q" ]]; then
    echo "$DATASET seed $SEED: the eval split gives Q=$Q, not $V2_Q; the labels would not match" >&2
    exit 1
fi
read -r -a labels <<< "$(v2_labels 1)"
echo "v2 generate stage=$V2_STAGE $DATASET seed=$SEED model=$MODEL eps_tot=$EPS split=$SPLIT runs=${#labels[@]}"

failed=0
for label in "${labels[@]}"; do
    if [[ "$label" == nice ]]; then ARGS=(--cf-method nice)
    else dp_args "$label" || { echo "FAILED $label: bad label" >&2; failed=$(( failed + 1 )); continue; }; fi
    echo "--- $label"
    "$PYTHON" generate_cf.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" \
        --instance-num "$V2_Q" --artifact-dir "$TASK_DIR" --skip-existing "${ARGS[@]}" \
        || { echo "FAILED $label" >&2; failed=$(( failed + 1 )); continue; }
    [[ -s "$TASK_DIR/$DATASET/$MODEL/cf_files/$label.csv" ]] \
        || { echo "FAILED $label: no cf file under that name (label mismatch?)" >&2; failed=$(( failed + 1 )); }
done
echo "done: v2 generate $DATASET seed $SEED $MODEL eps $EPS split $SPLIT ($failed failed)"
(( failed == 0 ))

#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/%x_%A_%a.out
# v2: cf-distance MIA (Pawelczyk et al.) for one (seed, model, eps_tot, split)
# task. The attack queries the explainer with V2_N_CANDIDATES members and as
# many non-members (2 x 500 = Q = 1000 queries), under the same manager and
# budget as the generated run with the same label. Finished results are skipped.
set -uo pipefail
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/v2_common.sh" "${1:-}"

(( 2 * V2_N_CANDIDATES == V2_Q )) \
    || { echo "2 x V2_N_CANDIDATES must equal V2_Q, so the labels match the generated runs" >&2; exit 1; }
read -r -a labels <<< "$(v2_labels 1)"
echo "v2 cfdist stage=$V2_STAGE $DATASET seed=$SEED model=$MODEL eps_tot=$EPS split=$SPLIT runs=${#labels[@]}"

out="$V2_MIA/$DATASET/$MODEL/seed_$SEED"
failed=0
for label in "${labels[@]}"; do
    if [[ "$label" == nice ]]; then ARGS=(--cf-method nice)
    else dp_args "$label" || { echo "FAILED $label: bad label" >&2; failed=$(( failed + 1 )); continue; }; fi
    echo "--- $label"
    "$PYTHON" run_cfdist_attack.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" \
        --artifact-dir "$TASK_DIR" --n-candidates "$V2_N_CANDIDATES" --out-dir "$V2_MIA" \
        --skip-existing "${ARGS[@]}" \
        || { echo "FAILED cfdist $label" >&2; failed=$(( failed + 1 )); continue; }
    [[ -s "$out/cfdist_$label.json" ]] \
        || { echo "FAILED cfdist $label: no result under that name (label mismatch?)" >&2; failed=$(( failed + 1 )); }
done
echo "done: v2 cfdist $DATASET seed $SEED $MODEL eps $EPS split $SPLIT ($failed failed)"
(( failed == 0 ))

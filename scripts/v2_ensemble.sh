#!/bin/bash
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --output=logs/%x_%A_%a.out
# v2: no-box ensemble MIA on the counterfactuals of one (seed, model, eps_tot,
# split) task. The CF files are exported as synthetic data (with the seed's
# member / holdout sets, which are seeded), then
# attacked. run_ensemble_mia.py skips results that exist.
set -uo pipefail
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/v2_common.sh" "${1:-}"
"$PYTHON" -c "import torch, tqdm" \
    || { echo "torch / tqdm missing from $VENV" >&2; exit 1; }
export TQDM_DISABLE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

read -r -a want <<< "$(v2_labels 1)"
cf_dir="$TASK_DIR/$DATASET/$MODEL/cf_files"
labels=(); missing_cf=()
for label in "${want[@]}"; do
    if [[ -s "$cf_dir/$label.csv" ]]; then labels+=("$label"); else missing_cf+=("$label"); fi
done
echo "v2 ensemble stage=$V2_STAGE $DATASET seed=$SEED model=$MODEL eps_tot=$EPS split=$SPLIT" \
     "releases=${#labels[@]} missing=${#missing_cf[@]}"
if (( ${#missing_cf[@]} )); then
    echo "no CF file for: ${missing_cf[*]} -- did v2_generate finish?" >&2
    exit 1
fi

seed_dir="$V2_ENS_DATA/$DATASET/$MODEL/$SEED"
export_needed=()
for label in "${labels[@]}"; do
    [[ -s "$seed_dir/$label/synth_1x.csv" ]] || export_needed+=("$label")
done
if (( ${#export_needed[@]} )) || [[ ! -s "$seed_dir/mem_set.csv" ]]; then
    (( ${#export_needed[@]} )) || export_needed=("${labels[0]}")
    "$PYTHON" scripts/export_ensemble_mia.py --dataset "$DATASET" --model "$MODEL" \
        --seed "$SEED" --artifact-dir "$TASK_DIR" --n-members "$V2_N_MEMBERS" \
        --out-dir "$V2_ENS_DATA" --labels "${export_needed[@]}" \
        || { echo "FAILED export" >&2; exit 1; }
fi
force=(); [[ "${FORCE:-0}" == "1" ]] && force=(--force)
"$PYTHON" run_ensemble_mia.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" \
    --labels "${labels[@]}" --attack-sizes "$V2_ATTACK_SIZE" \
    --data-dir "$V2_ENS_DATA" --out-dir "$V2_MIA" ${force[@]+"${force[@]}"}
status=$?
echo "done: v2 ensemble $DATASET seed $SEED $MODEL eps $EPS split $SPLIT (exit $status)"
exit $status

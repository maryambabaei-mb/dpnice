#!/bin/bash
#SBATCH --time=01:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/%x_%A_%a.out
# =====================================================================
# Linear reconstruction attack (Annamalai et al. 2024) on counterfactuals.
# Submit with scripts/recon_submit.sh, which sizes the array and queues the
# merge. One task = one (dataset, method, slice of games):
#
#   datasets  RECON_DATASETS  "adult:sex acs_income:SEX compas:sex"
#   methods   nice + dp_nice at each k in RECON_KS x epsilon in
#             RECON_EPSILONS, split RECON_SPLIT
# Grids over MAX_ARRAY tasks are submitted as several arrays; ARRAY_OFFSET
# shifts this array's indices into the global task list.
#   slices    N_GAMES / GAMES_PER_TASK, last index varying fastest
#
# Games are seeded by their index, so the slices add up to exactly the games
# one unsliced run would play. A slice whose part file exists is skipped
# unless FORCE=1.
# =====================================================================
set -uo pipefail
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/recon_common.sh"

idx=$(( ${SLURM_ARRAY_TASK_ID:?submit with scripts/recon_submit.sh} + ${ARRAY_OFFSET:-0} ))
total=$(( ${#R_DATASETS[@]} * ${#R_METHODS[@]} * N_SLICES ))
(( idx < total )) || { echo "index $idx out of range ($total tasks)" >&2; exit 1; }
slice=$(( idx % N_SLICES )); rest=$(( idx / N_SLICES ))
method=${R_METHODS[$(( rest % ${#R_METHODS[@]} ))]}
pair=${R_DATASETS[$(( rest / ${#R_METHODS[@]} ))]}
DATASET=${pair%%:*}; SENSITIVE=${pair#*:}

start=$(( slice * GAMES_PER_TASK ))
count=$(( N_GAMES - start < GAMES_PER_TASK ? N_GAMES - start : GAMES_PER_TASK ))
method_args "$method"
echo "recon  qi=$RECON_QI dataset=$DATASET secret=$SENSITIVE method=$LABEL games=$start..$(( start + count - 1 ))"

part=$(printf "%s/%s/%s/%s/seed_%s/recon_parts/recon_%s_%s_cond%s_seed%s_games%04d-%04d.csv" \
       "$PROJECT_ROOT" "$RECON_OUT" "$DATASET" "$RECON_MODEL" "$RECON_SEED" "$SENSITIVE" "$LABEL" "$QI_TAG" \
       "$RECON_SEED" "$start" "$(( start + count - 1 ))")
if [[ "$FORCE" != "1" && -s "$part" ]]; then echo "skip (done) $part"; exit 0; fi

"$PYTHON" run_recon.py --dataset "$DATASET" --sensitive "$SENSITIVE" \
    --model "$RECON_MODEL" --seed "$RECON_SEED" "${METHOD_ARGS[@]}" \
    --n-games "$count" --game-start "$start" --n-queries "$N_QUERIES" \
    --n-records "$N_RECORDS" ${QI_ARGS[@]+"${QI_ARGS[@]}"} --part \
    --out-dir "$PROJECT_ROOT/$RECON_OUT" || exit 1
# The part file's name is built here and in run_recon.py; if they disagree the
# skip check above would never fire, so fail instead of passing silently.
[[ -s "$part" ]] || { echo "expected part file not written: $part (label mismatch?)" >&2; exit 1; }

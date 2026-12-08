# Shared setup for the v2 stage scripts. Sourced, not run.
# Roots: artifacts_v2/ (per-seed task trees, CF files), ensemble_data_v2/,
# mia_results_v2/. Trained models are read from artifacts/ through symlinks
# (dp_common.sh link_artifacts), never written.
DATASET="${1:-${DATASET:-}}"
[[ -n "$DATASET" ]] || { echo "usage: sbatch scripts/v2_<stage>.sh <dataset>" >&2; exit 2; }
source "$PROJECT_ROOT/scripts/v2_grid.sh" || exit 2

# dp_common.sh: venv / modules, link_artifacts, queries_for_seed. Its own grid
# variables are not used by the v2 scripts.
# V2_BASE (default: the project) holds the three v2 roots; set it only to test.
V2_BASE="${V2_BASE:-$PROJECT_ROOT}"
export TASK_ROOT="$V2_BASE/artifacts_v2"
export INSTANCE_NUM="$V2_Q"
source "$PROJECT_ROOT/scripts/dp_common.sh"
V2_ENS_DATA="$V2_BASE/ensemble_data_v2"
V2_MIA="$V2_BASE/mia_results_v2"

idx=${SLURM_ARRAY_TASK_ID:?submit with scripts/v2_submit.sh}
v2_decode "$DATASET" "$idx" || exit 1
TASK_DIR="$TASK_ROOT/seed_$SEED"
link_artifacts "$MODEL"

# DP-NICE flags for one run label (the inverse of v2_labels).
dp_args() {  # dp_args <label> -> sets ARGS
    local label="$1" r pr k
    # DPC (stage dpc): funcdpc_epsilon_<e>_k_<K>, budget spent once at fit.
    if [[ "$label" =~ ^funcdpc_epsilon_([^_]+)_k_([0-9]+)$ ]]; then
        ARGS=(--cf-method funcdpc --epsilon "${BASH_REMATCH[1]}" --k "${BASH_REMATCH[2]}")
        return 0
    fi
    # k comes from the label itself (stage k runs several k values per task)
    [[ "$label" =~ _k_([0-9]+)_split_ ]] || { echo "dp_args: no k in label $label" >&2; return 1; }
    k=${BASH_REMATCH[1]}
    ARGS=(--cf-method dp_nice --epsilon-total "$EPS" --max-queries "$V2_Q"
          --accounting zcdp --delta "$V2_DELTA" --k "$k" --epsilon-split "$SPLIT")
    if [[ "$label" =~ ^dp_nice_pred([0-9.]+)_q[0-9]+_zcdp(_pr([0-9.]+))?_epsilon ]]; then
        r=${BASH_REMATCH[1]}; pr=${BASH_REMATCH[3]:-0.5}
        ARGS+=(--prediction-radius "$r" --prediction-rate "$pr")
    fi
}

# Shared settings for scripts/dp_1_train.sh and the v2_*.sh stage scripts.
# Sourced, not run. Every setting can be overridden from the environment:
#     SEEDS="0 1" MODELS="RF" sbatch --array=0-1 scripts/dp_1_train.sh compas
# (the --array range must then match: seeds x models).

DATASET="${DATASET:?usage: sbatch scripts/<stage>.sh <dataset>}"
read -r -a SEEDS       <<< "${SEEDS:-0 1 2 3 4}"
read -r -a EPSILONS    <<< "${EPSILONS:-0.01 0.1 1.0 5.0 10.0}"
read -r -a MODELS      <<< "${MODELS:-RF NN XGBoost}"
read -r -a KS          <<< "${KS:-1 3 5 10 20}"
read -r -a SPLITS      <<< "${SPLITS:-0.75 0.5 0.25}"
# Total-budget runs (epsilon = whole-run budget, divided over Q queries) are
# made for the epsilons in this list only.
read -r -a TOTALS      <<< "${TOTALS:-1.0 5.0 10.0}"
read -r -a ACCOUNTINGS <<< "${ACCOUNTINGS:-basic zcdp}"
# Predictive budget manager (generate_cf.py --prediction-radius): total-budget
# runs that answer a query from the cache when a valid released CF lies within
# r * d (d = number of features). Stage dp_2b_predict.sh: one run per
# radius x accounting x split, for the TOTALS epsilons only.
read -r -a PRED_RADII  <<< "${PRED_RADII:-0.02 0.05 0.1}"
read -r -a PRED_SPLITS <<< "${PRED_SPLITS:-${SPLITS[*]}}"
PRED_RATE="${PRED_RATE:-0.5}"            # expected share answered from the cache
INSTANCE_NUM="${INSTANCE_NUM:-1000}"     # explanations per run (and Q)
DELTA="${DELTA:-1e-5}"
N_CANDIDATES="${N_CANDIDATES:-500}"      # cf-distance attack: members and non-members each
N_MEMBERS="${N_MEMBERS:-2000}"           # ensemble MIA export: member rows
# Ensemble MIA: members = non-members = reference = n; needs 2n holdout rows.
read -r -a ATTACK_SIZES <<< "${ATTACK_SIZES:-500}"
FORCE="${FORCE:-0}"                      # 1 = recompute finished runs
ARTIFACTS="${ARTIFACTS:-$PROJECT_ROOT/artifacts}"
TASK_ROOT="${TASK_ROOT:-$PROJECT_ROOT/artifacts_tasks}"
VENV="${VENV:-$HOME/envs/dp-cf-env}"
PYTHON="$VENV/bin/python"

cd "$PROJECT_ROOT" || exit 1
mkdir -p logs

# -- environment: the Python the venv was built with ----------------------
if [[ ! -f "$VENV/pyvenv.cfg" ]]; then
    echo "no venv at VENV=$VENV (create it: python -m venv $VENV; $VENV/bin/pip install -r requirements.txt)" >&2; exit 1
fi
PYVER="$(sed -n 's/^version *= *\([0-9]*\.[0-9]*\).*/\1/p' "$VENV/pyvenv.cfg")"
if [[ -n "${MODULE_SETUP:-}" ]]; then
    eval "$MODULE_SETUP"   # e.g. MODULE_SETUP="module load python/3.13"
fi
source "$VENV/bin/activate"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -c "import numpy, sklearn" \
    || { echo "venv $VENV does not work under python/$PYVER" >&2; exit 1; }

# -- array index -> task ---------------------------------------------------
# Each stage's array is the product of some of these dimensions, the last
# one varying fastest:
#   dp_1_train     seed x model                  ( 5 x 3         =  15)
#   dp_2_generate  seed x epsilon x model x k    ( 5 x 5 x 3 x 5 = 375)
#   dp_2b_predict  seed x total-eps x model x k  ( 5 x 3 x 3 x 5 = 225)
#   dp_3_attack    seed x epsilon x model        ( 5 x 5 x 3     =  75)
#   dp_4_ensemble  seed x epsilon x model        ( 5 x 5 x 3     =  75)
# array_size <dims...> prints the task count; decode_task <dims...> sets
# SEED, EPS, MODEL, K (and FIRST_EPS / FIRST_K / IN_TOTALS / TASK_DIR).
_dim_len() {
    case "$1" in
        seed) echo ${#SEEDS[@]} ;;  eps) echo ${#EPSILONS[@]} ;;
        model) echo ${#MODELS[@]} ;; k) echo ${#KS[@]} ;;
        teps) echo ${#TOTALS[@]} ;;
        *) echo "unknown dimension $1" >&2; exit 2 ;;
    esac
}
array_size() { local n=1 d; for d in "$@"; do n=$(( n * $(_dim_len "$d") )); done; echo $n; }

decode_task() {
    local idx="${SLURM_ARRAY_TASK_ID:?submit with sbatch --array}"
    local total; total=$(array_size "$@")
    if (( idx >= total )); then
        echo "array index $idx out of range: $* has $total tasks" >&2; exit 1
    fi
    SEED=${SEEDS[0]}; EPS=""; MODEL=""; K=""; FIRST_EPS=1; FIRST_K=1
    local rest=$idx i d n
    for (( i = $#; i >= 1; i-- )); do         # last dimension varies fastest
        d=${!i}; n=$(_dim_len "$d")
        local j=$(( rest % n )); rest=$(( rest / n ))
        case "$d" in
            seed)  SEED=${SEEDS[$j]} ;;
            eps)   EPS=${EPSILONS[$j]}; FIRST_EPS=$(( j == 0 )) ;;
            teps)  EPS=${TOTALS[$j]}; FIRST_EPS=0 ;;
            model) MODEL=${MODELS[$j]} ;;
            k)     K=${KS[$j]}; FIRST_K=$(( j == 0 )) ;;
        esac
    done
    IN_TOTALS=0
    local t; for t in "${TOTALS[@]}"; do [[ "$t" == "$EPS" ]] && IN_TOTALS=1; done
    TASK_DIR="$TASK_ROOT/seed_$SEED"
}

# Exclusive lock on a file for the rest of the calling shell: tasks of the
# same seed/model serialise on it. Python's fcntl, since flock(1) is not
# everywhere.
with_lock() {  # with_lock <lockfile> <command...>
    local lockfile="$1"; shift
    "$PYTHON" -c '
import fcntl, subprocess, sys
with open(sys.argv[1], "w") as h:
    fcntl.flock(h, fcntl.LOCK_EX)
    sys.exit(subprocess.call(sys.argv[2:]))' "$lockfile" "$@"
}

# cf_files/ names carry no seed, so each seed gets its own tree, with the
# shared read-only artifacts symlinked in. Tasks of the same seed run this
# concurrently, so a link that already exists is left alone.
link_artifacts() {  # link_artifacts <model>
    local model="$1" f src dst
    mkdir -p "$TASK_DIR/$DATASET/$model"
    # [[ -e ]] is false for a broken link (one copied from another machine),
    # so drop it first: plain ln -s would fail on the existing name.
    dst="$TASK_DIR/$DATASET/dataset_loaded_$SEED.joblib"
    [[ -L "$dst" && ! -e "$dst" ]] && rm -f "$dst"
    [[ -e "$dst" ]] || ln -s "$ARTIFACTS/$DATASET/dataset_loaded_$SEED.joblib" "$dst" 2>/dev/null
    for f in model explainer; do
        for src in "$ARTIFACTS/$DATASET/$model/${f}_$SEED.joblib" \
                   "$ARTIFACTS/$DATASET/$model/${f}_${SEED}"_*.joblib; do
            [[ -e "$src" ]] || continue
            dst="$TASK_DIR/$DATASET/$model/$(basename "$src")"
            [[ -L "$dst" && ! -e "$dst" ]] && rm -f "$dst"
            [[ -e "$dst" ]] || ln -s "$src" "$dst" 2>/dev/null
        done
    done
    [[ -e "$TASK_DIR/$DATASET/dataset_loaded_$SEED.joblib" ]] || {
        echo "no trained artifacts for $DATASET seed $SEED -- run dp_1_train.sh first" >&2; exit 1; }
}

# Q for total-budget runs: the explanations actually requested, i.e.
# INSTANCE_NUM capped at the eval split.
queries_for_seed() {
    "$PYTHON" -c "
from pathlib import Path
from dataloader import artifacts
d = artifacts.load_dataset_artifact('$DATASET', $SEED, Path('$TASK_DIR'))
print(min($INSTANCE_NUM, len(d.y_eval)))" | tail -1
}

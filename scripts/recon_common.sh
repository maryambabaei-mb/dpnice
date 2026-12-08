# Shared settings for recon_slurm.sh, recon_merge_slurm.sh and recon_submit.sh.
# Sourced, not run. Override any setting from the environment, e.g.
#     RECON_EPSILONS="1.0" N_GAMES=100 bash scripts/recon_submit.sh
read -r -a R_DATASETS <<< "${RECON_DATASETS:-adult:sex acs_income:SEX compas:sex}"
read -r -a R_EPSILONS <<< "${RECON_EPSILONS:-0.01 0.1 1.0 5.0 10.0}"
read -r -a R_KS <<< "${RECON_KS:-1 3}"
RECON_SPLIT="${RECON_SPLIT:-0.75}"
# Quasi-identifiers: 'categorical' (the default, the first campaign) or 'all'
# (numeric features binned into RECON_BINS quantile bins, the paper's setting).
# 'all' results carry _qiall_bins<B> in every filename, and their jobs are named
# recon_qiall*, so the two campaigns never share a file, a merge or a job name.
RECON_QI="${RECON_QI:-categorical}"
RECON_BINS="${RECON_BINS:-10}"
case "$RECON_QI" in
    categorical) QI_TAG=""; QI_ARGS=(); JOB_PREFIX=recon ;;
    all)         QI_TAG="_qiall_bins${RECON_BINS}"
                 QI_ARGS=(--qi all --bins "$RECON_BINS"); JOB_PREFIX=recon_qiall ;;
    *) echo "RECON_QI must be 'categorical' or 'all', got '$RECON_QI'" >&2; exit 2 ;;
esac
# A campaign may rename its jobs and write elsewhere (v2: v2_recon_qiall, aia_results_v2).
JOB_PREFIX="${RECON_JOB_PREFIX:-$JOB_PREFIX}"
RECON_OUT="${RECON_OUT:-aia_results}"  # relative to the project root
RECON_ACCOUNTING="${RECON_ACCOUNTING:-zcdp}"   # total / predictive specs only
RECON_DELTA="${RECON_DELTA:-1e-5}"
RECON_K="${RECON_K:-1}"                         # total / predictive specs only
RECON_MODEL="${RECON_MODEL:-RF}"
RECON_SEED="${RECON_SEED:-0}"
N_GAMES="${N_GAMES:-500}"              # the paper's repetitions
GAMES_PER_TASK="${GAMES_PER_TASK:-10}" # ~50 min for DP-NICE on adult
N_QUERIES="${N_QUERIES:-1000}"         # counterfactuals requested per game (m)
N_RECORDS="${N_RECORDS:-1000}"         # |D| (the paper's n)
FORCE="${FORCE:-0}"
N_SLICES=$(( (N_GAMES + GAMES_PER_TASK - 1) / GAMES_PER_TASK ))

MAX_ARRAY="${MAX_ARRAY:-1000}"         # tasks per sbatch array; larger grids are chunked

# NICE once, then DP-NICE at every (k, epsilon), per-query manager. RECON_SPECS
# replaces this list with explicit specs (v2):
#   nice
#   total:<eps_tot>                  total manager, H = N_QUERIES
#   pred:<r>:<eps_tot>[:<PR>]        predictive manager (PR default 0.5)
#   dpc:<eps>[:<K>]                  Yang et al.'s DPC (funcdpc), epsilon spent once
#                                    at fit, hidden width K (default 8); eps may be inf
# Write numbers as run_recon.py prints them (epsilon 1.0 not 1, r 0.05, PR 0.25):
# they are part of the file name, and recon_slurm.sh fails a task whose
# expected part file was not written.
if [[ -n "${RECON_SPECS:-}" ]]; then
    read -r -a R_METHODS <<< "$RECON_SPECS"
else
    R_METHODS=(nice)
    for k in "${R_KS[@]}"; do
        for e in "${R_EPSILONS[@]}"; do R_METHODS+=("dp_nice:$e:$k"); done
    done
fi

# method_args <method> sets LABEL (as run_recon.py names files) and METHOD_ARGS.
method_args() {
    local acc_tag=""; [[ "$RECON_ACCOUNTING" == zcdp ]] && acc_tag="_zcdp"
    if [[ "$1" == nice ]]; then
        LABEL=nice; METHOD_ARGS=(--cf-method nice)
    elif [[ "$1" == total:* ]]; then
        local eps=${1#total:}
        LABEL="dp_nice_q${N_QUERIES}${acc_tag}_epsilon_${eps}_k_${RECON_K}_split_${RECON_SPLIT}"
        METHOD_ARGS=(--cf-method dp_nice --epsilon-total "$eps" --max-queries "$N_QUERIES"
                     --accounting "$RECON_ACCOUNTING" --delta "$RECON_DELTA"
                     --k "$RECON_K" --epsilon-split "$RECON_SPLIT")
    elif [[ "$1" == dpc:* ]]; then
        local eps K
        IFS=: read -r _ eps K <<< "$1"
        K=${K:-8}
        LABEL="funcdpc_epsilon_${eps}_k_${K}"
        METHOD_ARGS=(--cf-method funcdpc --epsilon "$eps" --k "$K")
    elif [[ "$1" == pred:* ]]; then
        local r eps pr
        IFS=: read -r _ r eps pr <<< "$1"
        pr=${pr:-0.5}
        local pr_tag=""; [[ "$pr" != 0.5 ]] && pr_tag="_pr${pr}"
        LABEL="dp_nice_pred${r}_q${N_QUERIES}${acc_tag}${pr_tag}_epsilon_${eps}_k_${RECON_K}_split_${RECON_SPLIT}"
        METHOD_ARGS=(--cf-method dp_nice --epsilon-total "$eps" --max-queries "$N_QUERIES"
                     --accounting "$RECON_ACCOUNTING" --delta "$RECON_DELTA"
                     --prediction-radius "$r" --prediction-rate "$pr"
                     --k "$RECON_K" --epsilon-split "$RECON_SPLIT")
    else
        local rest=${1#dp_nice:}
        local eps=${rest%%:*} k=${rest#*:}
        LABEL="dp_nice_epsilon_${eps}_k_${k}_split_${RECON_SPLIT}"
        METHOD_ARGS=(--cf-method dp_nice --epsilon "$eps" --k "$k"
                     --epsilon-split "$RECON_SPLIT")
    fi
}

# Environment setup is skipped by recon_submit.sh, which runs on the login
# node only to size the array.
if [[ -z "${RECON_SUBMIT_ONLY:-}" ]]; then
    VENV="${VENV:-$HOME/envs/dp-cf-env}"
    PYTHON="$VENV/bin/python"
    cd "$PROJECT_ROOT" || exit 1
    mkdir -p logs
    [[ -f "$VENV/pyvenv.cfg" ]] || { echo "no venv at VENV=$VENV" >&2; exit 1; }
    PYVER="$(sed -n 's/^version *= *\([0-9]*\.[0-9]*\).*/\1/p' "$VENV/pyvenv.cfg")"
    if [[ -n "${MODULE_SETUP:-}" ]]; then
        eval "$MODULE_SETUP"   # e.g. MODULE_SETUP="module load python/3.13"
    fi
    source "$VENV/bin/activate"
    export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    # One CPU per task: keep BLAS/OpenMP from starting a thread per core.
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$PYTHON" -c "import numpy, scipy, sklearn" \
        || { echo "venv $VENV does not work under python/$PYVER" >&2; exit 1; }
fi

# v2 campaign grid. Sourced, not run, by
# v2_common.sh (inside jobs) and v2_submit.sh (at submission, to size the
# arrays), so both always agree. Override any setting from the environment.
#
# Stage A (main grid, default):
#   NICE; DP-NICE total manager; DP-NICE predictive manager at PR = 0.5;
#   k = 1, zCDP, eps_tot in V2_TOTALS, split in V2_SPLITS, radius in V2_RADII.
# Stage D (PR ablation):  V2_STAGE=pr     at V2_SPLITS=<s*> V2_RADII=<r*>
# Stage E (no realloc.):  V2_STAGE=pr0    at V2_SPLITS=<s*> V2_RADII=<r*>
# Stage F (k ablation):   V2_STAGE=k      at V2_SPLITS=<s*> V2_RADII=<r*>, PR = 0.5,
#                         k in V2_KS (default 3 5); predictive manager only
# Stage G (DPC baseline): V2_STAGE=dpc   Yang et al.'s DPC (funcdpc, mechanism
#                         version 2) at hidden width V2_DPC_K (default 8) and
#                         epsilon in V2_DPC_EPS (default 0.1 1.0 5.0 10.0 inf;
#                         inf = the non-private reference). One release per
#                         (seed, model, epsilon), spent once at fit; no split,
#                         no manager, so V2_SPLITS is a single placeholder.

V2_STAGE="${V2_STAGE:-main}"
# The lists are kept as exported strings (V2_*_LIST) as well as arrays: bash
# cannot export an array, so after `read -a V2_SPLITS` an sbatch --export=ALL
# would silently drop V2_SPLITS and the array tasks would run the default grid
# (this happened to the first PR-ablation submission, 2026-12-03). The tasks
# read the _LIST strings, which do reach them.
#   precedence: V2_SPLITS given as a string > inherited V2_SPLITS_LIST > default.
_v2_list() {  # _v2_list <name> <default>
    local n=$1 l="${1}_LIST"
    if [[ "$(declare -p "$n" 2>/dev/null)" =~ ^declare\ -[a-zA-Z]*a ]]; then
        echo "${!l:-$2}"                      # already an array (sourced before)
    elif [[ -n "${!n:-}" ]]; then echo "${!n}"
    else echo "${!l:-$2}"; fi
}
export V2_STAGE
export V2_SEEDS_LIST="$(_v2_list V2_SEEDS "0 1 2 3 4")"
export V2_TOTALS_LIST="$(_v2_list V2_TOTALS "0.1 1.0 5.0 10.0")"
export V2_SPLITS_LIST="$(_v2_list V2_SPLITS "0.25 0.5 0.75")"
export V2_RADII_LIST="$(_v2_list V2_RADII "0.02 0.05 0.1")"
export V2_KS_LIST="$(_v2_list V2_KS "3 5")"   # stage k only
export V2_DPC_EPS_LIST="$(_v2_list V2_DPC_EPS "0.1 1.0 5.0 10.0 inf")"   # stage dpc only
export V2_DPC_K="${V2_DPC_K:-8}"                                         # stage dpc only
[[ -n "${V2_PR_RATES:-}" ]] && export V2_PR_RATES
read -r -a V2_SEEDS    <<< "$V2_SEEDS_LIST"
read -r -a V2_TOTALS   <<< "$V2_TOTALS_LIST"
read -r -a V2_SPLITS   <<< "$V2_SPLITS_LIST"
read -r -a V2_RADII    <<< "$V2_RADII_LIST"
V2_K="${V2_K:-1}"                     # k of every stage except k
V2_ACCOUNTING="zcdp"
V2_DELTA="${V2_DELTA:-1e-5}"
V2_Q="${V2_Q:-1000}"                  # queries per run (instance-num and max-queries)
V2_N_CANDIDATES="${V2_N_CANDIDATES:-500}"   # cf-distance MIA: members = non-members; 2x = Q
V2_N_MEMBERS="${V2_N_MEMBERS:-2000}"        # ensemble MIA export
V2_ATTACK_SIZE="${V2_ATTACK_SIZE:-500}"

case "$V2_STAGE" in
    main) V2_RUN_NICE=1; V2_RUN_TOTAL=1; V2_RATES=(0.5) ;;
    pr)   V2_RUN_NICE=0; V2_RUN_TOTAL=0; read -r -a V2_RATES <<< "${V2_PR_RATES:-0.25 0.75}" ;;
    pr0)  V2_RUN_NICE=0; V2_RUN_TOTAL=0; read -r -a V2_RATES <<< "0" ;;
    k)    V2_RUN_NICE=0; V2_RUN_TOTAL=0; V2_RATES=(0.5) ;;
    dpc)  V2_RUN_NICE=0; V2_RUN_TOTAL=0; V2_RATES=(-)
          read -r -a V2_TOTALS <<< "$V2_DPC_EPS_LIST"
          V2_SPLITS=(-); V2_RADII=(-) ;;
    *) echo "V2_STAGE must be main, pr, pr0, k or dpc, got '$V2_STAGE'" >&2; return 2 2>/dev/null || exit 2 ;;
esac
# The k values a task runs: V2_KS for stage k, V2_K (1) for every other stage.
if [[ "$V2_STAGE" == k ]]; then read -r -a V2_KVALS <<< "$V2_KS_LIST"; else V2_KVALS=("$V2_K"); fi

# Models: GiveMeSomeCredit was trained for RF only.
v2_models_for() {
    if [[ -n "${V2_MODELS:-}" ]]; then echo "$V2_MODELS"
    elif [[ "$1" == GiveMeSomeCredit ]]; then echo "RF"
    else echo "RF NN XGBoost"; fi
}

# One task = (seed, model, eps_tot, split), split varying fastest.
v2_n_tasks() {  # v2_n_tasks <dataset>
    local models; read -r -a models <<< "$(v2_models_for "$1")"
    echo $(( ${#V2_SEEDS[@]} * ${#models[@]} * ${#V2_TOTALS[@]} * ${#V2_SPLITS[@]} ))
}

v2_decode() {  # v2_decode <dataset> <index>: sets SEED MODEL EPS SPLIT FIRST_CELL
    local models; read -r -a models <<< "$(v2_models_for "$1")"
    local i=$2 n
    n=$(v2_n_tasks "$1")
    (( i < n )) || { echo "array index $i out of range ($n tasks)" >&2; return 1; }
    local ns=${#V2_SPLITS[@]} ne=${#V2_TOTALS[@]} nm=${#models[@]}
    local js=$(( i % ns )); i=$(( i / ns ))
    local je=$(( i % ne )); i=$(( i / ne ))
    local jm=$(( i % nm )); i=$(( i / nm ))
    SPLIT=${V2_SPLITS[$js]}; EPS=${V2_TOTALS[$je]}; MODEL=${models[$jm]}; SEED=${V2_SEEDS[$i]}
    # NICE (no budget, no split) once per (seed, model): in its first cell.
    FIRST_CELL=$(( js == 0 && je == 0 ))
}

# The run labels of one task, exactly as generate_cf.py names them (checked in
# tests/test_v2_labels.py): v2_labels <with_nice 0|1>
v2_labels() {
    local out=() r pr kk
    if [[ "$V2_STAGE" == dpc ]]; then echo "funcdpc_epsilon_${EPS}_k_${V2_DPC_K}"; return; fi
    (( $1 && V2_RUN_NICE && FIRST_CELL )) && out+=(nice)
    for kk in "${V2_KVALS[@]}"; do
        (( V2_RUN_TOTAL )) && out+=("dp_nice_q${V2_Q}_zcdp_epsilon_${EPS}_k_${kk}_split_${SPLIT}")
        for pr in "${V2_RATES[@]}"; do
            local tag=""; [[ "$pr" != 0.5 ]] && tag="_pr${pr}"
            for r in "${V2_RADII[@]}"; do
                out+=("dp_nice_pred${r}_q${V2_Q}_zcdp${tag}_epsilon_${EPS}_k_${kk}_split_${SPLIT}")
            done
        done
    done
    echo "${out[@]}"
}

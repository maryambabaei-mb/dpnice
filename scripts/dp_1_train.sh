#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out
# =====================================================================
# Build the dataset split and train the models, from scratch.
# One task per (seed, model): 5 x 3 = 15 tasks.
#
#     sbatch scripts/dp_1_train.sh <dataset>
#
# The dataset artifact of a seed is built once, by whichever of that seed's
# tasks gets there first (the others wait on a lock and reuse it). It is
# rebuilt if it is older than dataloader/registry.py, i.e. if the declared
# public domain changed. The task ends by checking that the domain is fully
# declared -- DP-NICE refuses to run otherwise.
# =====================================================================
set -uo pipefail
DATASET="${1:-${DATASET:-}}"
if [[ -n "${PROJECT_ROOT:-}" ]]; then :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
source "$PROJECT_ROOT/scripts/dp_common.sh"

decode_task seed model
echo "train  dataset=$DATASET seed=$SEED model=$MODEL"

# -- the seed's dataset split, built once -------------------------------
mkdir -p "$ARTIFACTS/$DATASET"
with_lock "$ARTIFACTS/$DATASET/.dataset_$SEED.lock" "$PYTHON" - "$DATASET" "$SEED" "$ARTIFACTS" <<'EOF' || exit 1
import sys
from pathlib import Path
from dataloader import artifacts, public_domain_for
from explainer_train import get_dataset
ds, seed, root = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
path = artifacts.dataset_path(ds, seed, root)
registry = Path("dataloader/registry.py")
stale = path.exists() and path.stat().st_mtime < registry.stat().st_mtime
data = get_dataset(ds, seed, None, root, (0.6, 0.2, 0.2), stale)
dom = public_domain_for(data, warn=True)
if not dom.all_declared():
    sys.exit(f"{ds} seed {seed}: public domain not fully declared:\n{dom.describe()}")
print(f"{ds} seed {seed}: public domain fully declared")
EOF
# FORCE does not rebuild the split (other tasks of this seed may be reading
# it); delete artifacts/<dataset>/dataset_loaded_<seed>.joblib for that.

# Resume: a model whose explainer artifact exists and is newer than the split
# is not retrained (FORCE=1 does). One older than the split was trained on a
# previous split and is redone.
done_file=$(ls "$ARTIFACTS/$DATASET/$MODEL/explainer_$SEED.joblib" \
               "$ARTIFACTS/$DATASET/$MODEL/explainer_${SEED}"_*.joblib 2>/dev/null | head -1)
split_file="$ARTIFACTS/$DATASET/dataset_loaded_$SEED.joblib"
if [[ "$FORCE" != "1" && -n "$done_file" && "$done_file" -nt "$split_file" ]]; then
    echo "skip (done) $done_file"
else
    "$PYTHON" explainer_train.py --dataset "$DATASET" --model "$MODEL" --seed "$SEED" \
        --artifact-dir "$ARTIFACTS" || exit 1
fi
echo "done: train $DATASET seed $SEED $MODEL"

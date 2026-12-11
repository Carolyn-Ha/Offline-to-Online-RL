#!/bin/bash
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --job-name=p34_time
#SBATCH --time=04:00:00
#SBATCH --output=logs/p34_full_%j.out
#SBATCH --error=logs/p34_full_%j.err


set -eo pipefail

cd "$HOME/CORL"

module load miniconda/26.9.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate corl-legacy

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

nvidia-smi

python - <<'CHECK'
import torch
assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))
CHECK


SEED="${1:?Specify training seed}"
EVAL_SEED=$((10000 + SEED))

P34="experiments/p34_temporal/online_temporal.py"

run_schedule() {

    ARM="$1"
    START="$2"
    END="$3"
    LAM="$4"

    RUN="p34_${ARM}_s${SEED}_10k"
    ROOT="results/p34_temporal/online/${RUN}"

    test ! -e "$ROOT"

    echo "===== START $RUN ====="

    python -u "$P34" online \
        --name "$RUN" \
        --arm fixed \
        --lam "$LAM" \
        --window-start "$START" \
        --window-end "$END" \
        --seed "$SEED" \
        --steps 10000 \
        --eval-freq 100 \
        --eval-seed "$EVAL_SEED" \
        --episodes 10 \
        2>&1 | tee "logs/${RUN}.log"

    test -f "$ROOT/DONE.json"

    echo "===== DONE $RUN ====="
}

run_schedule zero      0    0      0.1
run_schedule always    0    10000  0.1
run_schedule early     0    1000   0.1
run_schedule middle    500  1500   0.1
run_schedule delayed   1000 2000   0.1
run_schedule low_fixed 0    10000  0.01

echo "ALL P3.4 FULL RUNS COMPLETE"

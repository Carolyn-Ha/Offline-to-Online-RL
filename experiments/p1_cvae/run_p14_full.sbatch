#!/bin/bash -l

#SBATCH --job-name=p14_cvae_full
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --array=4-6%2
#SBATCH --output=logs/p14_full_%A_%a.out
#SBATCH --error=logs/p14_full_%A_%a.err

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

SEED="${SLURM_ARRAY_TASK_ID}"
EVAL_SEED=$((10000 + SEED))

ROOT="results/p1_cvae/online"
SCRIPT="experiments/p1_cvae/online_study.py"

STEPS=10000
EVAL_FREQ=500
EPISODES=10
LAM=0.1

echo "===== P1.4 CONFIGURATION ====="
echo "Training seed: $SEED"
echo "Evaluation seed: $EVAL_SEED"
echo "Online steps: $STEPS"
echo "Base lambda: $LAM"

nvidia-smi

python - <<'PY'
import torch
import mujoco_py

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
PY

# Prevent accidental overwriting.

for ARM in cvae cvae_shuffled cvae_matched; do
    RUN="p14_${ARM}_s${SEED}_10k"

    if [ -e "$ROOT/$RUN" ]; then
        echo "STOP: Output already exists: $ROOT/$RUN"
        exit 1
    fi
done

# ==========================================
# Arm 1: CVAE adaptive
# Arm 2: CVAE shuffled
# ==========================================

for ARM in cvae cvae_shuffled; do

    RUN="p14_${ARM}_s${SEED}_10k"

    echo "===== START $RUN ====="

    python -u "$SCRIPT" online \
        --name "$RUN" \
        --arm "$ARM" \
        --seed "$SEED" \
        --lam "$LAM" \
        --steps "$STEPS" \
        --eval-freq "$EVAL_FREQ" \
        --eval-seed "$EVAL_SEED" \
        --episodes "$EPISODES" \
        2>&1 | tee "logs/${RUN}.log"

    test -f "$ROOT/$RUN/DONE.json"

    echo "===== COMPLETED $RUN ====="

done

# ==========================================
# Arm 3: Reference penalty-matched constant
# ==========================================

REF="p14_cvae_s${SEED}_10k"
RUN="p14_cvae_matched_s${SEED}_10k"

test -f "$ROOT/$REF/DONE.json"

echo "===== START $RUN ====="
echo "Reference: $REF"

python -u "$SCRIPT" online \
    --name "$RUN" \
    --arm cvae_matched \
    --reference-run "$REF" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --eval-freq "$EVAL_FREQ" \
    --eval-seed "$EVAL_SEED" \
    --episodes "$EPISODES" \
    2>&1 | tee "logs/${RUN}.log"

test -f "$ROOT/$RUN/DONE.json"

echo "===== COMPLETED $RUN ====="
echo "P1.4 ALL ARMS COMPLETE FOR SEED $SEED"


#!/bin/bash -l

#SBATCH --job-name=p13_cvae_smoke
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --output=logs/p13_smoke_%j.out
#SBATCH --error=logs/p13_smoke_%j.err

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

python - <<'PY'
import torch
import mujoco_py

assert torch.cuda.is_available()

print("GPU:",torch.cuda.get_device_name(0))
print("Torch:",torch.__version__)
PY

ROOT="results/p1_cvae/online"
SCRIPT="experiments/p1_cvae/online_study.py"

for ARM in cvae cvae_shuffled; do

    RUN="smoke_${ARM}_s4"

    if [ -d "$ROOT/$RUN" ]; then
        echo "STOP: Output directory already exists: $RUN"
        exit 1
    fi

    echo "[START] $RUN"

    python -u "$SCRIPT" online \
        --name "$RUN" \
        --arm "$ARM" \
        --seed 4 \
        --lam 0.1 \
        --steps 100 \
        --eval-freq 25 \
        --eval-seed 10004 \
        --episodes 10 \
        2>&1 | tee "logs/p13_${RUN}.log"

    test -f "$ROOT/$RUN/DONE.json"

done

RUN="smoke_cvae_matched_s4"

python -u "$SCRIPT" online \
    --name "$RUN" \
    --arm cvae_matched \
    --reference-run smoke_cvae_s4 \
    --seed 4 \
    --steps 100 \
    --eval-freq 25 \
    --eval-seed 10004 \
    --episodes 10 \
    2>&1 | tee "logs/p13_${RUN}.log"

test -f "$ROOT/$RUN/DONE.json"

echo "P1.3 ALL SMOKE RUNS COMPLETE"

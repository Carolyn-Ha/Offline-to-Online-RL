#!/bin/bash
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --job-name=p25_warm
#SBATCH --time=04:00:00
#SBATCH --output=logs/p25_full_%j.out
#SBATCH --error=logs/p25_full_%j.err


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

for W in 0 128 500 1000; do

    RUN="p25_no_kl_w${W}_s4_10k"

    echo "===== START $RUN ====="

    python -u \
        experiments/p2_warmup/online_warmup.py \
        online \
        --name "$RUN" \
        --arm no_kl \
        --warmup "$W" \
        --seed 4 \
        --lam 0.0 \
        --steps 10000 \
        --eval-freq 100 \
        --eval-seed 10004 \
        --episodes 10 \
        2>&1 | tee "logs/${RUN}.log"

    test -f "results/p2_warmup/online/${RUN}/DONE.json"

    echo "===== DONE $RUN ====="

done

echo "P2.5 ALL FULL RUNS COMPLETE"

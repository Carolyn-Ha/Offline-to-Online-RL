#!/bin/bash
#SBATCH --job-name=e25b-100
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/e25b_100_single_%j.out
#SBATCH --error=logs/e25b_100_single_%j.err

set -e

module load miniconda/26.9.4
conda activate corl-legacy

cd ~/CORL

export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "=== E2.5-B Online Pilot ==="
echo "Job ID: $SLURM_JOB_ID"

for METHOD in no_kl fixed support hybrid; do
    echo ""
    echo "================================="
    echo "Starting method: $METHOD"
    echo "================================="

    python -u experiments/e2_5_b_online_pilot.py \
        --method "$METHOD" \
        --seed 0 \
        --steps 100 \
        --lambda-kl 0.1 \
        --eval-freq 25 \
        --eval-episodes 5

    echo "Completed method: $METHOD"
done

echo ""
echo "=== ALL FOUR METHODS COMPLETED ==="

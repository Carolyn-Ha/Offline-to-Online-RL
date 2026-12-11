#!/bin/bash
#SBATCH --job-name=e25b-smoke
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/e25b_smoke_%j.out
#SBATCH --error=logs/e25b_smoke_%j.err

set -e

module load miniconda/26.9.4
conda activate corl-legacy
cd ~/CORL

export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u experiments/e2_5_b_online_pilot.py \
    --method no_kl \
    --seed 0 \
    --steps 20 \
    --eval-freq 10 \
    --eval-episodes 2

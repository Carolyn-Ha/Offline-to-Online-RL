#!/bin/bash
#SBATCH --job-name=e2-5-a2b
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/e2_5_a2b_%j.out
#SBATCH --error=logs/e2_5_a2b_%j.err

set -e

module load miniconda/26.9.4
conda activate corl-legacy
cd ~/CORL

export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -u experiments/e2_5_a2b_100steps.py

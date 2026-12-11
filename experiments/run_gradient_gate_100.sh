#!/bin/bash
#SBATCH --job-name=e25d-gate-100
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/e25d_gate_100_%j.out
#SBATCH --error=logs/e25d_gate_100_%j.err
set -euo pipefail
module load miniconda/26.9.4
conda activate corl-legacy
cd ~/CORL
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -u experiments/e2_5_followups/online_gradient_gate.py \
  --method fixed --seed 0 --steps 100 --lambda-kl 0.1 --eval-freq 25 --eval-episodes 5

#!/bin/bash
#SBATCH --job-name=e25c-lambda
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/e25c_lambda_%j.out
#SBATCH --error=logs/e25c_lambda_%j.err
set -euo pipefail
module load miniconda/26.9.4
conda activate corl-legacy
cd ~/CORL
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for LAM in 0.01 0.03 0.1; do
  SLUG="${LAM/./p}"
  for METHOD in fixed support hybrid; do
    echo "[START] lambda=$LAM method=$METHOD"
    python -u "experiments/e2_5_followups/online_lambda_${SLUG}.py" \
      --method "$METHOD" --seed 0 --steps 100 \
      --lambda-kl "$LAM" --eval-freq 25 --eval-episodes 5
    echo "[FINISH] lambda=$LAM method=$METHOD"
  done
done
echo '[DONE] lambda sweep 3 x 3'

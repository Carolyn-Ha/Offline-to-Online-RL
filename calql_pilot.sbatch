#!/bin/bash

#SBATCH --job-name=calql-pilot

#SBATCH --partition=education_gpu

#SBATCH --account=sds6190

#SBATCH --gres=gpu:1

#SBATCH --cpus-per-task=4

#SBATCH --mem=16G

#SBATCH --time=00:30:00

#SBATCH --output=/home/sds6190_jh3563/CORL/results/calql_pilot/logs/%j.out

#SBATCH --error=/home/sds6190_jh3563/CORL/results/calql_pilot/logs/%j.err



module load miniconda/26.9.4

conda activate corl-legacy



export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"

export WANDB_MODE=offline

export WANDB_SILENT=true



cd "$HOME/CORL"



echo "Node: $(hostname)"

echo "Python: $(which python)"

nvidia-smi --query-gpu=name --format=csv,noheader



python -u algorithms/finetune/cal_ql.py --env hopper-medium-v2 --offline_iterations 1000 --online_iterations 0 --eval_freq 1000 --n_episodes 1 --checkpoints_path "$HOME/CORL/results/calql_pilot/checkpoints" --seed 0


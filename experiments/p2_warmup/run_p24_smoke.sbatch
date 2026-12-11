#!/bin/bash -l

#SBATCH --job-name=p24_warmup
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --output=logs/p24_smoke_%j.out
#SBATCH --error=logs/p24_smoke_%j.err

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

P1="experiments/p1_cvae/online_study.py"
P2="experiments/p2_warmup/online_warmup.py"

ROOT1="results/p1_cvae/online"
ROOT2="results/p2_warmup/online"

mkdir -p logs

nvidia-smi

python - <<'PY'
import torch
import mujoco_py

assert torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0))
PY

COMMON=(
    --seed 4
    --steps 200
    --eval-freq 25
    --eval-seed 10004
    --episodes 10
)

# Prevent overwriting existing experiments.

test ! -e "$ROOT1/p24_reference_no_kl_s4"

for RUN in \
    p24_no_kl_w0_s4 \
    p24_no_kl_w128_s4 \
    p24_fixed_w128_s4
do
    test ! -e "$ROOT2/$RUN"
done

# A. Original P1 reference

python -u "$P1" online \
    --name p24_reference_no_kl_s4 \
    --arm no_kl \
    --lam 0.0 \
    "${COMMON[@]}" \
    2>&1 | tee logs/p24_reference_no_kl_s4.log

test -f "$ROOT1/p24_reference_no_kl_s4/DONE.json"

# B. P2 zero-warmup control

python -u "$P2" online \
    --name p24_no_kl_w0_s4 \
    --arm no_kl \
    --warmup 0 \
    --lam 0.0 \
    "${COMMON[@]}" \
    2>&1 | tee logs/p24_no_kl_w0_s4.log

test -f "$ROOT2/p24_no_kl_w0_s4/DONE.json"

# C. No KL with warmup

python -u "$P2" online \
    --name p24_no_kl_w128_s4 \
    --arm no_kl \
    --warmup 128 \
    --lam 0.0 \
    "${COMMON[@]}" \
    2>&1 | tee logs/p24_no_kl_w128_s4.log

test -f "$ROOT2/p24_no_kl_w128_s4/DONE.json"

# D. Fixed KL with warmup

python -u "$P2" online \
    --name p24_fixed_w128_s4 \
    --arm fixed \
    --warmup 128 \
    --lam 0.1 \
    "${COMMON[@]}" \
    2>&1 | tee logs/p24_fixed_w128_s4.log

test -f "$ROOT2/p24_fixed_w128_s4/DONE.json"

echo "P2.4 ALL SMOKE RUNS COMPLETE"


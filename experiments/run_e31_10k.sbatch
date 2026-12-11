#!/bin/bash -l
#SBATCH --job-name=e31_10k
#SBATCH --partition=education_gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e31_batch_%j.out
#SBATCH --error=logs/e31_batch_%j.err

cd ~/CORL

module load miniconda/26.9.4
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate corl-legacy

export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

set -e
set -o pipefail

nvidia-smi

for SEED in 4 5 6; do
    for ARM in \
        no_kl \
        fixed \
        support \
        advantage \
        support_shuffled \
        advantage_shuffled
    do
        RUN="${ARM}_0p1_s${SEED}_10k"
        OUT="results/e2_6_study/${RUN}"

        if [[ -f "$OUT/DONE.json" ]]; then
            echo "[SKIP] $RUN already completed"
            continue
        fi

        if [[ -d "$OUT" ]]; then
            echo "[STOP] Incomplete run: $OUT"
            exit 1
        fi

        python -u experiments/e28_study.py online \
            --name "$RUN" \
            --arm "$ARM" \
            --seed "$SEED" \
            --lam 0.1 \
            --steps 10000 \
            --eval-freq 500 \
            --eval-seed "$((10000 + SEED))" \
            --episodes 10 \
            2>&1 | tee "logs/e31_${RUN}.log"
    done
done

python experiments/e28_study.py summary

echo "=== ALL E3.1 RUNS COMPLETED ==="

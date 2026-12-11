#!/bin/bash
#SBATCH --partition=education_gpu
#SBATCH --account=sds6190
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --job-name=p26_factor
#SBATCH --time=04:00:00
#SBATCH --output=logs/p26_factor_%j.out
#SBATCH --error=logs/p26_factor_%j.err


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


SEED="${1:?Specify training seed}"

EVAL_SEED=$((10000 + SEED))

for ARM in no_kl fixed; do

    if [ "$ARM" = "no_kl" ]; then
        LAM=0.0
    else
        LAM=0.1
    fi

    for W in 0 500; do

        RUN="p26_${ARM}_w${W}_s${SEED}_10k"

        ROOT="results/p2_warmup/online/${RUN}"

        test ! -e "$ROOT"

        echo "===== START $RUN ====="

        python -u \
            experiments/p2_warmup/online_warmup.py \
            online \
            --name "$RUN" \
            --arm "$ARM" \
            --warmup "$W" \
            --seed "$SEED" \
            --lam "$LAM" \
            --steps 10000 \
            --eval-freq 100 \
            --eval-seed "$EVAL_SEED" \
            --episodes 10 \
            2>&1 | tee "logs/${RUN}.log"

        test -f "$ROOT/DONE.json"

        echo "===== DONE $RUN ====="

    done

done

echo "P2.6 SEED ${SEED} COMPLETE"

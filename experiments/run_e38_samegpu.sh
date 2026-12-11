#!/usr/bin/env bash

set -e
set -o pipefail

cd ~/CORL

export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python - <<'PY'
import torch
import mujoco_py

assert torch.cuda.is_available()
print("GPU:",torch.cuda.get_device_name(0))
PY

ROOT="results/e2_6_study"

run_adaptive() {

    SEED="$1"
    ARM="$2"

    RUN="${ARM}_0p1_s${SEED}_10k_samegpu"
    DIR="$ROOT/$RUN"

    if [ -f "$DIR/DONE.json" ]; then
        echo "[SKIP COMPLETED] $RUN"
        return
    fi

    if [ -d "$DIR" ]; then
        echo "[STOP] Incomplete run: $DIR"
        exit 1
    fi

    echo "[START] $RUN"

    python -u experiments/e28_study.py online \
        --name "$RUN" \
        --arm "$ARM" \
        --seed "$SEED" \
        --lam 0.1 \
        --steps 10000 \
        --eval-freq 500 \
        --eval-seed "$((10000+SEED))" \
        --episodes 10 \
        2>&1 | tee "logs/e38_${RUN}.log"

    test -f "$DIR/DONE.json"
}

run_matched() {

    SEED="$1"
    SIGNAL="$2"

    REF="${SIGNAL}_0p1_s${SEED}_10k_samegpu"
    RUN="${SIGNAL}_matched_s${SEED}_10k_samegpu"

    DIR="$ROOT/$RUN"

    test -f "$ROOT/$REF/DONE.json"

    if [ -f "$DIR/DONE.json" ]; then
        echo "[SKIP COMPLETED] $RUN"
        return
    fi

    if [ -d "$DIR" ]; then
        echo "[STOP] Incomplete run: $DIR"
        exit 1
    fi

    echo "[START] $RUN"
    echo "[REFERENCE] $REF"

    python -u experiments/e28_study.py online \
        --name "$RUN" \
        --arm "${SIGNAL}_matched" \
        --reference-run "$REF" \
        --seed "$SEED" \
        --steps 10000 \
        --eval-freq 500 \
        --eval-seed "$((10000+SEED))" \
        --episodes 10 \
        2>&1 | tee "logs/e38_${RUN}.log"

    test -f "$DIR/DONE.json"
}

for SEED in 4 5 6; do

    run_adaptive "$SEED" support
    run_adaptive "$SEED" support_shuffled
    run_matched "$SEED" support

    run_adaptive "$SEED" advantage
    run_adaptive "$SEED" advantage_shuffled
    run_matched "$SEED" advantage

    echo "[ALL METHODS DONE] seed=$SEED"

done

echo "[E38 FULL REPLICATION DONE]"

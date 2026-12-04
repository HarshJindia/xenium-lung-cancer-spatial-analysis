#!/bin/bash -l
set -e

"$XENIUM_BASE_PYTHON" -u scripts/09_prepare_ml.py

module load pytorch/2.8.0

export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OMP_NUM_THREADS=8

python -u scripts/09_train_autoencoder.py

#!/bin/bash -l
set -e

module load pytorch/2.8.0

export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8

python -u scripts/19_train_image_models.py

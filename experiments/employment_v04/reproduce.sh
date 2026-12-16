#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python train.py
python evaluate.py
python flow_check.py
python verify.py
python figures.py

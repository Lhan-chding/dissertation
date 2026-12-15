#!/bin/bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/../sr_rule_mechanism_20261207"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PWD/../envs/ssvc-py312/bin/python" -u -B -m "sr_rule_feedback.$@"

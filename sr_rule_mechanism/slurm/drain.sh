#!/bin/bash
set -eu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$1" -m sr_rule_mechanism.runtime.campaign check --run "$2"
exec "$1" -m sr_rule_mechanism.runtime.queue drain --run "$2"

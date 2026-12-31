#!/bin/bash
set -euo pipefail
umask 077
export SRRM_BUNDLE="$PWD/direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207"
export PYTHONPATH="$PWD/dev96/src:$PWD:$PWD/dev96kit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
if [[ "$1" != generate ]]; then export CUDA_VISIBLE_DEVICES=""; fi
if [[ "$1" == archive || "$1" == verify ]]; then
    PYTHONPATH="$PWD/dev96/src:$PWD:$PWD/kit" env/bin/python -P -B -m unittest -q sr_rule_multisource.test_scoring
fi
exec env/bin/python -P -B -u -m sr_rule_multisource.dev96 "$@"

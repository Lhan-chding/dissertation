#!/bin/bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/m50fork/src:$PWD/g8run/src:$PWD/dev96/src:$PWD:$PWD/kit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
export SRRM_BUNDLE="$PWD/direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207"
if [[ -d "$PWD/compat/usr/local/cuda-13.0/compat" ]]; then export LD_LIBRARY_PATH="$PWD/compat/usr/local/cuda-13.0/compat:${LD_LIBRARY_PATH:-}"; fi
case "$1" in
verify|shared) mod=m50_panel ;;
train|eval|collect|seal) mod=m50_fork ;;
*) exit 2 ;;
esac
case "$1" in verify|collect|seal) export CUDA_VISIBLE_DEVICES="" ;; esac
exec env/bin/python -P -B -u -m "sr_rule_multisource.$mod" "$@"

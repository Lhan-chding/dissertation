#!/bin/bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/kit"
export SRRM_BUNDLE="$PWD/direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
py="$PWD/env/bin/python"
if [[ "$1" == verify ]]; then
  export CUDA_VISIBLE_DEVICES=""
  mkdir -p step4
  (cd kit && sha256sum -c SHA256SUMS --quiet && "$py" -B -m unittest -v) > step4/kit.log 2>&1
  "$py" -B -m unittest -v sr_rule_multisource.{test_scoring,test_pilot_run,test_report,test_policy_only,test_step4,test_step4_report} > step4/tests.log 2>&1
  tail -4 step4/kit.log
  tail -4 step4/tests.log
fi
exec "$py" -B -u -m sr_rule_multisource.step4 "$@"

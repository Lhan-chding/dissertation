#!/bin/bash
# Run inside the staged pilot directory. No remote access or downloads.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/kit"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
export SRRM_BUNDLE="$PWD/direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207"
py="$PWD/env/bin/python"
out="$PWD/out"
if [[ "$1" == verify ]]; then
  mkdir -p "$out"
  (
    cd kit
    sha256sum -c SHA256SUMS --quiet
    "$py" -B audit.py > "$out/panel_check.json"
    cmp PANEL_CHECK.json "$out/panel_check.json"
    "$py" -B -m unittest -v > "$out/kit_tests.log" 2>&1
    tmp=$(mktemp -d "$out/.collisions.XXXXXX")
    "$py" -B collisions.py --out "$tmp/collisions_cpu.json"
    cmp COLLISIONS.json "$tmp/collisions_cpu.json"
    mv "$tmp/collisions_cpu.json" "$out/"
    rmdir "$tmp"
  )
  "$py" -B -m unittest -v sr_rule_multisource.{test_scoring,test_pilot_run,test_report,test_policy_only} \
     > "$out/regression.log" 2>&1
  tail -4 "$out/kit_tests.log"
  tail -4 "$out/regression.log"
fi
exec "$py" -B -u -m sr_rule_multisource.pilot_run "$@"

#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-gemma-v2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=33G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export SR_GEMMA_KIT="$PWD/G/kit" HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl"
mech="$(dirname "$PWD")/sr_rule_mechanism_20261207"
export PYTHONPATH="$PWD:$PWD/G:$PWD/G/kit/tools:$PWD/../sr_rule_feedback_20261215:$mech:$PWD/../sr_f6_code_b7e7b06/src:$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
py="$PWD/../envs/ssvc-py312/bin/python"

legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
export PYTHONPATH="$PYTHONPATH:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
mkdir -p cache/tmp
export TMPDIR="$PWD/cache/tmp"
export PYTHONHASHSEED=0
if [[ ${1:-} == cpu ]]; then
    time "$py" -u -m sr_rule_generalization.probe
    exit
fi
: "${SLURM_JOB_ID:?GPU work requires Slurm}"
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
old="$PWD/../sr_rule_gemma_20261228/pilot"
test "$old/.pilot.lock" -ef G/pilot/.pilot.lock
test -z "$(find "$old/parts" "$old/traces" -type f -print -quit)"
test ! -e "$old/ADAM_A.json" && test ! -e "$old/ADAM_B.json" || exit 1
time "$py" -u G/kit/tools/run_pilot.py --backend sr_rule_gemma_pilot.backend --out "$PWD/G/pilot"
date -u

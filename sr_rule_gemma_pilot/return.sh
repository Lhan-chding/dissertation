#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-gemma-return
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export SR_GEMMA_KIT="$PWD/kit" HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl"
mech="$(dirname "$PWD")/sr_rule_mechanism_20261207"
export PYTHONPATH="$PWD:$PWD/kit/tools:$PWD/../sr_rule_feedback_20261215:$mech:$PWD/../sr_f6_code_b7e7b06/src:$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
py="$PWD/../envs/ssvc-py312/bin/python"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
export PYTHONPATH="$PYTHONPATH:$legacy/vendor/native_src:$legacy/vendor/probe_ref" TMPDIR="$PWD/cache/tmp" PYTHONHASHSEED=0

: "${SLURM_JOB_ID:?Use Slurm afterany}"
: "${1:?Missing pilot job}"
[[ "$1" =~ ^[0-9]+$ ]] && grep -Fxq "$1" logs/submissions.txt || exit 1
time "$py" -B -u -m sr_rule_gemma_pilot.finish "$1"

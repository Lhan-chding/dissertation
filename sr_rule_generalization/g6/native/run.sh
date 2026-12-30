#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-G6-N
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-[1-3,5,7-11,13-14]
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=33G
#SBATCH --time=00:21:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_native_control_20261230 ]]
base="$(dirname "$PWD")"
source_run="$base/sr_rule_gemma_series_20261229/G4F"
export V2="$base/sr_rule_generalization_20261229"
V3="$base/sr_rule_pilot_repair_v3_20261229"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export SR_GEMMA_KIT="$PWD/kit" HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" TMPDIR="$PWD/cache/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" logs
exec 7>".lock"
flock -n 7 || exit 32
sha256sum --quiet -c CODE.sha256
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
export PYTHONPATH="$V3/kit/g3:$SR_GEMMA_KIT/tools:$V2:$V2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
py="$base/envs/ssvc-py312/bin/python"
case "${1:?prepare, run or verify}" in
  prepare)
    if [[ ! -e kit ]]; then
      cp -r "$source_run"/{kit,lock.json,pilot} .
      cp "$source_run/logs/preflight.json" logs/
      ln -s "$(realpath "$source_run/snapshot")" snapshot
    fi
    [[ ! -e pilot/ADAM_B.json && ! -e pilot/U_B ]]
    ;;
  run)
    : "${SLURM_JOB_ID:?Slurm required}"
    [[ "$SLURM_JOB_NAME" == lhan-G6-N && -f plan.json && ! -f done.json ]]
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv ;;
  verify) [[ -f done.json ]] ;;
  *) exit 2 ;;
esac
[[ "$(realpath snapshot)" == "$(realpath "$source_run/snapshot")" ]]
echo '2602bcbd84edb4d2c5525de690b279c34894a44b9041f53bf985f2c4860e0e3e  kit/SHA256SUMS' | sha256sum -c -
(cd kit && sha256sum --quiet -c SHA256SUMS)
date -u
"$py" -B -u control_driver.py "$1"
date -u

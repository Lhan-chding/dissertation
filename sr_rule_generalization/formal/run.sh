#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-B24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_b24_20261230 ]]
base="$(dirname "$PWD")"
export V2="$base/sr_rule_generalization_20261229"
V3="$base/sr_rule_pilot_repair_v3_20261229"
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
py="$base/envs/ssvc-py312/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export SR_GEMMA_KIT="$PWD/kit" HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" TMPDIR="$PWD/cache/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$V3/kit/g3:$SR_GEMMA_KIT/tools:$V2:$V2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" logs
sha256sum --quiet -c CODE.sha256
worker() (
    set -euo pipefail
    exec 7>"logs/$1.lock"
    flock -n 7 || exit 33
    "$py" -B -u -m sr_rule_generalization.formal.driver "$1"
)
case "${1:?register, train, start, or audit}" in
    register)
        "$py" -B -m pytest -p no:cacheprovider -q sr_rule_generalization/formal/test_optimize.py
        "$py" -B -u -m sr_rule_generalization.formal.driver register
        exit 0 ;;
    audit)
        sha256sum --quiet -c REGISTER.sha256
        "$py" -B -u -m sr_rule_generalization.formal.readout --root "$PWD" --v2 "$V2/kit" --out "${2:?new output}"
        exit 0 ;;
    train) [[ "$SLURM_JOB_NAME" == lhan-B24 ]]; names=(M50 MZERO_C) ;;
    start) [[ "$SLURM_JOB_NAME" == lhan-B24-S ]]; names=(START0 START1) ;;
    *) exit 2 ;;
esac
sha256sum --quiet -c REGISTER.sha256
IFS=, read -r first second extra <<< "$CUDA_VISIBLE_DEVICES"
[[ -n "$first" && -n "$second" && -z "$extra" && "$first" != "$second" ]]
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
date -u
rc=0
CUDA_VISIBLE_DEVICES="$first" worker "${names[0]}" >"logs/${names[0]}-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
CUDA_VISIBLE_DEVICES="$second" worker "${names[1]}" >"logs/${names[1]}-$SLURM_JOB_ID.log" 2>&1 || rc=1
wait "$pid" || rc=1
date -u
exit "$rc"

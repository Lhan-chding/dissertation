#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-v4-cues
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
export WORK4="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
base="$(dirname "$PWD")"
export V2="$base/sr_rule_generalization_20261229"
export V3="$base/sr_rule_pilot_repair_v3_20261229"
export G3="$base/sr_rule_G3_dev_20261229/L" K3="$base/sr_rule_K3_dev_20261229"
export HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" TMPDIR="$PWD/cache/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" logs
exec 7>".lock"
flock -n 7 || exit 32
(cd "$V3/kit" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c CODE.sha256
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
branches=(K4 G4)
stage=G4
if [[ "${PWD##*/}" == sr_rule_gemma_series_20261229 ]]; then
    stage=G4F
    branches=(G4F)
fi
export SR_GEMMA_KIT="$PWD/$stage/kit"
export PYTHONPATH="$V3/kit/g3:$V3/kit/k3:$V3/sr_rule_generalization/v3:$SR_GEMMA_KIT/tools:$V2:$V2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
py="$base/envs/ssvc-py312/bin/python"
action="${1:?prepare, sample or verify}"
case "$action" in
    sample) : "${SLURM_JOB_ID:?Slurm required}"
       nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv ;;
    prepare|verify) ;;
    *) exit 2 ;;
esac
rc=0
for branch in "${branches[@]}"; do
    date -u
    time "$py" -B -u sr_rule_generalization/v4/probe.py "$branch" "$action" || rc=1
done
date -u
exit "$rc"

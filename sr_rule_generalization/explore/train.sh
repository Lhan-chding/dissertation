#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-GexT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-[1-4,11,13-14]
#SBATCH --gres=gpu:pro6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_hdd/varunhdd/louis-ssvc/sr_rule_gemma_explore8_20261231 ]]
base="/projects/_ssd/varunssd/louis-ssvc"
export V2="$base/sr_rule_generalization_20261229"
V3="$base/sr_rule_pilot_repair_v3_20261229"
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
py="$base/envs/ssvc-py312/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export SR_GEMMA_KIT="$base/sr_rule_gemma_b24_20261230/kit" HF_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl" TMPDIR="$PWD/cache/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$base/sr_rule_gemma_b24_20261230:$V3/kit/g3:$SR_GEMMA_KIT/tools:$V2:$V2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" logs
exec 7>logs/train.lock
flock -n 7 || exit 33
sha256sum --quiet -c BANK.sha256 RETRY.sha256 TRAIN.sha256
(cd "$SR_GEMMA_KIT/.." && sha256sum --quiet -c REGISTER.sha256 && sha256sum --quiet -c CODE.sha256)
mkdir -p output
IFS=, read -r a b extra <<< "$CUDA_VISIBLE_DEVICES"
[[ -n "$a" && -n "$b" && -z "$extra" && "$a" != "$b" ]]
date -u
rc=0
CUDA_VISIBLE_DEVICES="$a" "$py" -Bu train.py 0 >"logs/0-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
CUDA_VISIBLE_DEVICES="$b" "$py" -Bu train.py 1 >"logs/1-$SLURM_JOB_ID.log" 2>&1 || rc=1
wait "$pid" || rc=1
date -u
exit "$rc"

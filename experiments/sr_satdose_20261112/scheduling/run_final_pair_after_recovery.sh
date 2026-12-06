#!/usr/bin/env bash
set -euo pipefail
[[ $# == 7 && $2 =~ ^[0-9a-f]{64}$ && $7 =~ ^[0-9a-f]{64}$ ]]
[[ $3 == 11031 || $3 == 11032 ]]
[[ $4 == T1 && $5 == 24 && $6 == 6 ]]
[[ ${SLURM_RESTART_COUNT:-0} == 0 && ${SLURM_NTASKS:-} == 1 && ${SLURM_NNODES:-} == 1 ]]
[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ ]]
root=/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1
batch="$root/execution_releases/parallel_main_v1"
operator="$root/execution_releases/main_recovery_1771182_v1/final_operator"
python_bin=/projects/_ssd/varunssd/louis-ssvc/envs/ssvc-py312/bin/python
[[ $1 == "$batch/RELEASE.json" ]]
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONNOUSERSITE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTHONPATH PYTHONHOME
controller="$operator/satdose_final_pair_after_recovery.py"
args=(--binding-sha256 "$7" --release-receipt "$1" --release-sha256 "$2" --start-seed "$3" --arm "$4" --step "$5")
"$python_bin" -I -B "$controller" "${args[@]}" --wait-for-release --batch-script "${BASH_SOURCE[0]}"
cd "$root/external_parallel_main_v1"
exec env -u SLURM_TRES_PER_TASK srun --exclusive --exact --nodes=1 --ntasks=1 \
  --cpus-per-task=8 --gpus-per-task=pro6000:2 --mem=66G \
  "$python_bin" -I -B "$controller" "${args[@]}" --execute

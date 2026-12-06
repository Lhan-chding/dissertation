#!/bin/bash
set -eu
[[ $# == 1 && "$1" =~ ^[0-9a-f]{64}$ ]]
[[ "${SLURM_RESTART_COUNT:-0}" == 0 && "${SLURM_NNODES:-}" == 1 && "${SLURM_NTASKS:-}" == 1 ]]
root=/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1/execution_releases/main_recovery_1771182_v1
python_bin=/projects/_ssd/varunssd/louis-ssvc/envs/ssvc-py312/bin/python
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF PYTHONPATH PYTHONHOME
exec env -u SLURM_TRES_PER_TASK srun --exclusive --exact --nodes=1 --ntasks=1 \
  --cpus-per-task=8 --gpus-per-task=pro6000:2 --mem=66G \
  "$python_bin" -I -B "$root/satdose_recover_main_1771182.py" \
  --admission "$root/ADMISSION.json" --admission-sha256 "$1" --execute

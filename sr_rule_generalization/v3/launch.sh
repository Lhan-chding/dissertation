#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-G3-repair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
source env.sh
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
mode="${1:?}"
if [[ "$mode" = G ]]; then
    time bash "$CODE3/run_stage.sh" G || rc=$?
    if test -e "$K3_WORK/approved.sha256" && ! test -e "$K3_WORK/k3_summary.json"; then
        (cd "$K3_WORK" && sha256sum -c approved.sha256)
        date -u
        time bash "$CODE3/run_stage.sh" K
    fi
    date -u
    exit "${rc:-0}"
fi
[[ "$mode" = K ]]
(cd "$K3_WORK" && sha256sum -c approved.sha256)
time bash "$CODE3/run_stage.sh" K
date -u

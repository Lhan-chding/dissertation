#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-G6-E
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=66G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_g6_20261230 ]]
base="$(dirname "$PWD")"
export PARENT="$base/sr_rule_gemma_step_20261230" V2="$base/sr_rule_generalization_20261229"
V3="$base/sr_rule_pilot_repair_v3_20261229"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 7>.lock
flock -n 7 || exit 32
sha256sum --quiet -c CODE.sha256
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
py="$base/envs/ssvc-py312/bin/python"
action="${1:?prepare, sample, verify}"
worker() (
    set -euo pipefail
    root="$PWD/$1"
    export SR_GEMMA_KIT="$root/kit" HF_HOME="$root/cache" MPLCONFIGDIR="$root/cache/mpl" TMPDIR="$root/cache/tmp"
    mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$root/pilot/parts"
    if [[ "$action" == prepare && ! -e "$root/kit" ]]; then
        cp -r "$PARENT"/{kit,lock.json} "$root/"
    fi
    export PYTHONPATH="$PWD/sr_rule_generalization/g4u:$PWD/sr_rule_generalization/g5:$V3/kit/g3:$SR_GEMMA_KIT/tools:$V2:$V2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
    if [[ "$action" == choice ]]; then
        "$py" -B -u sr_rule_generalization/g6/choice/update.py
    else
        "$py" -B -u sr_rule_generalization/g6/choice/execute.py "$1" "$action"
    fi
)
case "$action" in
    prepare) worker C; worker X; worker selector ;;
    verify) worker C; worker X ;;
    sample)
        [[ "$SLURM_JOB_NAME" == lhan-G6-E ]]
        IFS=, read -r first second extra <<< "$CUDA_VISIBLE_DEVICES"
        [[ -n "$first" && -n "$second" && -z "$extra" && "$first" != "$second" ]]
        nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
        rc=0
        CUDA_VISIBLE_DEVICES="$first" worker C >"logs/C-$SLURM_JOB_ID.log" 2>&1 &
        pid=$!
        CUDA_VISIBLE_DEVICES="$second" worker X >"logs/X-$SLURM_JOB_ID.log" 2>&1 || rc=1
        wait "$pid" || rc=1
        exit "$rc" ;;
    choice)
        [[ "$SLURM_JOB_NAME" == lhan-G6-U ]]
        sha256sum --quiet -c UPDATE.sha256
        worker selector ;;
    *) exit 2 ;;
esac

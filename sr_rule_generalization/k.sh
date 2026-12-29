#!/bin/bash
#SBATCH --partition=cluster02
#SBATCH --account=rose
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --job-name=lhan-knowledge-v2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=33G
#SBATCH --time=02:00:00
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
    time "$py" -B -m pytest --import-mode=importlib -q -p no:cacheprovider sr_rule_generalization/k_backend_test.py
    exit
fi
: "${SLURM_JOB_ID:?GPU work requires Slurm}"
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
test -s out/blind_recheck_zh.md
echo "cabdfec65416c2d530be9063635db3adeda9ad2f15431b5f5fe7bd657ab97c66  out/k_r1/pilot_private.jsonl" | sha256sum -c -
time "$py" -B -u -m sr_rule_generalization.k_backend
if test -s out/k_groups.jsonl; then
    "$py" -B kit/k_v2/knowledge.py assess --plan out/k_pilot --pairs out/k_pairs.jsonl --groups out/k_groups.jsonl --out out/k_gate
    "$py" -B kit/audit_v2/audit.py --input out/k_gate/hypothetical_masks.jsonl --out out/k_hypothetical.csv --window 1 --steps 1
fi
date -u

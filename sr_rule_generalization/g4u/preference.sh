#!/bin/bash
#SBATCH --job-name=lhan-G4U-pref
#SBATCH --account=rose
#SBATCH --partition=cluster02
#SBATCH --qos=soujanya-poria-startfund-2026-03
#SBATCH --gres=gpu:pro6000:1
#SBATCH --exclude=gpu-pro6000-11
#SBATCH --cpus-per-task=4
#SBATCH --mem=33G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_step_20261230 ]]
[[ "$SLURM_JOB_NAME" == lhan-G4U-pref && -f done.json ]]
exec 7>.preference.lock
flock -n 7 || exit 32
sha256sum --quiet -c CODE.sha256
sha256sum --quiet -c preference.sha256
test ! -e preference/result.json
base="$(dirname "$PWD")"
v2="$base/sr_rule_generalization_20261229"
v3="$base/sr_rule_pilot_repair_v3_20261229"
mech="$base/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
dest="$PWD/preference"
mkdir -p "$dest"/{logs,pilot,cache/tmp,cache/mpl}
if [[ ! -e "$dest/kit" ]]; then
    cp -r kit "$dest/"
    cp logs/preflight.json "$dest/logs/"
    ln -s "$(realpath snapshot)" "$dest/snapshot"
fi
[[ "$(realpath "$dest/snapshot")" == "$(realpath snapshot)" ]]
export SR_GEMMA_KIT="$dest/kit" HF_HOME="$dest/cache" MPLCONFIGDIR="$dest/cache/mpl" TMPDIR="$dest/cache/tmp"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg HF_HUB_OFFLINE=1
export PYTHONPATH="$v3/kit/g3:$SR_GEMMA_KIT/tools:$v2:$v2/G:$base/sr_rule_feedback_20261215:$mech:$base/sr_f6_code_b7e7b06/src:$legacy:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
(cd "$dest/kit" && sha256sum --quiet -c SHA256SUMS)
"$base/envs/ssvc-py312/bin/python" -B -u sr_rule_generalization/g4u/preference.py

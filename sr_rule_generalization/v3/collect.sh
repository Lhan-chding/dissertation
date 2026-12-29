#!/bin/bash
# Run on the original CPU environment from the v3 project directory after all pilots end.
set -euo pipefail
umask 077
source env.sh
out=$(mktemp -d "$PWD/return.XXXXXXXX")
echo "$out"
mkdir "$out/G3" "$out/K3"
here=$(cd "$(dirname "$0")" && pwd)
mech="$(dirname "$V2")/sr_rule_mechanism_20261207"
legacy="$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files"
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/tmp" MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
(cd "$CODE3" && sha256sum --quiet -c SHA256SUMS)
test -s "$G3_WORK/R2/done.json"
test -s "$G3_WORK/P/done.json"
signal=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["decision"])' "$G3_WORK/P/done.json")
if [[ "$signal" == HOLD ]]; then
    test -s "$G3_WORK/L/done.json"
else
    test ! -e "$G3_WORK/L/pilot"
fi
"$PY" -B "$CODE3/g3/compare.py" --kit "$GKIT" --records "$REC" --work "$G3_WORK" --out "$out/G3/paired"
updates=0
for s in R2 P L; do
    src="$G3_WORK/$s"
    d="$out/G3/$s"
    mkdir -p "$d/kit/config" "$d/logs"
    cp "$src/lock.json" "$d/"
    cp "$src/kit/config/plan.json" "$d/kit/config/"
    cp "$src/kit/SHA256SUMS" "$d/kit/"
    cp "$src/logs/preflight.json" "$d/logs/"
    if [[ ! -f "$src/done.json" ]]; then
        echo 'Only CPU preflight. No inference.' >"$d/NOT_RUN.txt"
        continue
    fi
    export SR_GEMMA_KIT="$src/kit"
    export PYTHONPATH="$SR_GEMMA_KIT/tools:$V2:$V2/G:$V2/../sr_rule_feedback_20261215:$mech:$V2/../sr_f6_code_b7e7b06/src:$mech/SR_RULE_MECHANISM_CODEX_20261207/reference/cluster_sources/locked_dependencies/legacy_files:$legacy/vendor/native_src:$legacy/vendor/probe_ref"
    "$PY" -B "$here/review_g.py" "$s" "$d/review"
    cp "$src"/{done,audit}.json "$d/"
    mkdir -p "$d/pilot/traces"
    cp "$src"/pilot/*.{json,jsonl} "$d/pilot/"
    cp "$src"/pilot/traces/*.json "$d/pilot/traces/"
    if [[ -d "$src/pilot/U_B" ]]; then
        updates=$((updates+1))
        mkdir "$d/pilot/U_B"
        cp "$src"/pilot/U_B/*.{json,jsonl} "$d/pilot/U_B/"
    fi
done
if [[ -e "$G3_WORK/one_U.json" ]]; then
    test "$updates" -eq 1
    cp "$G3_WORK/one_U.json" "$out/G3/"
else
    test "$updates" -eq 0
fi
(cd "$K3_WORK" && sha256sum -c approved.sha256)
"$PY" -B "$CODE3/k3/kpilot.py" verify --v2 "$V2" --work "$K3_WORK" >"$out/K3/verify.log"
"$PY" -B "$here/k_readout.py" "$V2" "$K3_WORK" "$out/K3/review"
(
    cd "$K3_WORK"
    cp --parents approved.sha256 base/manifest.json pool/manifest.json run/*.json run/*/*.json \
        k3_summary.json closed_*.jsonl "$out/K3/"
    if [[ -e signal_plan ]]; then
        cp --parents signal_plan/manifest.json pairs.jsonl groups.jsonl \
            hypothetical_masks.jsonl panel_scores_private.jsonl "$out/K3/"
    fi
)
cp -r logs "$out/"
(cd "$out" && find G3 K3 logs -type f -print0 | sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS)
echo "Verified $out"

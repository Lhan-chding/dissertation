#!/bin/bash
# Collect only this pilot's receipts, logs, code and answer ledgers. No weights.
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_g6_20261230 ]]
e=$(cat logs/job.id)
u=$(cat logs/update.id)
[[ "$e" =~ ^[0-9]+$ && "$u" =~ ^[0-9]+$ && -s selector/done.json ]]
dest=$(mktemp -d "$PWD/export.XXXXXXXX")
sacct -j "$e,$u" -P -o JobIDRaw,JobName,QOS,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES,ExitCode,NodeList > "$dest/accounting.psv"
awk -F'|' -v e="$e" -v u="$u" '
 $3=="soujanya-poria-startfund-2026-03" && $4=="COMPLETED" && $12=="0:0" {
   if ($1==e && $2=="lhan-G6-E") executor++
   if ($1==u && $2=="lhan-G6-U") update++
 }
 END {exit !(executor==1 && update==1)}' "$dest/accounting.psv"
sha256sum --quiet -c CODE.sha256
sha256sum --quiet -c UPDATE.sha256
bash sr_rule_generalization/g6/choice/run.sh verify > "$dest/recheck.log" 2>&1
cp --parents CODE.sha256 UPDATE.sha256 sr_rule_generalization/{g4u/driver,g5/source}.py \
    sr_rule_generalization/g6/choice/{*.py,*.sh,DESIGN_zh.md} logs/* \
    {C,X,selector}/*.json {C,X,selector}/logs/preflight.json \
    {C,X,selector}/pilot/*.json {C,X}/pilot/*.jsonl {C,X}/pilot/traces/*.json \
    selector/masks/*.json* "$dest"
for arm in M50 MZERO_L; do
    if [[ -d selector/$arm ]]; then
        cp --parents selector/"$arm"/*.json "$dest"
    fi
done
cd "$dest"
sha256sum --quiet -c CODE.sha256
sha256sum --quiet -c UPDATE.sha256
find . -type f ! -name SERVER_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
sha256sum --quiet -c SERVER_SHA256SUMS
echo "$dest"

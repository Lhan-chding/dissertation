#!/bin/bash
# Keep model tensors, optimizer states and the private question bank on the server.
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_b24_20261230 ]]
exec 8>logs/collection.lock
flock -n 8 || exit 32
train=$(cat logs/train.id)
start=$(cat logs/start.id)
[[ "$train" =~ ^[0-9]+$ && "$start" =~ ^[0-9]+$ && "$train" != "$start" ]]
for arm in START0 START1 M50 MZERO_C; do
    test -s "$arm/done.json"
done
sha256sum --quiet -c ANALYSIS.sha256
sha256sum --quiet -c REGISTER.sha256
dest=$(mktemp -d "$PWD/export.XXXXXXXX")
echo "$dest"
sacct -X -j "$train,$start" -P -o JobIDRaw,JobName,QOS,State,Submit,Start,End,ElapsedRaw,AllocTRES,ExitCode,NodeList > "$dest/accounting.psv"
awk -F'|' -v t="$train" -v s="$start" '
 $3=="soujanya-poria-startfund-2026-03" && $4=="COMPLETED" && $9 ~ /gres\/gpu=2(,|$)/ && $10=="0:0" {
   if ($1==t && $2=="lhan-B24") train++
   if ($1==s && $2=="lhan-B24-S") start++
 }
 END {exit !(train==1 && start==1)}' "$dest/accounting.psv"
bash sr_rule_generalization/formal/run.sh audit "$dest/results" 2>&1 |tee "$dest/analysis.log"
test -s "$dest/results/verified.json"
cp --parents ANALYSIS.sha256 CODE.sha256 REGISTER.sha256 registration.json \
    plan/{gate.json,plan.json,train_masks.jsonl,eval_keys.jsonl} logs/*.{id,log} \
    {M50,MZERO_C,START0,START1}/*.json {M50,MZERO_C,START0,START1}/eval.jsonl \
    {M50,MZERO_C}/train.jsonl {M50,MZERO_C}/steps/ADAM_*.json \
    {M50,MZERO_C}/steps/[0-9][0-9]/*.{json,jsonl} "$dest"
list="$dest/trace_files.txt"
find M50/traces MZERO_C/traces START0/traces START1/traces -name '*.json' -type f |sort > "$list"
[[ $(wc -l <"$list") -eq 2304 ]]
tar -cf - -T "$list" | tar -xf - -C "$dest"
cd "$dest"
sha256sum --quiet -c REGISTER.sha256
find . -type f ! -name SERVER_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
sha256sum --quiet -c SERVER_SHA256SUMS
wc -l SERVER_SHA256SUMS

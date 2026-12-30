#!/bin/bash
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_native_control_20261230 ]]
job=$(cat logs/job.id)
[[ "$job" == 1832045 && -s done.json ]]
dest=$(mktemp -d "$PWD/export.XXXXXXXX")
sacct -j "$job" -P -o JobIDRaw,JobName,QOS,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES,ExitCode,NodeList > "$dest/accounting.psv"
awk -F'|' -v job="$job" '$1==job && $2=="lhan-G6-N" && $3=="soujanya-poria-startfund-2026-03" && $4=="COMPLETED" && $12=="0:0"{ok=1} END{exit !ok}' "$dest/accounting.psv"
sha256sum --quiet -c CODE.sha256
bash run.sh verify 2>&1 | tee "$dest/recheck.log"
cp --parents CODE.sha256 done.json lock.json plan.json update_B.json *.py run.sh DESIGN_zh.md \
    logs/* mask_audit/* kit/SHA256SUMS pilot/{ADAM_B,frozen,protocol,regression}.json \
    pilot/load_*.json pilot/smoke_*.json pilot/U_B/*.json pilot/U_B/*.jsonl \
    post/*.json post/*.jsonl post/traces/*.json preference.json "$dest"
cd "$dest"
sha256sum --quiet -c CODE.sha256
find . -type f ! -name SERVER_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
sha256sum --quiet -c SERVER_SHA256SUMS
echo "$dest"

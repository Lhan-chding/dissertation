#!/bin/bash
# Read-only with respect to all training, checkpoint and sampling data.
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_step_20261230 ]]
ids=$(cat logs/job.id logs/recovery.id | paste -sd, -)
[[ "$ids" =~ ^[0-9]+,[0-9]+$ && -s done.json ]]
dest=$(mktemp -d "$PWD/export.XXXXXXXX")
sacct -j "$ids" -P -o JobIDRaw,JobName,QOS,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES,ExitCode,NodeList > "$dest/accounting.psv"
awk -F'|' -v job="${ids##*,}" '$1==job && $2=="lhan-G4U" && $3=="soujanya-poria-startfund-2026-03" && $4=="COMPLETED" && $12=="0:0"{ok=1} END{exit !ok}' "$dest/accounting.psv"
bash sr_rule_generalization/g4u/run.sh verify 2>&1 | tee "$dest/recheck.log"
for f in pilot/U_B/{CHECK_MASKS.jsonl,MASKS.jsonl,MASK_TEST.json}; do
    cmp "$f" "mask_audit/${f##*/}"
done
cp --parents CODE.sha256 done.json lock.json plan.json update_B.json post_backend.py \
    sr_rule_generalization/g4u/{run.sh,driver.py,collect.sh,DESIGN_zh.md} \
    logs/* mask_audit/* kit/SHA256SUMS pilot/{ADAM_B,frozen,protocol,regression}.json \
    pilot/load_*.json pilot/records.jsonl pilot/smoke_*.json pilot/traces/*.json \
    pilot/U_B/*.json pilot/U_B/*.jsonl post/*.json post/*.jsonl post/traces/*.json "$dest"
mkdir -p "$dest/native"
cp ../sr_rule_generalization_20261229/G/sr_rule_gemma_pilot/{backend,preflight,oracle,step}.py "$dest/native"
cp ../sr_rule_pilot_repair_v3_20261229/kit/g3/{audit,runner,plan}.py "$dest/native"
cp kit/tools/{check_masks,pilot,locked}.py "$dest/native"
cd "$dest"
sha256sum -c CODE.sha256
find . -type f ! -name SERVER_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
sha256sum --quiet -c SERVER_SHA256SUMS
echo "$dest"

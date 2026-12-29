#!/bin/bash
# CPU-only collection after the unique Slurm job exits. Run at the v4 work root.
set -euo pipefail
umask 077
job=$(cat logs/job.id)
[[ "$job" =~ ^[0-9]+$ ]]
state=$(sacct -X -j "$job" -nP -o State)
if [[ "$state" != COMPLETED ]]; then
    # Preserve the original accounting status and require the exact recoverable incident.
    [[ "$job" == 1829187 && "$state" == FAILED ]]
    grep -Fxq 'ValueError: ledger changed' "logs/lhan-v4-cues-$job.log"
    grep -Fq 'G4 verified' logs/verify_1829187.log
    grep -Fq 'K4 verified' logs/verify_1829187.log
    echo 'Slurm FAILED after sampling. Independent CPU verification required.'
fi
test -s G4/done.json
test -s K4/done.json
out=$(mktemp -d "$PWD/review.XXXXXXXX")
echo "$out"
../envs/ssvc-py312/bin/python -B sr_rule_generalization/v4/check_ledger.py | tee "$out/native_check.json"
bash sr_rule_generalization/v4/run.sh verify 2>&1 | tee "$out/recheck.log"
sacct -P -j "$job" --format=JobIDRaw,JobName%45,QOS%50,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES%150,ExitCode,NodeList >"$out/accounting.psv"
cp --parents CODE.sha256 logs/*.log logs/job.id sr_rule_generalization/v4/{run.sh,probe.py,cues.py,DESIGN_zh.md,collect.sh,check_ledger.py} \
    G4/{lock,done,costs,audit,comparison}.json G4/kit/{SHA256SUMS,config/plan.json} G4/logs/preflight.json \
    G4/pilot/*.json G4/pilot/*.jsonl G4/pilot/traces/*.json \
    K4/{base/manifest,done,costs}.json K4/*.jsonl K4/run/*.json K4/run/*/*.json K4/run/*/replay/*.json "$out/"
(
    cd "$out"
    sha256sum --quiet -c CODE.sha256
    find . -type f ! -name SERVER_SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
    sha256sum --quiet -c SERVER_SHA256SUMS
)
echo "Verified $out"

#!/bin/bash
# One CPU-only postflight. No model sampling and no changes to the frozen panel.
set -euo pipefail
umask 077
job=$(cat logs/job.id)
[[ "${PWD##*/}" == sr_rule_gemma_series_20261229 && "$job" =~ ^[0-9]+$ ]]
[[ "$(sacct -X -j "$job" -nP -o State)" = COMPLETED ]]
test -s G4F/done.json
test ! -e K4
test ! -e one_U.json
out=$(mktemp -d "$PWD/review.XXXXXXXX")
echo "$out"
bash sr_rule_generalization/v4/run.sh verify 2>&1 | tee "$out/recheck.log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/sr_rule_generalization/v4"
../envs/ssvc-py312/bin/python -B -c 'from check_ledger import check_traces
from pathlib import Path
check_traces(Path("G4F"))' | tee "$out/native_check.json"
sacct -P -j "$job" --format=JobIDRaw,JobName%45,QOS%50,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES%150,ExitCode,NodeList >"$out/accounting.psv"
cp --parents CODE.sha256 logs/*.log logs/job.id sr_rule_generalization/v4/*.{py,sh} series_fix_inputs.jsonl \
    G4F/{lock,done,costs,audit,comparison}.json G4F/kit/{SHA256SUMS,config/plan.json} G4F/logs/preflight.json \
    G4F/pilot/*.json G4F/pilot/*.jsonl G4F/pilot/traces/*.json "$out/"
(
    cd "$out"
    sha256sum --quiet -c CODE.sha256
    find . -type f ! -name SERVER_SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SERVER_SHA256SUMS
    sha256sum --quiet -c SERVER_SHA256SUMS
)
echo "Verified $out"

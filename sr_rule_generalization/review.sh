#!/bin/bash
# CPU only. Run from the v2 project directory after the pilot has ended.
set -euo pipefail
umask 077
source <(sed -n '/^set -euo pipefail/,/^export PYTHONHASHSEED=/p' sr_rule_generalization/g.sh)
audits=(G/pilot/audit_*)
[[ ${#audits[@]} == 1 && -s ${audits[0]}/review/pilot_summary.json ]]
audit=${audits[0]}
exec 9>>G/pilot/.pilot.lock
flock -n 9
dest=$(mktemp -d "$PWD/out/review.XXXXXXXX")
echo "$dest"
"$py" -B G/kit/tools/pilot.py audit --records "$audit/records.jsonl" --tech "$audit/tech.json" --out "$dest/reaudit"
for f in pilot_summary.json diagnostics.csv pilot_readout.md; do
    cmp "$audit/review/$f" "$dest/reaudit/$f"
done
"$py" -B kit/gemma_v2/gemma.py assess --pilot "$dest/reaudit/pilot_summary.json" --out "$dest/g_gate"
"$py" -B -m sr_rule_gemma_pilot.collect "$audit" "$dest/G"
cmp "$dest/G/review/pilot_summary.json" "$dest/reaudit/pilot_summary.json"
"$py" -B sr_rule_generalization/check_cb.py kit out "$dest/k_verified"
echo "Independent review completed in $dest"

#!/bin/bash
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_hdd/varunhdd/louis-ssvc/sr_rule_gemma_repair24_20270101 ]]
exec 8>logs/submit.lock
flock -n 8
[[ ! -e logs/job.id && ! -e VERIFIED.json ]]
active=$(squeue --me --name=lhan-GR24 -h -o '%i')
[[ -z "$active" ]]
sha256sum --quiet -c RUN.sha256
old="$(dirname "$PWD")/sr_rule_gemma_explore8_20261231"
(cd "$old" && sha256sum --quiet -c BANK.sha256 RETRY.sha256 TRAIN.sha256)
(cd "$old" && sha256sum --quiet -c ../sr_rule_gemma_repair24_20270101/pilot.sha256)
for arm in MD MX PD PX; do
    for n in 04 08; do
        file="$old/$arm/$n.pt"
        expected=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha"])' "$old/$arm/$n.json")
        echo "$expected  $file" | sha256sum --quiet -c -
    done
done
squeue -h -q soujanya-poria-startfund-2026-03 -o "%T %b" | sort | uniq -c > logs/qos-before.txt
sbatch --parsable run.sh >logs/job.id
cat logs/job.id
squeue -j "$(cut -d';' -f1 logs/job.id)" -o "%i %j %T %q %b %M %R %S"

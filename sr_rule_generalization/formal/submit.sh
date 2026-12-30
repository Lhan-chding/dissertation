#!/bin/bash
set -euo pipefail
umask 077
[[ "$PWD" == /projects/_ssd/varunssd/louis-ssvc/sr_rule_gemma_b24_20261230 ]]
exec 8>logs/submission.lock
flock -n 8 || exit 32
sha256sum --quiet -c REGISTER.sha256
sha256sum --quiet -c CODE.sha256
script=sr_rule_generalization/formal/run.sh
for mode in train start; do
    if [[ "$mode" == train ]]; then
        name=lhan-B24
        duration=06:00:00
    else
        name=lhan-B24-S
        duration=01:15:00
    fi
    if [[ -s logs/$mode.id ]]; then
        cat "logs/$mode.id"
        continue
    fi
    active=$(squeue --me -h -n "$name" -o %i)
    [[ -z "$active" ]]
    id=$(sbatch --parsable --job-name="$name" --time="$duration" "$script" "$mode")
    echo "$id" | tee "logs/$mode.id"
done
squeue --me -h -o '%i %j %T %M %q %b %R %S' | grep lhan-B24 || true

#!/bin/bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
exec "$1" -m sr_rule_mechanism.runtime.delivery --bundle "$2" --run "$3"

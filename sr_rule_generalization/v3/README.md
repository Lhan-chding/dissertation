# SR-RULE v3 pilot bridge

Use only with the December 29 repair kit (archive SHA256
`12fe8201499ae96e3ee486b5b2cc914f49cb5107f0ef46cb4518d4158e1a4474`)
and the original on-cluster v2 project. The separate v3 project directory
contains the verified kit in `kit/`, `env.sh`, `launch.sh`, `tmp/` and `logs/`.
All paths in env.sh are relative to that project directory. Use the original
server Python 3.12 environment. Keep research data outside Git.

The input kit owns the CPU checks, fixed plans, eligibility gates, model
execution, and the single optional G3 update. The launch wrapper runs a
single-GPU Slurm allocation. Mode G runs G3 first, followed by K3 only
if the independently reviewed and sealed manifest is registered in
`$K3_WORK/approved.sha256`. Mode K is for a verified outstanding K3 branch.
Do not resubmit a queued or active pilot. Inspect existing locks, receipts,
the Adam intent and COMMIT before any recovery. Neither wrapper authorizes
a formal run.

After both branches reach their stop points, run
`bash sr_rule_generalization/v3/collect.sh` from the v3 project directory.
It creates a fresh review directory. It verifies kit hashes, repeats the
official comparisons and K3 verification, rescores G3 with the production
scorer, checks draw and trace identities, and exports compact audit tables.
K3 subgroup statistics are descriptive. Do not treat an unrun block as a
zero. Keep the source passages, weights and tensor traces on the server.
Slurm accounting, the blind review history, error logs, one-page summary
and archive checksums are added separately at delivery.

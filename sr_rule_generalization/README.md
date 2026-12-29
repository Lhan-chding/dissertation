# SR-RULE generalization pilot v2

Run only in the isolated project directory. The December 29 kit is at `kit`, the original
Gemma kit, bridge and g0 copy are under `G`. Use the historical snapshot and the same
pilot lock. Preserve the first failed attempt and every prior result. Inspect Slurm, lock,
trace and Adam receipts before any submission. These scripts never authorize a new run.

* The original job stopped at a logits processor guard before either task sampled.
  Apply `patch -p0 < ../sr_rule_generalization/gemma.patch` inside the fresh G copy
  of the bridge only. Transformers 5.14.1 creates a minimum-length processor when
  `min_new_tokens=0`. Leave the minimum unset and verify the processor list is empty
  using `bash sr_rule_generalization/g.sh cpu`. Real sampling checks raw and processed
  scores and retains exactly the original public inputs, random streams and reward.
  The Slurm entry `g.sh` calls only the frozen pilot driver. Inspect task errors even
  for a successful exit. Never retry a committed step.
* The blind data review found errors in the original K panel. After permission for a
  text-only revision, run `python sr_rule_generalization/refreeze.py kit out/k_base out/k_r1`
  on the verified original preparation. Keep the independent second review in
  `out/blind_recheck_zh.md`. Pilot IDs, labels, streams, train and held files are fixed.
  The K Slurm entry `k.sh` is text-only, inference-only and stops at 128 closed-book
  draws if fewer than four roots reach 6/8. It cannot select replacement roots.
  Test using `SR_K_DIR="$PWD" bash sr_rule_generalization/k.sh cpu`.
* For this early stop, `bash sr_rule_generalization/review.sh` after G exits reruns
  both CPU audits in a fresh directory under out. The G kit rescoring, native
  rescoring, mask checks and v2 decision use only the committed pilot data.
  The offline command `python sr_rule_generalization/check_cb.py kit out NEW_DIRECTORY`
  needs only the revised 16 pilot rows, manifest, requests, responses, protocol,
  replay, traces and funnel. It does not access train or held records.
  Python 3.10+ is required. Slurm accounting and a human review of raw answers and
  certificates are separate. Do not sum elapsed times of overlapping steps.

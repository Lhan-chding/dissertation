# SR-RULE public instruction pilot

This isolated zero-update probe reuses the sealed Dec 29 v2 and v3 cluster directories. The code accepts only the original L and K3 development panels. The experiment design and its stopping rule are in DESIGN_zh.md. Neither branch calls an optimizer. The archived v3 code and inputs are read-only dependencies.

The working directory on the cluster is sr_rule_prompt_dev_v4_20261229. CODE.sha256 pins the four preregistered files. The wrapper runs in the working directory and uses the registered Slurm allocation for sampling only. The two CPU modes are prepare (before sampling) and verify (after sampling). Never submit again on the basis of a missing local log. Inspect the scheduler and per-key receipts first. collect.sh checks job completion and exports a fresh, compact copy. The private passages, full request manifests, tensor traces and weights remain on the server.

For local readout, run the following from the repository root with paths to the unpacked v2 workspace, original v3 local workspace, collected v4 receipts and an unused output directory. Omit --new for a historical regression. The local workspace includes the sealed blind-review inputs. Do not put private inputs in Git.

```bash
python -B -m sr_rule_generalization.v4.paired --v2 "$V2_LOCAL" --v3 "$V3_LOCAL" --new "$RECEIPTS" --out "$OUT"
python -B -m pytest -q sr_rule_generalization/v4/test_cues.py
```

The chart template uses only public category names and operations. It changes the cue, formatting and numerical instructions together. The inherited 166-row registry is for backend initialization. Only targets_private.jsonl drives the 88 new Gemma requests. Each K4 request uses the original key, stream and passage with the new public cue. No closed-book requests are repeated. K4 uses the original knowledge scoring routine after checking the new per-request hashes and replay receipts against the K4 manifest. The reference to the K3 manifest in the original diagnostics identifies the source of the panel and scoring labels. The signal labels describe development-set behavior only.

## Separate series-name correction

The sealed G4 cue is retained to reproduce the observed placeholder failure. For a separate candidate input, series_fix.chart takes the same public L prompt, replaces the literal S placeholders in the input schema with the public authorized series name (Beta or ReportBeta), and removes both obsolete S substitution instructions. No numerical data, private labels or generated answers are arguments to this transformation. This makes the selected series explicit in the schema as well as in the final cue. Results from that condition must be reported separately. The frozen v4 launcher still uses its original inputs.

Job 1829187 exited after writing all records. The executing revision 712ace91 compared in-memory tuples to decoded lists. The raw Slurm state stays FAILED. The corrected ledger check compares exact serialized bytes. The collector additionally authenticates each original trace against its receipt, compares every draw against the corresponding part, checks the combined ledger, and reruns the native audits. The original code pinned by CODE.sha256 is retained with the receipts. For the corrected code include check_ledger.py in the provenance manifest of any separately authorized new experiment.

## G4F frozen Gemma validation

Use the separate sr_rule_gemma_series_20261229 work root. The directory selects the single Gemma branch in run.sh and probe.py. The source-name cue must match the previously delivered 88 prompts and all native processor traces. Verify each entry against the prior L and G4 panels, including group stream, per-draw stream, image, private rule and mask. The only changed request fields are the public prompt and its derived input identifier. No update is available. The submitted job name overrides the generic header with lhan-G4F.

collect_series.sh only verifies the finished allocation. Use the local paired command above with --new pointing to the original G4 collection and --fixed pointing to the G4F collection. This verifies all 600 historical and current Gemma draws together and omits the unrelated knowledge analysis. The original v3 signal thresholds remain descriptive. A pass cannot launch training.

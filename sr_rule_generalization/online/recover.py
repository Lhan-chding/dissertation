"""Read-only SSD source. Continue job 1834134 on project HDD after quota failure."""

import math
import shutil
import sys
import uuid
from pathlib import Path

import online
import replay
import torch
from adapter.training import native_j_advantages
from mm_core import training as ops
from online import driver, load, need, optimize, read, sha
from runtime_contract import check_numerics

from sr_rule_gemma_pilot import step
from sr_rule_mechanism.runtime import training as tx

BASE = Path("/projects/_ssd/varunssd/louis-ssvc")
ROOT = Path.cwd()
SRC = BASE / "sr_rule_gemma_online8_20261231"
PINS = {
    "state.pt": "9b8e72eeaaaf579141728dcced6b691bf6bb556ea91e0eaec1e9b295622126eb",
    "groups.jsonl": "a4c7fba9b638c2ebdf2dd08e4fe928ddaf7a065c712b8332bd81737f85ca45e8",
    "TRACES.jsonl": "e7b5fec30dc46dfbb0f41538b10e49979c20bfeb7cbecb95b284159db862c807",
    "NUMERICS.json": "ab3b0d5cb868ccff1a876bc5f994ebe2b64370db634e177acf3a23b8b65b4e8b",
}


class Resume(optimize.Trainer):
    def advance(self, number, groups, masks):
        if number != 5 or self.arm != "MZERO_C":
            return super().advance(number, groups, masks)
        # No optimizer/scheduler call. Inspect the saved post-Adam transition
        # against the restored step 4 state and the original immutable G8 data.
        src = SRC / self.arm / "steps"
        marker = src / "ADAM_05.json"
        need(
            sha(marker) == "bfd779e42a0eef234276ebaecdd67153232edb517a44300d67f3f74f51562a11",
            "intent",
        )
        intent = load(marker)
        header = self._header(5)
        need(
            self.completed == 4
            and intent == dict(header, stage=intent["stage"], policy_before=self.policy),
            "chain",
        )
        prior = src / intent["stage"]
        need(
            not (prior / "COMMIT.json").exists() and (prior / "UPDATE.json").stat().st_size == 0,
            "failure boundary",
        )
        stage = self.folder / (".restore-" + uuid.uuid4().hex)
        stage.mkdir()
        for f, pin in PINS.items():
            shutil.copyfile(prior / f, stage / f)
            need(sha(stage / f) == pin, "saved state integrity")
        credits = [
            optimize._group(self.arm, 5, i, g, m, self.engine.meta[g["key"]], native_j_advantages)
            for i, (g, m) in enumerate(zip(groups, masks, strict=True))
        ]
        need(
            len(credits) == 16 and credits == list(read(stage / "groups.jsonl")), "credit mismatch"
        )
        batch = list(optimize._rows(self.engine, groups, credits, self.policy, self.reference_hash))
        need(len(batch) == 128, "batch size")
        for r, t in zip(batch, read(stage / "TRACES.jsonl"), strict=True):
            need(
                all(
                    r[k] == t[k]
                    for k in (
                        "tokens",
                        "sampler_logprobs",
                        "row_id",
                        "draw",
                        "slot",
                        "finish_reason",
                    )
                ),
                "trace",
            )
        diag = load(stage / "NUMERICS.json")["numerics"]
        check_numerics(diag)
        need(
            diag["status"] == "FINITE" and diag["denominator"] == diag["backward_calls"] == 128,
            "numerics",
        )
        before = ops.trainable_state(self.model)
        need(
            ops.state_hash(before) == self.policy and self.scheduler.last_epoch == 4, "checkpoint 4"
        )
        state = torch.load(stage / "state.pt", map_location="cpu", weights_only=True)
        hashes = {
            k + "_sha256": ops.state_hash(state[k])
            for k in ("policy", "reference", "optimizer", "scheduler", "rng")
        }
        updated = hashes["policy_sha256"]
        expected = ops.state_hash(state)
        delta = math.sqrt(
            math.fsum(
                float((state["policy"][k].double() - v.double()).square().sum())
                for k, v in before.items()
            )
        )
        need(
            delta > 0
            and updated != self.policy
            and hashes["reference_sha256"] == self.reference_hash,
            "saved update",
        )
        optimize._install(self.params, state["policy"])
        probe = step._probe(self.model, batch[0])
        self._restore(stage / "state.pt", 5, expected, updated)
        actual = step._probe(self.model, batch[0])
        need(
            torch.equal(probe, actual)
            and self.scheduler.last_epoch == 5
            and ops.frozen_hash(self.model) == self.base_hash,
            "restore",
        )
        tx.write_json(
            stage / "UPDATE.json",
            dict(
                recovery="1834134 post-Adam snapshot, calls inferred from cursor 4 to 5",
                recovery_code=sha(ROOT / "RECOVER.sha256"),
                task="B",
                arm=self.arm,
                step=5,
                optimizer_calls=1,
                scheduler_calls=1,
                **hashes,
                policy_before_sha256=self.policy,
                parameter_update_norm=delta,
                restored_state_sha256=expected,
                probe_row=batch[0]["row_id"],
                logits_sha256=ops.state_hash(actual),
                reload_logits_max_abs=float((probe - actual).abs().max()),
                frozen_base_sha256=self.base_hash,
                group_receipts_sha256=tx.object_sha(groups),
                mask_calibration=self.calibration,
            ),
        )
        tx.write_json(stage / "TIMING.json", dict(status="UNKNOWN_DISK_QUOTA", job=1834134))
        commit = dict(
            header,
            policy=updated,
            files={k: sha(stage / k) for k in optimize.FILES},
            seconds=None,
            peak_GiB=None,
            recovery="Recovered persisted optimizer step. No Adam replay.",
        )
        tx.write_json(stage / "COMMIT.json", commit)
        tx.sync_directory(stage)
        dest = self.folder / "05"
        need(not dest.exists() and not (self.folder / marker.name).exists(), "already committed")
        stage.rename(self.folder / intent["stage"])
        shutil.copyfile(marker, self.folder / marker.name)
        (self.folder / intent["stage"]).rename(dest)
        tx.sync_directory(self.folder)
        self.policy, self.previous, self.completed = updated, sha(dest / "COMMIT.json"), 5
        print("RESTORED POST-ADAM", self.arm, updated, flush=True)
        return commit


def main(rank):
    need(
        Path("/projects/_hdd/varunhdd/louis-ssvc") / SRC.name == ROOT and rank in (0, 1),
        "isolation",
    )
    arm = optimize.ARMS[rank]
    need(not (SRC / "M50/steps/ADAM_05.json").exists(), "unexpected M50 intent")
    for slot in range(16):
        key = f"B.M50.05.{slot:02}"
        for name in (f"parts/{key}.json", f"traces/{key}.pt", f"views/{key}.json"):
            need(sha(ROOT / arm / name) == sha(SRC / arm / name), "step 5 cache")
    online.B = BASE / "sr_rule_gemma_b24_20261230"
    replay.DEV = driver.OLD = BASE / "sr_rule_gemma_step_20261230"
    optimize.Trainer = Resume
    online.main(rank)


if __name__ == "__main__":
    main(int(sys.argv[1]))

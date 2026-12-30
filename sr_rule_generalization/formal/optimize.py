"""Native Gemma optimizer with a fixed g0 teacher and a per-arm commit chain."""

from __future__ import annotations

import math
import os
import time
import uuid
from collections import Counter

import numpy as np
import torch

from sr_rule_feedback.train import _apply_mask, calibrate_masks
from sr_rule_gemma_pilot import step
from sr_rule_mechanism.runtime import training as tx
from sr_rule_mechanism.runtime.training_backend import require

FILES = {"state.pt", "UPDATE.json", "TRACES.jsonl", "NUMERICS.json", "TIMING.json", "groups.jsonl"}
ARMS = ("M50", "MZERO_C")


def _group(arm, number, slot, group, mask, meta, advantages):
    key = f"B.M50.{number:02}.{slot:02}"
    side, variant = meta["authority"], meta["variant"]
    keep = int(arm == "M50" or side == "X")
    require(
        arm in ARMS
        and side in ("C", "X")
        and variant in ("D", "E")
        and group["key"] == key == meta["key"]
        and mask
        == dict(
            arm=arm,
            step=number,
            slot=slot,
            key=f"B.{arm}.{number:02}.{slot:02}",
            input_key=key,
            policy_keep=keep,
            kl_keep=1,
            authority=side,
            variant=variant,
            denominator=128,
        ),
        "Unregistered input or mask",
    )
    items = group["items"]
    require(
        len(items) == 8 and all(x["key"] == key and x["draw"] == i for i, x in enumerate(items)),
        "G8 order",
    )
    j = [x["s"]["J_train"] for x in items]
    c = [x["s"]["c_strict"] for x in items]
    require(all(x in (0, 1) for x in j + c), "Nonbinary J or c")
    raw = list(advantages(j))
    used = _apply_mask(raw, keep)
    # Independent mirror check. No pilot checker exists for the X-only arm.
    p = sum(j) / 8
    sd = math.sqrt(p * (1 - p))
    expected = [(v - p) / sd if sd else 0.0 for v in j]
    require(raw == expected and used == [a * keep for a in expected], "G8 credit mismatch")
    return dict(
        task="B",
        arm=arm,
        step=number,
        slot=slot,
        input_key=key,
        variant=variant,
        side=side,
        policy_keep=keep,
        kl_keep=1,
        J=j,
        c=c,
        A_raw=raw,
        A_used=used,
        root_id=meta["root_id"],
    )


def _rows(engine, groups, credits, policy, reference):
    for g, credit in zip(groups, credits, strict=True):
        key = g["key"]
        meta, trace = engine.meta[key], engine.trace(key)
        require(len(trace["ids"]) == len(trace["logps"]) == 8, "Incomplete trace")
        for i, x in enumerate(g["items"]):
            r = x["r"]
            tokens, sampler = trace["ids"][i], trace["logps"][i]
            require(
                r["policy_sha256"] == policy
                and r["reference_sha256"] == reference
                and str(r["draw_seed"]) == str(meta["draw_seeds"][i])
                and str(r["group_seed"]) == str(meta["group_seed"])
                and r["group_size"] == 8
                and r["group_row_index"] == i
                and r["generation_status"] == "COMPLETE"
                and not r["technical_validation_errors"]
                and r["tokens"] == tokens
                and r["sampler_logprobs"] == sampler
                and len(tokens) == len(sampler) == r["completion_token_count"]
                and all(map(math.isfinite, sampler)),
                f"Unmatched rollout {key}.{i}",
            )
            yield dict(
                row_id=f"{key}.{i}",
                qid=credit["root_id"],
                tokens=tokens,
                sampler_logprobs=sampler,
                inputs=trace["inputs"],
                slot=credit["slot"],
                draw=i,
                finish_reason=r["finish_reason"],
            )


def _accumulate(model, params, rows, credits, stage, timers, first):
    from runtime_contract import check_numerics
    from sr_f5.training import numerical_audit
    from sr_f6.objective import sequence_loss

    totals = dict.fromkeys(("loss", "native", "aux", "kl", "kl_unweighted"), 0.0)
    traces = []
    device = next(model.parameters()).device
    for row in rows:
        credit = credits[row["slot"]]
        a = credit["A_used"][row["draw"]]
        with step._measure(timers, "policy_forward", device):
            current = step._forward(model, row["inputs"], row["tokens"])
            sampler = current.new_tensor(row["sampler_logprobs"])
            ref = row["ref"].to(device)
            require(sampler.tolist() == row["sampler_logprobs"], "Sampler precision changed")
            terms = sequence_loss(current, sampler, ref, a, 0.0)
            require(terms["kl"].requires_grad and credit["kl_keep"] == 1, "Missing KL")
            if not credit["policy_keep"]:
                require(float(terms["native"].detach()) == 0, "Masked policy leak")
        with step._measure(timers, "backward", device):
            (terms["loss"] / 128).backward()
        values = {k: float(terms[k].detach()) for k in totals}
        for k, v in values.items():
            totals[k] += v / 128
        traces.append(
            dict(
                {k: v for k, v in row.items() if k not in ("inputs", "ref")},
                train_logprobs=current.detach().tolist(),
                reference_logprobs=ref.tolist(),
                advantage_fp32=float(current.new_tensor(a)),
                **values,
            )
        )
        del terms, current, sampler, ref
    tx.write_rows(stage / "TRACES.jsonl", traces)
    diag = numerical_audit(traces)
    require(
        len(traces) == 128
        and diag["status"] == "FINITE"
        and all(map(math.isfinite, totals.values()))
        and all(p.grad is not None for p in params),
        "Bad G update",
    )
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    clipped = torch.stack([p.grad.detach().double().square().sum() for p in params]).sum().sqrt()
    delta = torch.tensor(
        [
            abs(x - y)
            for r in traces
            for x, y in zip(r["train_logprobs"], r["reference_logprobs"], strict=True)
        ]
    )
    diag.update(
        kl_unweighted=totals["kl_unweighted"],
        gradient_norm_before_clip=float(norm),
        gradient_norm_after_clip=float(clipped),
        denominator=128,
        backward_calls=128,
        reference_max_abs=float(delta.max()),
        reference_p99_abs=float(delta.quantile(0.99)),
        reference_mean_abs=float(delta.mean()),
    )
    tx.write_json(stage / "NUMERICS.json", dict(numerics=diag, totals=totals))
    check_numerics(diag)
    require(not first or diag["reference_max_abs"] == 0, "Step one did not start from g0")
    # A unanimous batch has zero advantages. Keep the registered KL and Adam cursor.


def _install(params, state):
    require(list(params) == list(state), "Adapter order changed")
    with torch.no_grad():
        for k, p in params.items():
            require(
                p.shape == state[k].shape and p.dtype == state[k].dtype == torch.float32,
                "LoRA shape/dtype",
            )
            p.copy_(state[k])


class Trainer:
    def __init__(self, engine, folder, arm, identity):
        from mm_core import training as ops
        from sr_f3_ce.training import fresh_optimizer
        from sr_f6.objective import sequence_loss

        require(arm in ARMS, "Unknown arm")
        self.arm, self.engine, self.model, self.identity = arm, engine, engine.model, identity
        self.folder = folder / "steps"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        self.reference = ops.trainable_state(self.model)
        self.policy = self.reference_hash = ops.state_hash(self.reference)
        require(
            engine.adapter_hash == self.reference_hash and not self.model.training and self.params,
            "Expected g0",
        )
        self.base_hash = ops.frozen_hash(self.model)
        self.base_versions = [
            (p, p._version) for p in self.model.parameters() if not p.requires_grad
        ]
        self.optimizer, self.scheduler = fresh_optimizer(self.model)
        self.completed, self.previous = 0, None
        self.calibration = calibrate_masks(sequence_loss)
        self._resume()

    def _header(self, n):
        return dict(
            step=n,
            arm=self.arm,
            identity=self.identity,
            reference=self.reference_hash,
            previous_commit_sha256=self.previous,
        )

    def _resume(self):
        """Check each durable transition. A missing intent never authorizes a skipped step."""
        for n in range(1, 25):
            dest = self.folder / f"{n:02}"
            marker = self.folder / f"ADAM_{n:02}.json"
            if not marker.exists():
                require(not dest.exists(), "Missing Adam intent")
                continue
            intent = tx.load_json(marker)
            name = intent["stage"]
            require(
                n == self.completed + 1
                and name.startswith(f".{n:02}.")
                and "/" not in name
                and intent == dict(self._header(n), stage=name, policy_before=self.policy),
                "Invalid Adam intent",
            )
            source = dest if dest.exists() else self.folder / name
            require(
                not source.is_symlink() and (source / "COMMIT.json").is_file(),
                "Uncommitted Adam attempt, do not repeat",
            )
            receipt = tx.load_json(source / "COMMIT.json")
            require(
                all(receipt[k] == v for k, v in self._header(n).items())
                and set(receipt["files"]) == FILES
                and all(tx.sha(source / file) == pin for file, pin in receipt["files"].items()),
                "Invalid commit",
            )
            proof = tx.load_json(source / "UPDATE.json")
            require(
                proof["policy_before_sha256"] == self.policy
                and proof["policy_sha256"] == receipt["policy"]
                and proof["reference_sha256"] == self.reference_hash
                and proof["frozen_base_sha256"] == self.base_hash
                and proof["step"] == n
                and proof["arm"] == self.arm
                and proof["reload_logits_max_abs"] == 0
                and proof["optimizer_calls"] == proof["scheduler_calls"] == 1,
                "Update chain mismatch",
            )
            if source != dest:
                source.rename(dest)
                tx.sync_directory(self.folder)
            self.policy, self.previous, self.completed = (
                receipt["policy"],
                tx.sha(dest / "COMMIT.json"),
                n,
            )
        if self.completed:
            path = self.folder / f"{self.completed:02}"
            proof = tx.load_json(path / "UPDATE.json")
            self._restore(
                path / "state.pt", self.completed, proof["restored_state_sha256"], self.policy
            )

    def _snapshot(self, n):
        from mm_core import training as ops
        from sr_f3_ce.training import finite_tree, validate_optimizer

        opt, sch = self.optimizer, self.scheduler
        validate_optimizer(opt, sch, model=self.model)
        require(
            sch.last_epoch == n
            and len(opt.state) == len(self.params)
            and all(float(s["step"]) == n for s in opt.state.values()),
            "Adam cursor",
        )
        rng = ops.capture_rng()
        state = rng["numpy"]
        rng["numpy"] = (state[0], state[1].tolist(), *state[2:])
        result = dict(
            identity=self.identity,
            arm=self.arm,
            task="B",
            parent="g0",
            step=n,
            train_seed=2026120711,
            parameter_names=list(self.params),
            policy=ops.trainable_state(self.model),
            reference=self.reference,
            optimizer=ops._cpu_tree(opt.state_dict()),
            scheduler=sch.state_dict(),
            rng=rng,
        )
        require(finite_tree(result), "Nonfinite checkpoint")
        return result

    def _restore(self, path, n, expected, policy):
        from mm_core import training as ops
        from sr_f3_ce.training import fresh_optimizer

        s = torch.load(path, map_location="cpu", weights_only=True)
        require(
            ops.state_hash(s) == expected
            and s["identity"] == self.identity
            and s["step"] == n
            and s["arm"] == self.arm
            and ops.state_hash(s["reference"]) == self.reference_hash
            and ops.state_hash(s["policy"]) == policy,
            "Checkpoint drift",
        )
        _install(self.params, s["policy"])
        self.optimizer, self.scheduler = fresh_optimizer(self.model)
        self.optimizer.load_state_dict(s["optimizer"])
        self.scheduler.load_state_dict(s["scheduler"])
        rng = dict(s["rng"])
        a = rng["numpy"]
        rng["numpy"] = (a[0], np.asarray(a[1], dtype=np.uint32), *a[2:])
        ops.restore_rng(rng)
        require(ops.state_hash(self._snapshot(n)) == expected, "Full resume mismatch")

    def advance(self, number, groups, masks):
        from adapter.training import native_j_advantages
        from mm_core import training as ops

        require(number == self.completed + 1 and number <= 24, "Not next update")
        dest = self.folder / f"{number:02}"
        intent = self.folder / f"ADAM_{number:02}.json"
        require(not dest.exists() and not intent.exists(), "Existing Adam attempt")
        require(
            not self.model.training and all(p.grad is None for p in self.params.values()),
            "Dirty policy",
        )
        stage = self.folder / f".{number:02}.{uuid.uuid4().hex}"
        stage.mkdir()
        device = next(self.model.parameters()).device
        start = time.monotonic()
        timers = {}
        rng = ops.capture_rng()
        with step._measure(timers, "audit", device):
            before = ops.trainable_state(self.model)
            require(
                ops.state_hash(before) == self.policy and len(groups) == len(masks) == 16,
                "Wrong batch",
            )
            credits = [
                _group(self.arm, number, i, g, m, self.engine.meta[g["key"]], native_j_advantages)
                for i, (g, m) in enumerate(zip(groups, masks, strict=True))
            ]
            require(
                Counter(r["side"] + r["variant"] for r in credits) == dict(CD=6, CE=2, XD=6, XE=2),
                "Group mix",
            )
            tx.write_rows(stage / "groups.jsonl", credits)
            rows = list(_rows(self.engine, groups, credits, self.policy, self.reference_hash))
            receipt_hash = tx.object_sha(groups)
        with (
            step._measure(timers, "reference_forward", device),
            step._fork(self.model) as ref,
            torch.no_grad(),
        ):
            _install(ref, self.reference)
            require(ops.state_hash(ref) == self.reference_hash, "Reference drift")
            for row in rows:
                row["ref"] = step._forward(self.model, row["inputs"], row["tokens"]).cpu()
        require(ops.state_hash(self.params) == self.policy, "Reference mutated policy")
        _accumulate(
            self.model, list(self.params.values()), rows, credits, stage, timers, number == 1
        )
        with step._measure(timers, "optimizer", device):
            require(
                ops.state_hash(ops.capture_rng()) == ops.state_hash(rng), "Forward consumed RNG"
            )
            tx.write_json(
                intent, dict(self._header(number), stage=stage.name, policy_before=self.policy)
            )
            tx.sync_directory(self.folder)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            require(ops.state_hash(ops.capture_rng()) == ops.state_hash(rng), "Adam consumed RNG")
        with step._measure(timers, "save", device):
            state = self._snapshot(number)
            hashes = {
                k + "_sha256": ops.state_hash(state[k])
                for k in ("policy", "reference", "optimizer", "scheduler", "rng")
            }
            updated = hashes["policy_sha256"]
            delta = math.sqrt(
                math.fsum(
                    float((state["policy"][k].double() - v.double()).square().sum())
                    for k, v in before.items()
                )
            )
            expected = ops.state_hash(state)
            with (stage / "state.pt").open("xb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            probe = step._probe(self.model, rows[0])
            del state
        with step._measure(timers, "reload", device):
            self._restore(stage / "state.pt", number, expected, updated)
            actual = step._probe(self.model, rows[0])
            require(
                torch.equal(probe, actual)
                and all(p._version == v for p, v in self.base_versions)
                and hashes["reference_sha256"] == self.reference_hash,
                "Frozen weights or logits changed",
            )
            if number == 24:
                require(ops.frozen_hash(self.model) == self.base_hash, "Frozen base changed")
        tx.write_json(
            stage / "UPDATE.json",
            dict(
                task="B",
                arm=self.arm,
                step=number,
                optimizer_calls=1,
                scheduler_calls=1,
                **hashes,
                policy_before_sha256=self.policy,
                parameter_update_norm=delta,
                restored_state_sha256=expected,
                probe_row=rows[0]["row_id"],
                logits_sha256=ops.state_hash(actual),
                reload_logits_max_abs=0.0,
                frozen_base_sha256=self.base_hash,
                group_receipts_sha256=receipt_hash,
                mask_calibration=self.calibration,
            ),
        )
        tx.write_json(stage / "TIMING.json", timers)
        files = {name: tx.sha(stage / name) for name in FILES}
        commit = dict(
            self._header(number),
            policy=updated,
            files=files,
            seconds=time.monotonic() - start,
            peak_GiB=max(t["peak_GiB"] for t in timers.values()),
        )
        tx.write_json(stage / "COMMIT.json", commit)
        tx.sync_directory(stage)
        stage.rename(dest)
        tx.sync_directory(self.folder)
        self.policy, self.previous, self.completed = updated, tx.sha(dest / "COMMIT.json"), number
        return commit

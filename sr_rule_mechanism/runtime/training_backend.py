"""Production objective, optimizer, and transferable checkpoint state for SR-RULE."""
from __future__ import annotations

import copy
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_input(request, inputs_root):
    return {
        "prompt": request["prompt"],
        "image_file": request["image_file"],
        "image_sha256": request["image_sha256"],
        "assistant_prefill": request.get("assistant_prefill", "{"),
        "root": str(inputs_root),
    }


class Engine:
    def __init__(self, bundle, bindings, parent, output, seed, run_id):
        from .backend import Backend

        self.backend = Backend(Path(bundle), bindings, parent, Path(output))
        self.runtime = self.backend.runtime
        self.reference = self.backend.reference
        self.ops = self.backend.native_ops
        self.parent = parent
        self.run_id = run_id
        self.seed = seed
        self.step = 0
        self.runtime.identity.update(run_id=run_id, train_seed=seed, step=0)
        self.model = self.backend.model
        self.optimizer = self.backend.optimizer
        self.scheduler = self.backend.scheduler
        self.parameters = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        require(len(self.parameters) == 496 and self.parameters.keys() == self.reference.keys(),
                "Expected the 496 registered LoRA parameters")

    def prepare(self, request, inputs_root):
        return self.backend.prepare(public_input(request, inputs_root))

    def sample(self, request, inputs_root, seed):
        raw, = self.backend.generate(public_input(request, inputs_root), seed, [seed])
        return dict(raw, request_id=request["request_id"])

    def sample_group(self, group, inputs_root):
        rows = self.backend.generate(public_input(group, inputs_root), group["group_seed"],
                                     group["draw_seeds"])
        require(len(rows) == len(group["request_ids"]) == 8, "Incomplete training G8")
        return [dict(row, request_id=rid, group_id=group["group_id"], draw=i,
                     draw_seed=group["draw_seeds"][i], root_id=group["root_id"],
                     authority=group["authority"], input_id=group["input_id"], case_id=group["case_id"])
                for i, (rid, row) in enumerate(zip(group["request_ids"], rows, strict=True))]

    def load_policy(self, policy, *, source_step=None):
        import torch

        require(source_step is None or (type(source_step) is int and source_step >= 0),
                "Invalid inference source step")
        require(policy.keys() == self.parameters.keys(), "Policy parameter names differ")
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                value = policy[name]
                require(value.shape == parameter.shape and value.dtype == parameter.dtype == torch.float32
                        and torch.isfinite(value).all().item(), f"Invalid policy tensor {name}")
                parameter.copy_(value)
        self.runtime.identity["policy_hash"] = self.ops.state_hash(policy)
        if source_step is not None:
            # This labels the loaded policy for inference. Adam's cursor is
            # restored only from a checkpoint containing its actual moments.
            self.runtime.identity["step"] = source_step

    def snapshot(self):
        from mm_core.training import _cpu_tree

        rng = self.ops.capture_rng()
        packed = dict(rng)
        algorithm, keys, position, has_gauss, cached = rng["numpy"]
        packed["numpy"] = (algorithm, keys.tolist(), position, has_gauss, cached)
        policy = self.ops.trainable_state(self.model)
        optimizer = _cpu_tree(self.optimizer.state_dict())
        scheduler = _cpu_tree(self.scheduler.state_dict())
        return dict(schema="srrm-full-resume-v1", step=self.step, run_id=self.run_id,
                    parent=self.parent, train_seed=self.seed, parameter_names=list(self.parameters),
                    policy=policy, policy_sha256=self.ops.state_hash(policy),
                    reference_sha256=self.backend.reference_sha256,
                    optimizer=optimizer, optimizer_sha256=self.ops.state_hash(optimizer),
                    scheduler=scheduler, scheduler_sha256=self.ops.state_hash(scheduler),
                    rng=packed, rng_sha256=self.ops.state_hash(rng))

    def _unpack_rng(self, packed, expected_digest):
        import numpy as np

        rng = dict(packed)
        algorithm, keys, position, has_gauss, cached = rng["numpy"]
        rng["numpy"] = (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
        require(len(rng["cuda"]) == self.runtime.torch.cuda.device_count(), "RNG GPU count differs")
        digest = self.ops.state_hash(rng)
        require(expected_digest is None or expected_digest == digest, "Saved RNG differs from its digest")
        return rng, digest

    def _restore_rng(self, rng, digest):
        self.ops.restore_rng(rng)
        require(self.ops.state_hash(self.ops.capture_rng()) == digest, "RNG restore failed")

    def load_state(self, state):
        require(state["reference_sha256"] == self.backend.reference_sha256, "Wrong reference")
        if "parameter_names" in state:
            require(state["parameter_names"] == list(self.parameters), "Optimizer parameter order differs")
        for key in ("policy", "optimizer", "scheduler"):
            if key + "_sha256" in state:
                require(self.ops.state_hash(state[key]) == state[key + "_sha256"], f"Changed {key}")
        rng, rng_hash = self._unpack_rng(state["rng"], state.get("rng_sha256"))
        self.load_policy(state["policy"])
        # PyTorch can retain caller-owned CPU Adam tensors, including the
        # scalar step counter, when load_state_dict needs no device conversion.
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.scheduler.load_state_dict(copy.deepcopy(state["scheduler"]))
        self.ops.validate_optimizer(self.optimizer, self.scheduler, model=self.model)
        self.step = state["step"]
        require(self.scheduler.last_epoch == self.step and
                all(float(v["step"]) == self.step for v in self.optimizer.state.values()) and
                len(self.optimizer.state) == (496 if self.step else 0), "Adam/scheduler cursor differs")
        self._restore_rng(rng, rng_hash)
        for name, loaded in (("optimizer", self.optimizer.state_dict()), ("scheduler", self.scheduler.state_dict())):
            expected = state.get(name + "_sha256")
            if expected:
                require(self.ops.state_hash(loaded) == expected, f"Restored {name} state differs")
        self.runtime.identity.update(step=self.step, policy_hash=self.ops.state_hash(state["policy"]))

    def restore_historical_start_rng(self, packed_rng, expected_digest):
        """Restore the registered SATDOSE GENESIS RNG from its byte-equivalent midpoint."""
        require(self.parent == "b0" and self.step == 0 and len(self.optimizer.state) == 0,
                "Historical START requires a fresh b0 fork")
        # All four archived first_two_control/*/*/baseline/audit/GENESIS.json
        # receipts have these identical optimizer, scheduler and native RNG digests.
        require(self.ops.state_hash(self.optimizer.state_dict()) ==
                "76bd5052823f85b9bc18597126c0b33b26e2fd2671e4203209cec651a3cc9853" and
                self.ops.state_hash(self.scheduler.state_dict()) ==
                "d682c15ea98a689a969c40ea3f2fac46bf397bd61644293aebf3cc9e201e7fe4",
                "Fresh Adam/scheduler differs from historical GENESIS")
        require(expected_digest == "ba8e99780ff91ed343b1d0d4f02525f803160a7628e71e6beb4b83d67aec084d",
                "Historical midpoint RNG differs from GENESIS")
        self._restore_rng(*self._unpack_rng(packed_rng, expected_digest))

    def update(self, rows, advantages, inputs_root=None):
        """Apply exactly one same-policy update on 128 original completion trajectories."""
        from runtime_contract import check_numerics
        from sr_f5.training import numerical_audit
        from sr_f6.objective import sequence_loss
        import torch

        require(len(rows) == len(advantages) == 128 and len({r["request_id"] for r in rows}) == 128,
                "Update requires 128 distinct ordered draws")
        policy_hash = self.backend.policy_sha256
        require(all(row["policy_sha256"] == policy_hash and
                    row["reference_sha256"] == self.backend.reference_sha256 for row in rows),
                "Rollout and update endpoints differ")
        require(all(p.grad is None for p in self.parameters.values()), "Dirty optimizer")
        before_rng = self.ops.capture_rng()
        original_mode = self.model.training
        self.model.eval()
        traces = []
        totals = dict.fromkeys(("loss", "native", "aux", "kl", "kl_unweighted"), 0.0)
        try:
            for row, advantage in zip(rows, advantages, strict=True):
                current, sampler, reference = self.backend.forward_original(row)
                require(current.numel() == row["completion_token_count"] == len(row["tokens"])
                        and sampler.detach().cpu().tolist() == row["sampler_logprobs"],
                        "Teacher/sampler completion token alignment differs")
                terms = sequence_loss(current, sampler, reference, advantage, 0.0)
                (terms["loss"] / 128).backward()
                for name in totals:
                    totals[name] += float(terms[name].detach()) / 128
                traces.append(dict(row_id=row["request_id"], qid=row.get("root_id", row["request_id"]),
                                   tokens=row["tokens"], sampler_logprobs=row["sampler_logprobs"],
                                   train_logprobs=current.detach().cpu().tolist(),
                                   reference_logprobs=reference.detach().cpu().tolist()))
                del current, sampler, reference, terms
            numerics = numerical_audit(traces)
            require(numerics["status"] == "FINITE" and all(map(math.isfinite, totals.values())),
                    "Nonfinite training numerics")
            require(all(p.grad is not None for p in self.parameters.values()), "Incomplete gradients")
            params = list(self.parameters.values())
            norm_before = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            norm_after = torch.stack([p.grad.detach().double().square().sum() for p in params]).sum().sqrt()
            numerics.update(kl_unweighted=totals["kl_unweighted"], gradient_norm_before_clip=float(norm_before),
                            gradient_norm_after_clip=float(norm_after))
            check_numerics(numerics)
            # Historical production.capture_update restores the caller's complete
            # RNG before the sole AdamW step, including on a shadow E1 branch.
            self.ops.restore_rng(before_rng)
            self.optimizer.step()
            self.scheduler.step()
            require(self.ops.state_hash(self.ops.capture_rng()) == self.ops.state_hash(before_rng),
                    "Native Adam/scheduler consumed RNG")
        except BaseException:
            self.ops.restore_rng(before_rng)
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train(original_mode)
        self.step += 1
        require(self.scheduler.last_epoch == self.step and len(self.optimizer.state) == 496 and
                all(float(s["step"]) == self.step for s in self.optimizer.state.values()),
                "Optimizer/scheduler cursor differs")
        require(self.ops.finite_tree(self.optimizer.state_dict()), "Nonfinite Adam state")
        after = self.ops.trainable_state(self.model)
        require(self.ops.finite_tree(after), "Nonfinite policy")
        new_hash = self.ops.state_hash(after)
        require(self.ops.state_hash(self.reference) == self.backend.reference_sha256, "Reference changed")
        self.runtime.identity.update(step=self.step, policy_hash=new_hash)
        return dict(step=self.step, policy_before_sha256=policy_hash, policy_after_sha256=new_hash,
                    reference_sha256=self.backend.reference_sha256, sequence_denominator=128,
                    optimizer_calls=1, scheduler_calls=1, backward_calls=128, totals=totals,
                    numerics=numerics, traces=traces)

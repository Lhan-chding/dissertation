"""A discarded technical fork for the FP32 native sampler, loss and state codec."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .training_backend import Engine


def canary(bundle, bindings, output, parent="b0"):
    import torch
    from PIL import Image, ImageDraw

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    engine = Engine(bundle, bindings, parent, output, 18077, "technical-canary")
    backend = engine.backend
    from sr_f6.objective import sequence_loss
    from sr_f5.training import numerical_audit
    from runtime_contract import check_numerics

    path = output / "technical_chart.png"
    image = Image.new("RGB", (1024, 768), "white")
    canvas = ImageDraw.Draw(image)
    canvas.rectangle((200, 320, 340, 680), fill="navy")
    canvas.rectangle((560, 200, 700, 680), fill="teal")
    canvas.text((200, 685), "A", fill="black")
    canvas.text((560, 685), "B", fill="black")
    image.save(path)
    public = dict(prompt='Which colored bar is taller? Reply with a JSON object with key "bar".',
                  image_file=path.name, image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  assistant_prefill="{", root=str(output))
    state_path = output / "technical_state.pt"
    torch.save(engine.snapshot(), state_path)
    rows = backend.generate(public, 18077, list(range(19001, 19009)))
    if [r["group_row_index"] for r in rows] != list(range(8)) or any(
        r["group_seed"] != 18077 or r["group_size"] != 8 or
        r["draw_seed"] != 19001 + i or r["technical_validation_errors"] for i, r in enumerate(rows)
    ):
        raise RuntimeError("Incomplete technical G8")
    current, sampler, reference = backend.forward_original(rows[0])
    terms = sequence_loss(current, sampler, reference, 1.0, 0.0)
    terms["loss"].backward()
    audit = numerical_audit([dict(row_id="canary", qid="canary", tokens=rows[0]["tokens"],
                                  train_logprobs=current.detach().cpu().tolist(),
                                  reference_logprobs=reference.tolist(), sampler_logprobs=sampler.tolist())])
    params = list(engine.parameters.values())
    before = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    after = torch.stack([p.grad.detach().double().square().sum() for p in params]).sum().sqrt()
    audit.update(gradient_norm_before_clip=float(before), gradient_norm_after_clip=float(after),
                 kl_unweighted=float(terms["kl_unweighted"].detach()))
    check_numerics(audit)
    backend.storage.validate_snapshot_stats(backend.last_storage_stats)
    engine.optimizer.step()
    engine.scheduler.step()
    engine.optimizer.zero_grad(set_to_none=True)
    del current, sampler, reference, terms
    if engine.scheduler.last_epoch != 1:
        raise RuntimeError("One shadow update required")
    # Separate memory test: no claim of an on-policy 1536-token response.
    prepared = backend.prepare(public)
    original_tokens = rows[0]["tokens"]
    long_tokens = (original_tokens * (1 + 1536 // len(original_tokens)))[:1536]
    hook = backend.storage.GPUSavedTensors((*engine.model.parameters(), *engine.model.buffers()), row_id="capacity-only")
    with hook.context():
        long_forward = backend._forward(prepared, long_tokens, purpose="training_policy", grad=True)
    if len(long_forward) != 1536 or not torch.isfinite(long_forward).all():
        raise RuntimeError("Invalid full-length FP32 forward")
    long_forward.mean().backward()
    backend.storage.validate_snapshot_stats(hook.stats)
    engine.optimizer.zero_grad(set_to_none=True)
    del long_forward
    restored = torch.load(state_path, weights_only=True, map_location="cpu")
    engine.load_state(restored)
    actual = engine.snapshot()
    keys = ("policy_sha256", "reference_sha256", "rng_sha256", "optimizer_sha256", "scheduler_sha256")
    if any(restored[k] != actual[k] for k in keys):
        raise RuntimeError("Shadow state restore failed")
    alternatives = ['"bar":"navy"}', '"bar":"teal"}']
    probe = backend.candidates(public, alternatives)
    if backend.candidates(public, alternatives) != probe:
        raise RuntimeError("Candidate teacher forcing changed across repetitions")
    report = dict(status="PASS", scope="independent_technical_fork", parent=parent, gpu=backend.hardware,
                  full_length_capacity_tokens=len(long_tokens), originals=[len(r["tokens"]) for r in rows],
                  sample_teacher_max=audit["sampler_train_max_absolute_difference"],
                  sample_teacher_mean=audit["sampler_train_mean_absolute_difference"],
                  slurm_job=os.getenv('SLURM_JOB_ID'), qos=os.getenv('SLURM_JOB_QOS'),
                  visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                  device_uuids=[str(torch.cuda.get_device_properties(i).uuid) for i in range(2)],
                  bindings_sha256=hashlib.sha256(Path(bindings).read_bytes()).hexdigest(),
                  engine_sha256=hashlib.sha256(Path(__file__).with_name('training_backend.py').read_bytes()).hexdigest(),
                  checked_row_count=1, shadow_updates=1, restored={k: actual[k] for k in keys},
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  backend_sha256=hashlib.sha256(Path(__file__).with_name("backend.py").read_bytes()).hexdigest(),
                  candidate_logprobs=[r["logprob"] for r in probe], accounting=backend.accounting)
    temporary = output / "PASS.json.partial"
    temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    temporary.replace(output / "PASS.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("bundle", "bindings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--parent", choices=["b0", "b1"], default="b0")
    print(json.dumps(canary(**vars(parser.parse_args())), allow_nan=False))

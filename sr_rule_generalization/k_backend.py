"""One immutable Qwen IT pilot. The only entry point stops after 128 or 320 answers."""

from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from sr_rule_feedback.common import read, require, save, sha

REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BINDING = "bcff61fff69bf04ee41c704d38c3eab8b76f8a2fa8da0465b1ce6e174db17298"
TOOL = "e59059fab259558f979eb0d191ba41580762f35f5aef58305a42d536d4881776"
ROOT_IDS = "f30a0354cfdf49d13b53d4f5686b32cb3e0eb5f1d516a6f02471d160b50a5089"
CAP = 32


def freeze(path, data):
    save(path, data, immutable=True)


def rows_atomic(path, rows):
    """A complete JSONL only. Never replace a committed stage."""
    body = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
    )
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    try:
        os.link(tmp, path)
    except FileExistsError:
        require(path.read_text() == body, "Response ledger mismatch")
    finally:
        tmp.unlink()


def unpad(seq, eos, pad):
    """Keep the first authentic EOS even when it shares its ID with padding."""
    n = next((j + 1 for j, x in enumerate(seq) if x in eos), None)
    if n is None:
        require(len(seq) == CAP, "Missing native EOS before length cap")
        return seq, True
    require(1 <= n <= CAP and all(x == pad for x in seq[n:]), "Unexpected non-padding")
    return seq[:n], False


def compare(sampler, teacher):
    require(
        len(sampler) == len(teacher) > 0 and all(map(math.isfinite, sampler + teacher)),
        "Logprob trajectory",
    )
    delta = torch.tensor(teacher, dtype=torch.float32) - torch.tensor(sampler, dtype=torch.float32)
    return dict(
        tokens=delta.numel(),
        mean_abs=delta.abs().mean().item(),
        max_abs=delta.abs().max().item(),
        p99_abs=delta.abs().quantile(0.99).item(),
        max_index=int(delta.abs().argmax()),
        tis_truncated_fraction=(delta > math.log(2)).float().mean().item(),
    )


def gate(stats):
    require(
        stats["mean_abs"] <= 0.01
        and stats["max_abs"] <= 5
        and stats["tis_truncated_fraction"] <= 0.01,
        "Sampler and teacher diverged. Inspect preserved receipt before continuing",
    )


def render(tokenizer, prompt):
    """The closed empty thinking block is emitted by the snapshot's own template."""
    require(isinstance(prompt, str) and prompt and "<|" not in prompt, "Invalid public prompt")
    text = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    require(
        text
        == "<|im_start|>user\n"
        + prompt
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "Unexpected chat template",
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    require(tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text, "Token round trip")
    return ids


def no_vision(*_):
    raise RuntimeError("K is strictly text only")


class Sampler:
    def __init__(self, root, store, tool, job, base):
        import transformers
        from mm_core.vl_runtime import linear_kernel_identity
        from mm_dev.runtime import configure_audited_backend
        from sr_f6 import runtime
        from transformers import AutoTokenizer, GenerationConfig, Qwen3_5ForConditionalGeneration

        t = time.monotonic()
        binding = root.parent / "sr_rule_feedback_20261215/run/resolved_bindings.json"
        require(sha(binding) == BINDING, "Historical Qwen binding changed")
        b = read(binding)
        model_path = Path(b["base_model"])
        require(
            model_path.name == REV
            and {f.name: sha(f) for f in model_path.iterdir()} == b["base_files"],
            "Changed Qwen snapshot",
        )
        checked = time.monotonic()
        numerical = configure_audited_backend()
        self.seed = runtime.seed_all
        self.seed(2026120711)
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
            device_map={"": "cuda:0"},
            output_loading_info=True,
        )
        print("Qwen loading", str(info)[:500], flush=True)
        require(
            not any(
                info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ),
            "Weight mismatch",
        )
        self.model.requires_grad_(False).eval()
        require(
            self.model.config.text_config._attn_implementation == "eager"
            and all(
                p.dtype == torch.float32 and p.is_cuda and not p.requires_grad
                for p in self.model.parameters()
            ),
            "Non-FP32 or trainable Qwen state",
        )
        self.model.model.visual.register_forward_pre_hook(no_vision)
        self.pad = self.tok.pad_token_id
        eos = self.model.generation_config.eos_token_id
        self.eos = sorted({*(eos if isinstance(eos, list) else [eos]), self.tok.eos_token_id})
        require(
            self.eos == [248044, 248046] and self.pad == 248044,
            "Qwen native special tokens changed",
        )
        self.config = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=CAP,
            min_new_tokens=None,
            min_length=0,
            use_cache=True,
            return_dict_in_generate=True,
            output_logits=True,
            output_scores=True,
            pad_token_id=self.pad,
            eos_token_id=self.eos,
            bos_token_id=self.tok.bos_token_id,
        )
        get_processors = self.model._get_logits_processor

        def inspect_processors(*args, **kwargs):
            found = get_processors(*args, **kwargs)
            self.processors = [type(x).__name__ for x in found]
            require(not self.processors, f"Logits transforms {self.processors}")
            return found

        self.model._get_logits_processor = inspect_processors
        protocol = dict(
            model=tool.T0,
            revision=REV,
            files=b["base_files"],
            native_binding=BINDING,
            numerical=numerical,
            dtype="float32",
            attention="eager",
            template="native user only, enable_thinking=False",
            kernels=linear_kernel_identity(self.model, expected_linear_count=24),
            device=torch.cuda.get_device_name(),
            config=self.config.to_dict(),
            eos_model=eos,
            eos_tokenizer=self.tok.eos_token_id,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            tool=TOOL,
            backend=sha(Path(__file__)),
            runtime=sha(runtime.__file__),
            base_manifest=sha(base / "manifest.json"),
            optimizer_steps=0,
        )
        freeze(store / "protocol.json", protocol)
        self.protocol = tool.h(protocol)
        torch.cuda.synchronize()
        freeze(
            store / f"load_{job}.json",
            dict(
                hash_seconds=checked - t,
                load_seconds=time.monotonic() - checked,
                peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                job=job,
                protocol=self.protocol,
            ),
        )

    @torch.no_grad()
    def sample(self, ids, n, rng):
        require(n in (1, 8) and type(rng) is int and 0 <= rng < 2**63, "Invalid group stream")
        x = torch.tensor([ids], device="cuda", dtype=torch.long).repeat(n, 1)
        self.model.model.rope_deltas = None
        self.processors = None
        self.seed(rng)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        result = self.model.generate(
            input_ids=x, attention_mask=torch.ones_like(x), generation_config=self.config
        )
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        require(
            self.processors == [] and torch.equal(result.sequences[:, : len(ids)], x),
            "Prompt or sampling changed",
        )
        seq = result.sequences[:, len(ids) :]
        require(
            len(result.logits) == len(result.scores) == seq.shape[1] <= CAP,
            "Missing generation logits",
        )
        lp = []
        for j, (raw, processed) in enumerate(zip(result.logits, result.scores, strict=True)):
            require(torch.equal(raw, processed), "Sampling filter altered logits")
            lp.append(raw.float().log_softmax(-1).gather(1, seq[:, j : j + 1]))
        probs = torch.cat(lp, dim=1).tolist()
        rows = []
        for i, values in enumerate(seq.tolist()):
            tokens, truncated = unpad(values, self.eos, self.pad)

            def decode(xs):
                return self.tok.decode(
                    xs, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )

            rows.append(
                dict(
                    draw=i,
                    truncated=truncated,
                    finish_reason="length" if truncated else "eos",
                    text=decode(tokens if truncated else tokens[:-1]),
                    raw_with_specials=decode(tokens),
                    tokens=tokens,
                    completion_token_count=len(tokens),
                    backend_padding=len(values) - len(tokens),
                    sampler_logprobs=probs[i][: len(tokens)],
                )
            )
        return dict(
            rows=rows,
            generate_seconds=seconds,
            processors=self.processors,
            raw_scores_equal=True,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        )

    @torch.no_grad()
    def replay(self, ids, rows):
        """Replay exactly the sampled completion, with real EOS and no prompt loss."""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        teacher = []
        sampler = []
        for row in rows:
            targets = row["tokens"]
            x = torch.tensor([ids + targets[:-1]], device="cuda", dtype=torch.long)
            self.model.model.rope_deltas = None
            logits = self.model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=len(targets),
                return_dict=True,
            ).logits
            require(
                logits.shape[:2] == (1, len(targets)) and logits.dtype == torch.float32,
                "Teacher shape/dtype",
            )
            teacher.extend(
                logits[0]
                .log_softmax(-1)
                .gather(1, x.new_tensor(targets)[:, None])
                .flatten()
                .tolist()
            )
            sampler.extend(row["sampler_logprobs"])
        torch.cuda.synchronize()
        return dict(
            teacher_logprobs=teacher,
            stats=compare(sampler, teacher),
            replay_seconds=time.monotonic() - start,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        )


def execute(tool, sampler, store, job, stage, requests, target):
    n, count = {"pilotCB": (8, 16), "pilotPair": (1, 64), "pilot": (8, 16)}[stage]
    require(
        len(requests) == count and len({x["key"] for x in requests}) == count, "Wrong K panel size"
    )
    rows = []
    hits = 0
    for q in requests:
        key = q["key"]
        require(
            set(q) == {"key", "n", "rng", "prompt"}
            and q["n"] == n
            and q["rng"] == tool.stream(key)
            and key.startswith(stage + ".")
            and "/" not in key,
            "Bad frozen K job",
        )
        ids = render(sampler.tok, q["prompt"])
        fingerprint = dict(
            request_sha256=tool.h(q),
            protocol_sha256=sampler.protocol,
            input_ids=ids,
            key=key,
            rng=q["rng"],
            n=n,
        )
        path = store / "traces" / (key + ".json")
        replay = store / "replay" / (key + ".json")
        if path.exists():
            hits += 1
        else:
            print("Sampling", key, n, flush=True)
            data = sampler.sample(ids, n, int(q["rng"]))
            freeze(path, dict(fingerprint=fingerprint, job=job, payload=data, sha256=tool.h(data)))
        trace = read(path)
        raw = trace["payload"]
        require(
            trace["fingerprint"] == fingerprint
            and trace["sha256"] == tool.h(raw)
            and len(raw["rows"]) == n
            and raw["processors"] == []
            and raw["raw_scores_equal"],
            "Stale trace",
        )
        if not replay.exists():
            evidence = sampler.replay(ids, raw["rows"])
            freeze(replay, dict(trace_sha256=sha(path), job=job, **evidence))
        proof = read(replay)
        lp = [p for r in raw["rows"] for p in r["sampler_logprobs"]]
        require(
            proof["trace_sha256"] == sha(path)
            and compare(lp, proof["teacher_logprobs"]) == proof["stats"],
            "Replay mismatch",
        )
        gate(proof["stats"])
        for j, row in enumerate(raw["rows"]):
            require(
                row["draw"] == j and 1 <= len(row["tokens"]) == len(row["sampler_logprobs"]) <= CAP,
                "Invalid K draw",
            )
            rows.append(
                dict(
                    **row,
                    key=key,
                    status="COMPLETE",
                    request_sha256=fingerprint["request_sha256"],
                    protocol_sha256=sampler.protocol,
                    rng=q["rng"],
                    trace_sha256=proof["trace_sha256"],
                    replay_sha256=sha(replay),
                    job=trace["job"],
                    group_seconds=raw["generate_seconds"],
                )
            )
        print("Verified", key, proof["stats"], flush=True)
    rows_atomic(target, rows)
    tool.checked(target, requests)
    freeze(
        store / (stage + ".json"),
        dict(
            requests=tool.h(requests),
            responses=sha(target),
            count=len(rows),
            tokens=sum(r["completion_token_count"] for r in rows),
            protocol=sampler.protocol,
        ),
    )
    print(stage, "complete", len(rows), "cached requests", hits, flush=True)


def run(root, store, job):
    out = root / "out"
    base = out / "k_r1"
    toolpath = root / "kit/k_v2/knowledge.py"
    require(sha(toolpath) == TOOL, "Changed pilot tool")
    sys.path.insert(0, str(toolpath.parent))
    import knowledge as tool

    manifest = tool.verify(base, "prepare")
    roots = list(tool.read(base / "pilot_private.jsonl"))
    cb = list(tool.read(base / "pilot_cb.jsonl"))
    require(
        manifest.get("pilot_only")
        and manifest["start"] == "Qwen/Qwen3.5-9B"
        and tool.h([r["id"] for r in roots]) == ROOT_IDS
        and cb == [tool.job(r, "pilotCB", n=8) for r in roots],
        "Requires the revised blind 16-root panel",
    )
    for sub in ("traces", "replay"):
        (store / sub).mkdir(exist_ok=True)
    sampler = Sampler(root, store, tool, job, base)
    cbfile = out / "k_cb.jsonl"
    execute(tool, sampler, store, job, "pilotCB", cb, cbfile)
    scored = tool.screen(roots, "pilotCB", cbfile)
    known = [r for r in scored if r["cb8"] >= 6]
    freeze(
        out / "k_funnel.json",
        dict(
            base=sha(base / "manifest.json"),
            responses=sha(cbfile),
            counts=manifest["counts"],
            cb8={r["id"]: r["cb8"] for r in scored},
            known=len(known),
            strict8=sum(r["cb8"] == 8 for r in scored),
            chosen=[r["id"] for r in known[:4]],
            bad_cb=sum(x["truncated"] or not tool.norm(x["text"]) for x in tool.read(cbfile)),
            stop=len(known) < 4,
            updates=0,
        ),
    )
    print("CB8 known", len(known), flush=True)
    if len(known) < 4:
        print("HOLD insufficient eligible roots, stopping K", flush=True)
        return
    plan = out / "k_pilot"
    if not plan.exists():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            tmp_plan = Path(tmp) / "pilot"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(toolpath),
                    "pilot",
                    "--root",
                    str(base),
                    "--cb",
                    str(cbfile),
                    "--out",
                    str(tmp_plan),
                ],
                check=True,
            )
            tmp_plan.rename(plan)
    info = tool.verify(plan, "pilot")
    pairs = list(tool.read(plan / "pairs.jsonl"))
    groups = list(tool.read(plan / "requests.jsonl"))
    expected, private = tool.train(known[:4], "pilot")
    require(
        info["pool"] == sha(base / "manifest.json")
        and info["screen_sha256"] == sha(cbfile)
        and list(tool.read(plan / "pilot_private.jsonl")) == scored
        and pairs == tool.pairs(scored)
        and groups == expected
        and list(tool.read(plan / "index_private.jsonl")) == private
        and len({j["rng"] for j in cb + pairs + groups}) == 96,
        "K pilot plan mismatch",
    )
    execute(tool, sampler, store, job, "pilotPair", pairs, out / "k_pairs.jsonl")
    execute(tool, sampler, store, job, "pilot", groups, out / "k_groups.jsonl")
    print("K COMPLETE 320 answers, 0 updates", flush=True)


def main():
    root = Path.cwd()
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdecimal() and torch.cuda.device_count() == 1, "Requires single GPU job")
    store = root / "out/k_run"
    store.mkdir(exist_ok=True)
    with (store / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, store, job)


if __name__ == "__main__":
    main()

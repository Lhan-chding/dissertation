"""Read-only historical bindings, real Gemma processor and native reward checks."""

import hashlib
import json
from pathlib import Path

import torch
from locked import BASE, DATA, pilot, read
from PIL import Image
from sr_f6 import runtime
from transformers import AutoProcessor

from sr_rule_feedback.common import OLD, ROOT, RUN, TASKS, require, save, sha
from sr_rule_feedback.inputs import training_groups
from sr_rule_gemma_pilot import oracle
from sr_rule_mechanism.runtime.backend import native_source

ROOT_DIR = BASE.parent
SNAP = ROOT_DIR / "snapshot"
REV = "4adf15748de9e1a0097b6274cee9c15836c41c37"


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def encode(proc, public):
    require(
        set(public) == {"prompt", "assistant_prefill", "image"}
        and public["assistant_prefill"] == "{",
        "Public boundary",
    )
    path = Path(public["image"])
    require(path.parent == DATA / "img" and sha(path) == path.stem, "Bad image")
    with Image.open(path) as img:
        pixels = img.convert("RGB")
    messages = [
        dict(
            role="user",
            content=[dict(type="image", image=pixels), dict(type="text", text=public["prompt"])],
        ),
        dict(role="assistant", content=[dict(type="text", text="{")]),
    ]
    inputs = dict(
        proc.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            continue_final_message=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    )
    require(
        set(inputs)
        == {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_position_ids",
            "mm_token_type_ids",
        },
        "Unexpected inputs",
    )
    ids = inputs["input_ids"][0].tolist()
    text = proc.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    count = text.count("<|image|>")
    require(
        ids.count(proc.tokenizer.bos_token_id) == 1
        and text.startswith("<bos><|turn>user\n<|image>")
        and text.endswith("<turn|>\n<|turn>model\n{")
        and text.count("<|turn>model") == 1
        and "<|think|>" not in text
        and "<|channel>" not in text
        and public["prompt"] in text
        and count > 0
        and count == int((inputs["mm_token_type_ids"] != 0).sum())
        and bool(inputs["attention_mask"].all())
        and inputs["pixel_values"].dtype == torch.float32
        and torch.isfinite(inputs["pixel_values"]).all().item()
        and inputs["image_position_ids"].shape[:2] == inputs["pixel_values"].shape[:2],
        "Gemma prefix/image mismatch",
    )
    return inputs, dict(
        head=text[:92],
        tail=text[-100:],
        size=pixels.size,
        image_token_count=count,
        prompt_len=len(ids),
        input_tensor_hash=tensor_hash(inputs),
        shapes={k: list(v.shape) for k, v in inputs.items()},
        prefix_once=True,
    )


def tensor_hash(inputs):
    return digest(
        {
            k: [
                list(v.shape),
                str(v.dtype),
                hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest(),
            ]
            for k, v in inputs.items()
        }
    )


def historical(rows):
    old = json.loads((BASE / "checks/OLD_DESIGN_READ_ONLY.json").read_text())
    require(Path(old["run"]) == RUN and Path(old["old"]) == OLD, "Wrong cluster")
    native = native_source(old["bundle"])
    require(Path(runtime.__file__).resolve() == native / "sr_f6/runtime.py", "Wrong kernel")
    hashes = {k: sha(ROOT / "sr_rule_feedback" / (k + ".py")) for k in old["code"]}
    changed = [k for k in hashes if hashes[k] != old["code"][k]]
    require(
        not set(changed) & {"train", "evaluate", "inputs", "panels", "common"},
        "Production code changed",
    )
    panels = {}
    for task, name in TASKS.items():
        for i, d in enumerate(read(RUN / f"panels/{task}_DEV.jsonl")):
            panels[f"{task}.DEV.{i:04}"] = (d["materialized"], list(map(str, d["seeds"])))
        folder = OLD / f"paths/{name}/b0/r1/M50/step-001"
        require(
            sha(folder / "CASES.jsonl")
            == json.loads((folder / "COMMIT.json").read_text())["artifact_sha256"]["CASES.jsonl"],
            "Legacy commit",
        )
        for d in read(folder / "CASES.jsonl"):
            panels[f"{task}.M50.01.{d['slot']:02}"] = (d, list(map(str, d["draw_seeds"])))
    for d in training_groups("A_b0_P_ON", 1):
        panels[f"A.P_ON.01.{d['slot']:02}"] = (d, list(map(str, d["draw_seeds"])))
    for r in rows:
        k = r["key"]
        d, seeds = panels[k]
        require(
            all(
                r[q] == d[q]
                for q in ("case_id", "private_case", "prompt", "assistant_prefill", "image_sha256")
            )
            and r["old_input_id"] == d["input_id"]
            and seeds == r.get("seeds", r.get("draw_seeds"))
            and ("group_seed" not in r or str(d["group_seed"]) == r["group_seed"]),
            f"Legacy mismatch {k}",
        )
    return dict(count=len(rows), hashes=hashes, changed=changed, native=str(native))


def main():
    rows, jobs = pilot()
    proof = historical(rows)
    print(proof)
    pairs = list(read(DATA / "B_scorer_check.jsonl"))
    reg = oracle.regression(pairs)
    print("before template", reg["passed"])
    proc = AutoProcessor.from_pretrained(SNAP, local_files_only=True)
    inputs = {}
    for job in jobs:
        _, inputs[job["key"]] = encode(
            proc, {k: job[k] for k in ("prompt", "image", "assistant_prefill")}
        )
    require(oracle.regression(pairs) == reg, "Scorer drift")
    print("after template", reg["passed"], "encoded", len(inputs))
    save(
        ROOT_DIR / "logs/preflight.json",
        dict(history=proof, regression=reg, inputs=inputs),
        immutable=True,
    )


if __name__ == "__main__":
    main()

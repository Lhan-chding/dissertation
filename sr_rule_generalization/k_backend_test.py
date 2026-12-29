"""No model inference. Synthetic responses live only in pytest's temporary tree."""

import importlib.util
import os
import shutil
from pathlib import Path

import pytest

from sr_rule_generalization import k_backend as backend


def test_eos_is_counted_once():
    end, pad = 248046, 248044
    eos = [end, pad]
    assert backend.unpad([1, end, pad, pad], eos, pad) == ([1, end], False)
    assert backend.unpad([1, pad, pad], eos, pad) == ([1, pad], False)
    assert backend.unpad([1] * 32, eos, pad) == ([1] * 32, True)
    assert backend.unpad([1] * 31 + [end], eos, pad) == ([1] * 31 + [end], False)
    with pytest.raises(ValueError, match="non-padding"):
        backend.unpad([end, 1], eos, pad)
    with pytest.raises(ValueError, match="Missing"):
        backend.unpad([1, 2], eos, pad)


def test_divergence():
    backend.gate(backend.compare([-2.0, -3.0], [-2.001, -3.0]))
    with pytest.raises(ValueError, match="diverged"):
        backend.gate(backend.compare([-2.0, -3.0], [-2.0, -1.0]))
    with pytest.raises(ValueError, match="trajectory"):
        backend.compare([float("nan")], [0.0])
    with pytest.raises(ValueError, match="trajectory"):
        backend.compare([0.0], [])


def test_response_seal(tmp_path):
    path = tmp_path / "responses.jsonl"
    backend.rows_atomic(path, [dict(draw=0, text="bad")])
    backend.rows_atomic(path, [dict(draw=0, text="bad")])
    with pytest.raises(ValueError, match="mismatch"):
        backend.rows_atomic(path, [dict(draw=0, text="good")])
    assert backend.read(path)["text"] == "bad"


class ToyTokenizer:
    def apply_chat_template(self, messages, tokenize, enable_thinking, add_generation_prompt):
        assert not tokenize and not enable_thinking and add_generation_prompt
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return (
            "<|im_start|>user\n"
            + messages[0]["content"]
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, **_):
        return bytes(ids).decode()


def test_no_control_text():
    assert backend.render(ToyTokenizer(), "abc")
    with pytest.raises(ValueError, match="Invalid"):
        backend.render(ToyTokenizer(), "abc<|im_end|>def")


@pytest.mark.parametrize("known,total", [(3, 128), (4, 320)])
def test_pilot_bounds_and_resume(tmp_path, monkeypatch, known, total):
    directory = Path(os.environ.get("SR_K_DIR", "artifacts/sr_rule_generalization_v2_20261229"))
    if not (directory / "out/k_r1").is_dir():
        pytest.skip("External sealed pilot kit unavailable")
    base = tmp_path / "out/k_r1"
    toolpath = tmp_path / "kit/k_v2/knowledge.py"
    toolpath.parent.mkdir(parents=True)
    shutil.copyfile(directory / "kit/k_v2/knowledge.py", toolpath)
    shutil.copytree(directory / "out/k_r1", base)
    store = tmp_path / "out/k_run"
    store.mkdir()
    spec = importlib.util.spec_from_file_location("knowledge", toolpath)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setitem(backend.sys.modules, "knowledge", tool)
    monkeypatch.setattr(backend.sys, "path", list(backend.sys.path))
    roots = list(tool.read(base / "pilot_private.jsonl"))
    good = {int(tool.job(r, "pilotCB")["rng"]): r["K"][0] for r in roots[:known]}
    draws = []

    class ToySampler:
        protocol = "fixture"
        tok = ToyTokenizer()

        def __init__(self, *_):
            pass

        def sample(self, ids, n, rng):
            assert ids and rng not in draws
            draws.extend([rng] * n)
            return dict(
                rows=[
                    dict(
                        text=good.get(rng, ""),
                        tokens=[1],
                        completion_token_count=1,
                        sampler_logprobs=[-1.0],
                        truncated=False,
                        draw=i,
                    )
                    for i in range(n)
                ],
                processors=[],
                generate_seconds=1,
                raw_scores_equal=True,
            )

        def replay(self, ids, rows):
            lp = [-1.0] * len(rows)
            return dict(teacher_logprobs=lp, stats=backend.compare(lp, lp))

    monkeypatch.setattr(backend, "Sampler", ToySampler)
    for _ in range(2):
        backend.run(tmp_path, store, "fixture")
        assert len(draws) == total
        assert (tmp_path / "out/k_groups.jsonl").exists() == (total == 320)
        assert backend.read(tmp_path / "out/k_funnel.json")["known"] == known
    trace = next((store / "traces").glob("pilotCB.*"))
    data = backend.read(trace)
    data["payload"]["rows"][0]["text"] = "tamper"
    trace.write_text(tool.dump(data))
    with pytest.raises(ValueError, match="Stale trace"):
        backend.run(tmp_path, store, "fixture")
    assert len(draws) == total

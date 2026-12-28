"""Cluster CPU contracts. No pretrained model inference and no generation."""

import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("SR_GEMMA_KIT"), reason="Cluster kit required")


def test_decoder_and_seed_scope():
    import torch
    from transformers import AutoConfig

    from sr_rule_gemma_pilot import backend as b

    with torch.device("meta"):
        base = b.Gemma4ForConditionalGeneration(AutoConfig.from_pretrained(b.SNAP))
        names = b.projections(base)
        assert len(names) == 205
        assert sum(x.endswith("k_proj") for x in names) == 15
        assert all(x.startswith("model.language_model.layers.") for x in names)
    with pytest.raises(ValueError, match="Outside pilot"):
        b.open_g0(out=b.ROOT_DIR / "pilot", model=b.MODEL, seed=0)


def test_public_prefix_and_tensor_identity():
    from sr_rule_gemma_pilot import backend as b

    job = b.pilot()[1][0]
    proc = b.AutoProcessor.from_pretrained(b.SNAP)
    public = {k: job[k] for k in ("image", "prompt", "assistant_prefill")}
    inputs, routing = b.encode(proc, public)
    assert routing["tail"].endswith("<|turn>model\n{")
    assert routing["input_tensor_hash"] == b.tensor_hash(inputs)
    assert routing["image_token_count"] > 0
    inputs["pixel_values"][0, 0, 0] += 1
    assert routing["input_tensor_hash"] != b.tensor_hash(inputs)
    for extra in ({"gold": None}, {"assistant_prefill": "{{"}, {"key": "k"}):
        with pytest.raises(ValueError, match="Public boundary"):
            b.encode(proc, {**public, **extra})


def test_native_replay_boundaries():
    from sr_rule_gemma_pilot import backend as b

    helpers = b.prefix_helpers(
        "{", b.runtime.decode_generated, b.runtime.BatchedProtocolStop, b.balanced_cut
    )
    decode = helpers["decoded_protocol"]
    text = '"work":"}\\\\","answer":1}'
    assert decode(text, "structured")["full_text"] == "{" + text
    assert decode(text + "X", "structured")["format_protocol_error"] == "trailing_after_close"
    assert decode(text[:-1], "structured")["format_protocol_error"] == "unbalanced"

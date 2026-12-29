"""Stop both config probes before any model forward, using a meta-only model."""

import contextlib
import json

import torch
from transformers import AutoConfig, GenerationConfig

from sr_rule_gemma_pilot import backend as b


class ConfigRead(Exception):
    pass


def check():
    with torch.device("meta"):
        model = b.Gemma4ForConditionalGeneration(AutoConfig.from_pretrained(b.SNAP))
    inp, _ = b.encode(
        b.AutoProcessor.from_pretrained(b.SNAP),
        {k: v for k, v in b.pilot()[1][0].items() if k in ("image", "prompt", "assistant_prefill")},
    )
    cfg = GenerationConfig.from_pretrained(b.SNAP)
    for k, v in b.runtime.generation_recipe().items():
        setattr(cfg, k, v)
    original = model._get_logits_processor
    seen = []

    def identify(*args, **kw):
        items = original(*args, **kw)
        seen.append([type(x).__name__ for x in items])
        raise ConfigRead

    model._get_logits_processor = identify
    for minimum in (0, None):
        cfg.min_new_tokens = minimum
        with contextlib.suppress(ConfigRead):
            model.generate(**inp, generation_config=cfg)
    print(json.dumps(dict(before=seen[0], after=seen[1], forwards=0)))
    b.require(seen == [["MinLengthLogitsProcessor"], []], "Incompatible sampler")


if __name__ == "__main__":
    check()

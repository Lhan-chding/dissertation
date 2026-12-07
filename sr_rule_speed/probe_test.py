"""Small regression for mixed tokenizer boundaries and branching a mutable cache."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from .probe import cached_candidates


class MutableCache:
    def __init__(self, tokens):
        self.tokens = list(tokens)

    def get_seq_length(self):
        return len(self.tokens)


class FixtureModel:
    training = False

    def __init__(self, runtime):
        self.runtime = runtime
        self.model = SimpleNamespace(get_rope_index=self.positions)

    @staticmethod
    def positions(input_ids, **_):
        return torch.arange(input_ids.shape[-1]).reshape(1,1,-1).expand(3,1,-1), None

    def __call__(self, *, input_ids, past_key_values=None, logits_to_keep, **_):
        cache = MutableCache([]) if past_key_values is None else past_key_values
        if past_key_values is None:
            self.runtime.image_calls += 1
        scores = []
        for token in input_ids[0].tolist():
            cache.tokens.append(token)
            scores.append(torch.arange(8).float() * (sum(cache.tokens) / 10))
        return SimpleNamespace(past_key_values=cache, logits=torch.stack(scores)[None,-logits_to_keep:])


class FixtureProcessor:
    spellings = {'{"A"':[5,3], '{"B"':[2,3,4]}
    tokenizer = SimpleNamespace(decode=lambda ids,**_: next(
        s for s, tokens in FixtureProcessor.spellings.items() if ids == tokens))

    def __call__(self, text, **_):
        return {"input_ids":torch.tensor([[1, *self.spellings[text[0]]]])}


class TestProbe(unittest.TestCase):
    def test_branch_state_and_common_merged_boundary(self):
        rt = SimpleNamespace(torch=torch, image_calls=0, processor=FixtureProcessor(),
                             reserve=lambda *a,**k: None, _processor_arguments=lambda *a: {})
        model = FixtureModel(rt)
        prepared = dict(routing={"base_prompt_token_count":1}, chat_text="{",
                        inputs=dict(input_ids=torch.tensor([[1,2]]), attention_mask=torch.ones(1,2),
                                    mm_token_type_ids=torch.zeros(1,2),image_grid_thw=torch.tensor([[1,1,1]])))
        backend = SimpleNamespace(runtime=rt,model=model,prepare=lambda _: prepared)
        public = dict(root=str(Path.cwd()),prompt="test",assistant_prefill="{",image_file=None,image_sha256=None)
        texts = ['"A"','"B"','"A"']
        records = cached_candidates(backend,public,texts)
        self.assertEqual(rt.image_calls,1)
        self.assertIsNot(records[0],records[2])
        for row, text in zip(records,texts,strict=True):
            target = FixtureProcessor.spellings["{"+text]
            full = model(input_ids=torch.tensor([[1,*target[:-1]]]),logits_to_keep=len(target))
            oracle = full.logits[0].log_softmax(-1).gather(1,torch.tensor(target)[:,None]).squeeze(1)
            self.assertEqual(row["context_token_ids"],[1])
            self.assertEqual(row["tokens"],target)
            self.assertEqual(row["token_logprobs"],oracle.tolist())


if __name__ == "__main__":
    unittest.main()

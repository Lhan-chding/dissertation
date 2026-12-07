"""Score finite alternatives from one multimodal Qwen3.5 prefix per family."""
import copy
import hashlib
import math
from pathlib import Path

from sr_rule_mechanism.runtime.backend import Backend, _public

BASELINE = Backend.candidates


def _encode(backend, public, texts):
    # Keep the complete multimodal processor call and boundary definition of
    # Backend.candidates. Text-only tokenization can merge across the boundary.
    prepared = backend.prepare(public)
    proc = backend.runtime.processor
    context = prepared["inputs"]["input_ids"][0].tolist()
    base = prepared["routing"]["base_prompt_token_count"]
    safe, root, prefix = _public(public)
    args = backend.runtime._processor_arguments(safe, root, prepared["chat_text"])
    boundary = len(context)
    unique = {}
    for text in dict.fromkeys(texts):
        full = proc(**dict(args, text=[prepared["chat_text"] + text]))["input_ids"][0].tolist()
        end = min(boundary, len(full))
        if full[:base] != context[:base]:
            raise ValueError("Candidate changed the multimodal chat context")
        boundary = next((i for i in range(base, end) if full[i] != context[i]), end)
        decoded = proc.tokenizer.decode(full[base:], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
        if decoded != prefix + text:
            raise ValueError("Merged candidate decoding differs")
        unique[text] = full
    targets = {text: full[boundary:] for text, full in unique.items()}
    if any(not 1 <= len(ids) <= 1536 for ids in targets.values()):
        raise ValueError("Candidate completion length out of bounds")
    return prepared, context[:boundary], targets


def cached_candidates(backend, public, texts):
    texts = list(texts)
    if not texts:
        return []
    rt = backend.runtime
    torch = rt.torch
    prepared, context, targets = _encode(backend, public, texts)
    seq = len(context)
    model = backend.model
    if model.training:
        raise ValueError("Candidate scoring requires model.eval()")
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    native = core.model
    inputs = dict(prepared["inputs"])
    inputs.pop("token_type_ids", None)
    for key in ("input_ids", "mm_token_type_ids", "attention_mask"):
        inputs[key] = inputs[key][:, :seq]
    # Get native visual and text positions once. Every subsequent token is
    # unambiguously text and increments each of the three position axes.
    native.rope_deltas = None
    positions, _ = native.get_rope_index(input_ids=inputs["input_ids"],
                                         image_grid_thw=inputs.get("image_grid_thw"),
                                         mm_token_type_ids=inputs["mm_token_type_ids"],
                                         attention_mask=inputs["attention_mask"])
    # The last prefix token can itself be adjacent to an image in general.
    # The campaign uses a same-message textual JSON prefill after the image.
    if inputs["mm_token_type_ids"][0,-1].item() or not torch.equal(positions[:,0,-1], positions[0,0,-1].expand(3)):
        raise ValueError("Candidate prefix must end in ordinary text")
    scored = {}
    before = rt.image_calls
    with torch.no_grad():
        rt.reserve("extra_forward_sequences", 1, purpose="finite_candidate_shared_prefix")
        output = model(**inputs, position_ids=positions, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        if cache is None or cache.get_seq_length() != seq:
            raise ValueError("Missing complete Qwen3.5 prefix cache")
        first = output.logits[0,-1].float().log_softmax(-1)
        del output
        if inputs.get("image_grid_thw") is not None and rt.image_calls != before + 1:
            raise ValueError("Expected exactly one visual encoder call for the family")
        for text, tokens in targets.items():
            ids = inputs["input_ids"].new_tensor([tokens])
            logp = first[ids[0,0]].reshape(1)
            count = len(tokens) - 1
            if count:
                # Cache layers own mutable conv, recurrent, and attention state.
                # Each suffix must see the identical prefix even if a candidate
                # has the same first tokens as another or occurs more than once.
                fork = copy.deepcopy(cache)
                pos = positions[:,:,-1:] + torch.arange(1,count+1,device=ids.device)
                mask = torch.cat((inputs["attention_mask"],torch.ones_like(ids[:,:count])),dim=-1)
                rt.reserve("extra_forward_sequences", 1, purpose="finite_candidate_suffix")
                suffix = model(input_ids=ids[:,:count], mm_token_type_ids=torch.zeros_like(ids[:,:count]),
                               attention_mask=mask, position_ids=pos, past_key_values=fork,
                               use_cache=True, logits_to_keep=count)
                vals = suffix.logits[0].float().log_softmax(-1).gather(-1,ids[0,1:,None]).squeeze(-1)
                logp = torch.cat((logp,vals))
                del fork, suffix
            values = logp.tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError("Nonfinite candidate score")
            scored[text] = dict(logprob=math.fsum(values), token_count=len(tokens), tokens=tokens,
                                token_logprobs=values, context_token_ids=context,
                                merged_decoded=public["assistant_prefill"] + text)
    # Preserve distinct result dictionaries for duplicate serializations because
    # the frozen caller removes context_token_ids from each returned row.
    return [dict(scored[text]) for text in texts]


def enable():
    """Opt in for this process and give the candidate cache its own code identity."""
    from sr_rule_mechanism.runtime import probes
    if Backend.candidates is cached_candidates:
        return
    if Backend.candidates is not BASELINE:
        raise RuntimeError("A different candidate implementation is already installed")
    from sr_rule_mechanism.runtime.probe_cases import compact as serialize
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def serialize_endpoint(endpoint):
        # The frozen worker serializes its local endpoint once to derive the
        # cache directory, then uses that same dictionary in its receipts.
        endpoint["code"]["probe_speed"] = digest
        return serialize(endpoint)

    probes.compact = serialize_endpoint
    Backend.candidates = cached_candidates

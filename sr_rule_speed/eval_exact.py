"""Share exact single-row Qwen outputs until independently seeded draws diverge."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from . import eval_batch

SCHEMA='srrm-singleton-prefix-fork-v1'


def source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def sample_pair(engine,request,inputs_root,pairs):
    """Fork the native cache once, at the first unequal sampled token.

    Both streams use the actual native singleton logits and torch.multinomial.
    On a split, the second native call replays its sampling stream up to the
    split using shared logits, then continues forwarding from its own cache.
    """
    from sr_rule_mechanism.runtime.training import validate_raw
    from sr_rule_mechanism.runtime.training_backend import public_input
    if len(pairs)!=2 or pairs[0][1]==pairs[1][1]:
        raise ValueError('Two independent registered seeds required')
    backend=engine.backend
    torch=engine.runtime.torch
    model=engine.model.get_base_model()
    original=model.forward
    sample=torch.multinomial
    leader_id,leader_seed=pairs[0]
    sibling_id,sibling_seed=pairs[1]
    public=public_input(request,inputs_root)
    captured=[]
    current=None
    fork=None
    independent=None
    shadow_tokens=[]
    leader_calls=0
    output_type=None

    @functools.wraps(original)
    def observe(*args,**kwargs):
        nonlocal current,output_type,leader_calls
        result=original(*args,**kwargs)
        leader_calls+=1
        if fork is None:
            if result.past_key_values is None or result.logits.dtype!=torch.float32 or result.logits.shape[0]!=1:
                raise ValueError('Unsupported single-row inference output')
            # Keep only the single prediction, even on a multi-token prefill.
            captured.append(result.logits[:,-1:].detach().clone())
            current=result.past_key_values
            output_type=type(result)
        return result

    def draw(probabilities,num_samples,replacement=False,*,generator=None,out=None):
        nonlocal independent,fork,current
        if (probabilities.ndim!=2 or probabilities.shape[0]!=1 or num_samples!=1 or generator is not None
            or out is not None or replacement):
            raise ValueError('Single sequence native multinomial changed')
        lead=sample(probabilities,1)
        if fork is None:
            if len(captured)!=len(shadow_tokens)+1 or current is None:
                raise ValueError('Native draw and forward counts differ')
            if independent is None:
                independent=torch.Generator(device=probabilities.device).manual_seed(sibling_seed)
            sibling=sample(probabilities,1,generator=independent)
            shadow_tokens.append(int(sibling.item()))
            if not torch.equal(lead,sibling):
                # Snapshot all Qwen hybrid-cache layers, including linear
                # recurrence and convolution states, before either next token.
                fork=copy.deepcopy(current)
                current=None
        return lead

    def native(seed,rid):
        raw,=backend.generate(public,seed,[seed])
        raw=dict(raw,request_id=rid)
        validate_raw(raw)
        return raw

    with patch.object(model,'forward',observe),patch.object(torch,'multinomial',draw):
        lead=native(leader_seed,leader_id)
    if leader_calls!=len(lead['tokens']) or len(captured)!=len(shadow_tokens):
        raise ValueError('Incomplete native singleton trace')
    observed=len(shadow_tokens)
    if not observed:
        raise ValueError('The independent sibling sampler did not execute')
    replayed=0
    own_forwards=0
    if fork is None:
        if shadow_tokens!=lead['tokens']:
            raise ValueError('Identical prefix did not reach the native terminal token')
        # Same endpoint + same complete token prefix produced identical native
        # logits at every draw. The sibling already sampled each token itself.
        sibling=dict(lead,request_id=sibling_id,seed=sibling_seed,draw_seed=sibling_seed,
                     group_seed=sibling_seed,seed_semantics='independent_per_draw_torch_generator',
                     generation_seconds=0.0)
    else:
        split=len(captured)-1
        if shadow_tokens[:split]!=lead['tokens'][:split] or shadow_tokens[split]==lead['tokens'][split]:
            raise ValueError('Invalid observed first divergence')
        # All model-specific position IDs and stop/sampling state still advance
        # through native generate. Its first prefill runs with the actual image.
        # The last shared forward restores the exact cache *before* the newly
        # sampled divergent token. Later forwards receive that real fork.
        position=0
        @functools.wraps(original)
        def replay(*args,**kwargs):
            nonlocal position,own_forwards,fork
            ix=position
            position+=1
            if ix==0 or ix>split:
                result=original(*args,**kwargs)
                own_forwards+=1
                if ix==0 and not torch.equal(result.logits[:,-1:],captured[0]):
                    raise ValueError('Fresh sibling visual prefill disagrees with recorded singleton logits')
                return result
            ids=kwargs['input_ids']
            if ids.numel()!=1 or int(ids.item())!=shadow_tokens[ix-1]:
                raise ValueError('Native replay prefix changed')
            cache=fork if ix==split else kwargs['past_key_values']
            return output_type(logits=captured[ix],past_key_values=cache)

        with patch.object(model,'forward',replay):
            sibling=native(sibling_seed,sibling_id)
        if (sibling['tokens'][:observed]!=shadow_tokens or position!=len(sibling['tokens'])
            or own_forwards+split!=position):
            raise ValueError('Sibling did not reproduce its observed prefix and divergence')
        replayed=observed
    ledger=dict(algorithm=SCHEMA,leader_request=leader_id,sibling_request=sibling_id,
                leader_native_forwards=leader_calls,sibling_native_forwards=own_forwards,
                shared_prefix_tokens=observed-(fork is not None),shadow_rng_draws=observed,
                repeated_prefix_rng_draws=replayed,sibling_reused_native_logits=len(sibling['tokens'])-own_forwards,
                cache_snapshots=int(fork is not None),full_trajectory_shared=fork is None)
    lead.update(prefix_fork_role='leader',prefix_fork=ledger)
    sibling.update(prefix_fork_role='sibling',prefix_fork=ledger)
    validate_raw(sibling)
    return [lead,sibling]


def validate_receipt(path):
    value=json.loads(Path(path).read_text())
    if (value.get('schema')!=SCHEMA or value.get('status')!='PASS' or value.get('source_sha256')!=source_sha()
        or value.get('dispatch_sha256')!=eval_batch.source_sha() or value.get('batch_size')!=2
        or not value.get('all_bit_exact') or not value.get('tested_divergence') or not value.get('tested_complete_sharing')
        or not value.get('speedup',0)>1 or not math.isfinite(value['speedup'])):
        raise ValueError('No qualifying native singleton prefix-fork receipt')
    return value


def enable(receipt=None):
    """Reuse the established pending-draw dispatcher. Only singleton pairs change."""
    path=receipt or os.environ.get('SRRM_EVAL_EXACT_RECEIPT')
    if not path:
        return False
    validate_receipt(path)
    if eval_batch._ENABLED is not None and eval_batch._ENABLED.get('schema')!=SCHEMA:
        raise ValueError('Another evaluation sampler is active')
    with patch.object(eval_batch,'validate_receipt',validate_receipt):
        enabled=eval_batch.enable(path)
    if enabled:
        eval_batch.sample_many=sample_pair
    return enabled

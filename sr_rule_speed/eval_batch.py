"""Optional same-input evaluation batching with independent singleton RNG streams.

The native sampler still computes all logits, stops, decoding and RAW fields.
Training and E1 use their own sampling operations. A process only opts in with
a passing device benchmark, and all scientific persistence stays in the frozen
evaluation worker.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

SCHEMA = 'srrm-eval-batch-v2'
# Locked native SR-F6 FP32 numerical replay uses |candidate - baseline|
# <= ATOL + RTOL * |baseline| (sr_f6/numerical_replay.py, lines 34,245).
ATOL, RTOL = 1e-6, 1e-5
_CURRENT = ContextVar('srrm_eval_session', default=None)
_ENABLED = None


def source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def device_identity(torch):
    import transformers
    device = torch.cuda.current_device()
    return dict(name=torch.cuda.get_device_name(device),
                capability=list(torch.cuda.get_device_capability(device)),
                torch=str(torch.__version__), transformers=str(transformers.__version__),
                cuda=torch.version.cuda)


def sample_many(engine, public, inputs_root, pairs):
    """Run one native kernel on copies of exactly one prepared visual question."""
    from sr_rule_mechanism.runtime.backend import _public
    from sr_rule_mechanism.runtime.training import validate_raw
    from sr_rule_mechanism.runtime.training_backend import public_input

    seeds = [seed for _, seed in pairs]
    if len(pairs) not in (2, 4) or len(set(seeds)) != len(seeds):
        raise ValueError('Two or four independently seeded evaluation draws are required')
    if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError('Invalid evaluation seed')
    backend = engine.backend
    # Imported after Backend has placed the production native tree on sys.path.
    from sr_f4.runtime import independent_draw_rng
    rt = backend.runtime
    native = backend.native
    view = public_input(public, inputs_root)
    safe, root, prefix = _public(view)
    backend.prepare(view)
    helpers = backend.legacy.prefix_helpers(prefix, native.decode_generated, native.BatchedProtocolStop, backend.cut)

    class PrefixStop(native.BatchedProtocolStop):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.prefill = prefix

    helpers['BatchedProtocolStop'] = PrefixStop
    kernel = backend.legacy.bind_native_kernel(native.Runtime._generate_native_group, helpers)
    # The native wrapper samples each p_i independently using Generator(seed_i).
    # Also verify HF actually uses this sampler once per generated batch token.
    with independent_draw_rng(rt.torch, seeds):
        row_sampler = rt.torch.multinomial
        calls = 0

        def sample(probabilities, *args, **kwargs):
            nonlocal calls
            calls += 1
            return row_sampler(probabilities, *args, **kwargs)

        with patch.object(rt.torch, 'multinomial', sample):
            rows = kernel(rt, safe, root, seeds, protocol='structured')
    if len(rows) != len(seeds) or calls == 0:
        raise ValueError('Independent generators were not used by the native batch')
    for i, ((request_id, seed), row) in enumerate(zip(pairs, rows, strict=True)):
        if (len(row['backend_sequence_tokens']) != calls or row['group_row_index'] != i
            or row['seed'] != seed or row['group_size'] != len(pairs)):
            raise ValueError('Native sample draw identity/length mismatch')
        row.update(request_id=request_id, seed=seed, draw_seed=seed, group_seed=seed,
                   group_size=1, group_row_index=0,
                   seed_semantics='independent_per_draw_torch_generator',
                   execution_batch_size=len(pairs), execution_batch_row=i,
                   policy_sha256=backend.policy_sha256,
                   reference_sha256=backend.reference_sha256,
                   model_snapshot=rt.identity['snapshot'])
        validate_raw(row)
    return rows


def _validate_single(receipt):
    if (receipt.get('schema') != SCHEMA or receipt.get('status') != 'PASS' or
        receipt.get('source_sha256') != source_sha() or receipt.get('batch_size') not in (2, 4)
        or not receipt.get('all_comparisons_pass') or not receipt.get('varied_completion_lengths')
        or not receipt.get('observed_padding') or not receipt.get('all_logprobs_within_tolerance')
        or receipt.get('tolerances') != dict(atol=ATOL,rtol=RTOL)
        or set(receipt.get('authority_coverage',[])) != {'A_TIES/chart','A_TIES/list','B_VALUES/chart','B_VALUES/report'}):
        raise ValueError('No matching exact native evaluation benchmark')
    return receipt


WIDTH_SCHEMA = 'srrm-eval-qualified-widths-v1'


def _combine(records):
    # Both measurements must refer to the same native implementation, device and
    # design. Keep their different task cases, actual draws and timing evidence.
    shared = ('source_sha256','benchmark_sha256','design_sha256','bindings_sha256',
              'device','parent','policy_sha256','inputs_sha256','tolerances')
    (pin2,r2),(pin4,r4) = records
    if [r2['batch_size'],r4['batch_size']] != [2,4] or any(r2[k]!=r4[k] for k in shared):
        raise ValueError('The two evaluation measurements do not qualify the same execution profile')
    timings = {k:sum(r['timings'][k] for _,r in records) for k in ('baseline_seconds','candidate_seconds')}
    if not all(math.isfinite(v) and v>0 for v in timings.values()):
        raise ValueError('Invalid measured benchmark timing')
    return dict({k:r2[k] for k in shared},schema=WIDTH_SCHEMA,status='PASS',batch_sizes=[4,2],
                measurements=[pin2,pin4],timings=timings, speedup=timings['baseline_seconds']/timings['candidate_seconds'],
                speedup_scope='ratio of summed benchmark times over both measured widths')


def _pinned(path,expected=None):
    path=Path(path).resolve(strict=True)
    payload=path.read_bytes()
    pin=dict(receipt=str(path),sha256=hashlib.sha256(payload).hexdigest())
    if expected is not None and expected!=pin:
        raise ValueError('Changed source measurement in multi-width receipt')
    return pin,_validate_single(json.loads(payload))


def combine_receipts(two_path,four_path,output_path):
    """Publish a small evidence index once both independent native widths pass."""
    records=[_pinned(two_path),_pinned(four_path)]
    combined=_combine(records)
    output=Path(output_path).resolve()
    if output in (Path(records[0][0]['receipt']),Path(records[1][0]['receipt'])):
        raise ValueError('Combined receipt cannot replace its source')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=output.parent,delete=False) as stream:
        json.dump(combined,stream,sort_keys=True,allow_nan=False,indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name,output)
    return output


def validate_receipt(path):
    receipt=json.loads(Path(path).read_text())
    if receipt.get('schema')!=WIDTH_SCHEMA:
        return _validate_single(receipt)
    pins=receipt.get('measurements',[])
    if len(pins)!=2 or not all(Path(p['receipt']).is_absolute() for p in pins):
        raise ValueError('Missing native measurements for multi-width evaluation')
    if _combine([_pinned(p['receipt'],p) for p in pins])!=receipt:
        raise ValueError('Combined receipt differs from its two native measurements')
    return receipt


class _Session:
    def __init__(self, receipt):
        self.receipt = receipt
        self.by_id = {}
        self.ready = {}
        self.device_checked = False
        self.disable = False

    def prime(self, identity, requests, seen):
        prefix = (f"EVAL/{identity['task']}/{identity['parent']}/r{identity['replicate']}/"
                  f"{identity['arm']}/{identity['step']:02d}/")
        groups = defaultdict(list)
        for key, row in requests.items():
            if key not in seen:
                groups[row['root_id'], row['view']].append((prefix+key, row['seed']))
        sizes = self.receipt['batch_sizes'] if 'batch_sizes' in self.receipt else [self.receipt['batch_size']]
        self.by_id.clear()
        for siblings in groups.values():
            start = 0
            for size in sizes:
                while start + size <= len(siblings):
                    batch = siblings[start:start+size]
                    self.by_id[batch[0][0]] = batch
                    start += size

    def sample(self, engine, request, inputs_root, seed, singleton):
        key = request['request_id']
        if self.disable:
            return singleton(engine, request, inputs_root, seed)
        if key in self.ready:
            row = self.ready.pop(key)
            if (row['seed'] != seed or row['model_input'] != {
                    k:request[k] for k in ('prompt','image_file','image_sha256')} or
                row['assistant_prefill'] != request['assistant_prefill']):
                raise ValueError('Batch result belongs to a different scientific request')
            return row
        batch = self.by_id.get(key)
        if batch is None:
            return singleton(engine, request, inputs_root, seed)
        if batch[0][1] != seed:
            raise ValueError('Evaluation request seed differs from its frozen batch seed')
        if not self.device_checked:
            self.device_checked = True
            if device_identity(engine.runtime.torch) != self.receipt['device']:
                self.disable = True
                return singleton(engine, request, inputs_root, seed)
        # Propagate any sampler error to the registered worker. Replaying within
        # this draw could hide a failed attempt or allocate another RNG stream.
        results = sample_many(engine,request,inputs_root,batch)
        self.ready.update({r['request_id']:r for r in results[1:]})
        return results[0]


def enable(receipt=None):
    """Install once in an evaluation process. With no accepted receipt, keep serial."""
    from sr_rule_mechanism.runtime import evaluation, training_backend
    global _ENABLED
    path = receipt or os.environ.get('SRRM_EVAL_BATCH_RECEIPT')
    if not path:
        return False
    config = validate_receipt(path)
    if _ENABLED is not None:
        if _ENABLED != config:
            raise ValueError('Cannot change the benchmark of a running process')
        return True
    execute, recover, singleton = evaluation.execute, evaluation._durable_rows, training_backend.Engine.sample

    @functools.wraps(recover)
    def recover_rows(folder, identity, allowed):
        seen = recover(folder,identity,allowed)
        session = _CURRENT.get()
        if session is not None:
            session.prime(identity,allowed,seen)
        return seen

    @functools.wraps(singleton)
    def sample(engine, request, inputs_root, seed):
        session = _CURRENT.get()
        if session is None:
            return singleton(engine,request,inputs_root,seed)
        return session.sample(engine,request,inputs_root,seed,singleton)

    @functools.wraps(execute)
    def run(*args, **kwargs):
        token = _CURRENT.set(_Session(config))
        try:
            return execute(*args, **kwargs)
        finally:
            _CURRENT.reset(token)

    evaluation._durable_rows = recover_rows
    evaluation.execute = run
    training_backend.Engine.sample = sample
    _ENABLED = config
    return True


if __name__ == '__main__':
    from sr_rule_mechanism.runtime import evaluation
    enable()
    evaluation.main()

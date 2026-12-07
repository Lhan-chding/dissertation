"""Resolve the registered assets by content before selecting the campaign and E1 starts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from .queue import write_json

EXPERIMENT = 'SR-RULE-MECHANISM-20261207'
SERVER_PROJECT = Path('/projects/_ssd/varunssd/louis-ssvc')
HISTORY = SERVER_PROJECT / 'sr_satdose_20261112/prepared_data_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_file(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Asset contents differ from registered SHA: {path}')


def policy_check(policy, expected, state_hash):
    import torch
    if len(policy) != 496 or any('lora_' not in key or t.dtype != torch.float32 for key, t in policy.items()):
        raise ValueError('Unexpected LoRA policy inventory')
    if state_hash(policy) != expected:
        raise ValueError('Policy tensor SHA differs')


def resolve(bundle, run, history=HISTORY):
    import torch
    from safetensors.torch import load_file

    pins = json.loads(Path(__file__).with_name('asset_pins.json').read_text())
    hist = json.loads((bundle / 'config/historical_bindings.json').read_text())
    sources = bundle / 'reference/cluster_sources'
    sys.path.insert(0, str(sources / 'locked_dependencies/native_files'))
    from mm_core.training import state_hash
    torch.set_num_threads(1)
    base = Path(hist['base_model']['model_path'])
    if base.name != hist['base_model']['snapshot']:
        raise ValueError('Base snapshot identifier differs')
    for name, expected in pins['model_files'].items():
        check_file(base / name, expected)
    parents = {}
    for parent, item in hist['parents'].items():
        path = Path(item['historical_path'])
        check_file(path / 'adapter_model.safetensors', item['adapter_model_sha256'])
        check_file(path / 'adapter_config.json', item['adapter_config_sha256'])
        tensors = load_file(str(path / 'adapter_model.safetensors'))
        named = {k.replace('.lora_A.weight', '.lora_A.default.weight').replace(
            '.lora_B.weight', '.lora_B.default.weight'): t for k, t in tensors.items()}
        policy_check(named, item['tensor_sha256'], state_hash)
        parents[parent] = dict(parent_adapter=str(path), reference_sha256=item['tensor_sha256'])
    canonical = hist['canonical_starts']
    paired = all(Path(i['checkpoint']['path']).is_file() for i in canonical.values())
    starts = {}
    legacy = {}
    for parent, seed, item in [('b0', 11031, canonical['b0']), ('b1', 11031, canonical['b1']),
                               ('b0', 11032, hist['legacy_second_start'])]:
        path = Path(item['checkpoint']['path'])
        if seed == 11031:
            starts[parent] = dict(**parents[parent], checkpoint=None, policy_sha256=parents[parent]['reference_sha256'])
        if not path.is_file():
            continue
        check_file(path, item['checkpoint']['sha256'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['step'] != 24 or state['reference_sha256'] != parents[parent]['reference_sha256']:
            raise ValueError(f'Invalid R24 checkpoint {path}')
        policy_check(state['policy'], item['policy_sha256'], state_hash)
        if paired and seed == 11031:
            starts[parent].update(checkpoint=str(path), policy_sha256=item['policy_sha256'],
                                  file_sha256=item['checkpoint']['sha256'])
        if parent == 'b0':
            legacy[f'{seed}/START/00'] = dict(state_path=str(path), file_sha256=item['checkpoint']['sha256'],
                policy_sha256=item['policy_sha256'], reference_sha256=parents[parent]['reference_sha256'])
        del state
    gaps = []
    for label, item in pins['legacy_endpoints'].items():
        p = history / item['state']['path']
        if not p.is_file():
            gaps.append(label)
            continue
        check_file(p, item['state']['sha256'])
        commit = history / item['commit']['path']
        check_file(commit, item['commit']['sha256'])
        marker = json.loads(commit.read_text())
        row = dict(state_path=str(p), file_sha256=item['state']['sha256'],
                   policy_sha256=item['policy_sha256'], reference_sha256=item['reference_sha256'])
        if item['step'] == 8:
            state = torch.load(p, map_location='cpu', weights_only=True)
            required = ('optimizer','scheduler','rng','policy')
            if not all(k in state for k in required) or not state['rng'].get('cuda'):
                gaps.append(label)
                continue
            if state['scheduler'].get('last_epoch') != 8 or len(state['optimizer']['state']) != 496:
                raise ValueError(f'Historical step-8 optimizer/scheduler mismatch: {p}')
            policy_check(state['policy'], row['policy_sha256'], state_hash)
            for field in ('optimizer','scheduler'):
                if state_hash(state[field]) != marker[field + '_sha256']:
                    raise ValueError(f'Historical {field} mismatch: {p}')
            row.update(optimizer_sha256=marker['optimizer_sha256'], rng_sha256=marker['rng_sha256'],
                       scheduler_sha256=marker['scheduler_sha256'])
            del state
        legacy[label] = row
    anchors = {f'{seed}/{arm}/{step}' for seed in (11031, 11032)
               for arm, step in [('START','00'),('T0','08'),('T1','08')]}
    paths = {}
    if anchors <= legacy.keys():
        for field, name in [('legacy_inputs','inputs.jsonl'),('legacy_private_cases','private_cases.jsonl'),
                            ('legacy_requests','train_manifest.jsonl'),('legacy_groups','training_groups.jsonl')]:
            check_file(history/name, pins['legacy_files'][name])
            paths[field] = str(history/name)
    result = dict(experiment_id=EXPERIMENT, schema='srrm-resolved-bindings-v1', starts=starts,
                  start_mode='CANONICAL_R24' if paired else 'ORIGINAL_PARENTS_ASSET_FALLBACK',
                  e1_anchor_mode='HISTORICAL_SATDOSE' if anchors <= legacy.keys() else 'NEW_CAMPAIGN',
                  base_model=str(base), snapshot=base.name, base_files=pins['model_files'],
                  legacy_states=legacy, legacy_images_root=str(history), legacy_gaps=sorted(set(gaps) | (anchors - legacy.keys())),
                  **paths)
    dest = run / 'resolved_bindings.json'
    write_json(dest, result, freeze=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    result = resolve(args.bundle.resolve(), args.run.resolve())
    print(result['start_mode'], result['e1_anchor_mode'], len(result['legacy_states']))

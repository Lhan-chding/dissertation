"""Publish the completed one-seed study and its independently rescorable record."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

from sr_rule_mechanism.runtime import queue
from sr_rule_mechanism.runtime.delivery import CompactArchive
from sr_rule_mechanism.runtime.evaluation import read_rows
from sr_rule_mechanism.runtime.evaluation_panels import encode, sha
from sr_rule_speed.single_seed import entries


ARCHIVE = 'SINGLE_SEED_RESULTS.zip'
SEED = 2026120711


def load(path):
    return json.loads(path.read_bytes())


def checked_scope(run):
    rows = [row for row, _, _ in entries(run, load(run / 'queue/plan.json'))]
    complete = load(run / 'single_seed/GPU_COMPLETE.json')
    expected = sorted(row['id'] for row in rows)
    if (complete['status'], complete['replicate'], complete['train_seed'], complete['done_ids']) != (
            'COMPLETE', 1, SEED, expected):
        raise ValueError('The GPU completion receipt does not cover the registered one-seed scope')
    return rows


def combine_reports(out):
    claims = []
    for study in ('evaluation', 'mechanism'):
        with (out / f'{study}_claims.csv').open(newline='') as src:
            claims.extend(dict(row, study=study) for row in csv.DictReader(src))
    with (out / 'CLAIM_EVIDENCE_MATRIX.csv').open('w', newline='') as dest:
        fields = dict.fromkeys(key for row in claims for key in row)
        writer = csv.DictWriter(dest, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(claims)
    sections = [(out / name).read_text().strip() for name in (
        'EVALUATION_REPORT_zh.md', 'MECHANISM_REPORT_zh.md')]
    text = ['# SR-RULE 单种子实验总报告',
            '两个固定起点各沿同一继续训练种子 2026120711 运行。正式矩阵包括 16 条训练路径，'
            '每条 24 步。训练种子间的变异尚待重复实验估计。', *sections]
    (out / 'RESULTS_REPORT_zh.md').write_text('\n\n'.join(text) + '\n')


def json_lines(archive, name, rows):
    digest = hashlib.sha256()
    size = 0
    with archive.z.open(name, 'w', force_zip64=True) as dest:
        for row in rows:
            value = (encode(row) + '\n').encode()
            dest.write(value)
            digest.update(value)
            size += len(value)
    archive.records.append(dict(member=name, sha256=digest.hexdigest(), bytes=size, included=True))


def add_tree(archive, base, name, allowed):
    for path in sorted(base.rglob('*')):
        if '__pycache__' not in path.parts and path.is_file() and allowed(path):
            archive.add(path, name + '/' + path.relative_to(base).as_posix())


def add_run_file(archive, run, path):
    archive.add(path, 'run/' + path.relative_to(run).as_posix())


def archive_training(archive, run, row):
    # One final segment per formal cell. The intermediate queue entries refer to
    # the same 25-step commit chain and must not duplicate its completion text.
    cell = Path(row['receipt']).parent.parent
    for step in range(25):
        folder = cell / f'step-{step:03d}'
        marker = load(folder / 'COMMIT.json')
        for name in ('COMMIT.json', 'RETENTION.json', 'INTENT.json', 'CASES.jsonl',
                     'GROUPS.jsonl', 'SCORES.jsonl', 'UPDATE.json'):
            path = folder / name
            if path.is_file():
                add_run_file(archive, run, path)
        if step:
            raw = folder / 'RAW.jsonl'
            archive.texts(raw, 'text/' + raw.relative_to(run).as_posix(), nested=False)
            if archive.records[-1]['sha256'] != marker['artifact_sha256'][raw.name]:
                raise ValueError(f'Training responses changed: {raw}')
            for case in read_rows(folder / 'CASES.jsonl'):
                image = Path(case['image_file'])
                archive.add(image, 'run/images/' + image.name)
        for name in ('state.pt', 'TRACES.jsonl', 'RNG.pt'):
            path = folder / name
            if path.is_file():
                digest = marker['state_sha256'] if name == 'state.pt' else marker['artifact_sha256'][name]
                archive.external(path, digest, 'FULL_RESUME' if name == 'state.pt' else 'REPLAY')


def probe_index(rows, free_files):
    for item in rows:
        for link in item['behavior']:
            path = Path(link['path'])
            if free_files.setdefault(path, link['sha256']) != link['sha256']:
                raise ValueError(f'Conflicting probe capture digests: {path}')
        yield {key: item[key] for key in ('split', 'root_id', 'authority', 'candidate_path',
                                           'candidate_sha256', 'behavior')}


def free_texts(free_files):
    for path, digest in sorted(free_files.items()):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Probe text changed: {path}')
        capture = json.loads(data)
        raw = capture['result']['raw']
        yield dict(path=str(path), sha256=digest, identity=capture['identity'],
                   full_text=raw['full_text'], finish_reason=raw['finish_reason'], score=capture['result']['score'])


def e1_texts(path):
    for row in read_rows(path):
        yield {k: row[k] for k in ('request_id', 'full_text', 'finish_reason', 'completion_token_count',
               'policy_sha256', 'reference_sha256', 'J', 'native_score', 'group_id', 'root_id', 'input_id',
               'case_id', 'draw', 'seed', 'draw_seed', 'authority') if k in row}


def archive_jobs(archive, run, rows):
    free_files = {}
    for row in rows:
        job = row['id']
        path = Path(row['receipt'])
        if '--job-json' in row['argv']:
            spec = Path(row['argv'][row['argv'].index('--job-json') + 1])
            add_run_file(archive, run, spec)
        if job.startswith('train/'):
            if job.endswith('/24'):
                archive_training(archive, run, row)
            continue
        add_run_file(archive, run, path)
        receipt = load(path)
        if job.startswith('evaluate/'):
            for name, digest in receipt['attempts'].items():
                if Path(name).name != name or not name.startswith('attempt-') or not name.endswith('.jsonl'):
                    raise ValueError(f'Unexpected attempt name in {path}')
                raw = path.parent / name
                archive.texts(raw, 'text/' + raw.relative_to(run).as_posix(), nested=True)
                if archive.records[-1]['sha256'] != digest:
                    raise ValueError(f'Evaluation responses changed: {raw}')
        elif job.startswith('probe/'):
            metrics = Path(receipt['metrics_path'])
            archive.external(metrics, receipt['metrics_sha256'], 'ROOT_METRICS_AND_CACHE_INDEX')
            json_lines(archive, f'indices/{job}.jsonl', probe_index(load(metrics), free_files))
        elif job.startswith('e1/batch/'):
            raw = Path(receipt['raw_path'])
            json_lines(archive, 'text/' + raw.relative_to(run).as_posix(), e1_texts(raw))
            archive.external(raw, receipt['raw_sha256'], 'E1_BATCH_WITH_TOKEN_TRACES')
        elif job.startswith('e1/update/'):
            archive.external(Path(receipt['state_path']), receipt['file_sha256'], 'E1_POLICY')
            archive.external(Path(receipt['actual_delta_path']), receipt['actual_delta_sha256'], 'E1_DELTA')
            archive.external(path.parent / 'probability_traces.json', retention='E1_PROBABILITY_TRACES')
    json_lines(archive, 'text/probe_free.jsonl', free_texts(free_files))


def package(run, out, rows):
    freeze = load(run / 'DESIGN_FREEZE.json')
    bundle = Path(freeze['bundle'])
    dst = out / ARCHIVE
    tmp = dst.with_suffix('.building')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True) as z:
            archive = CompactArchive(z)
            code = Path(__file__).resolve().parents[1]
            for module in ('sr_rule_mechanism', 'sr_rule_speed'):
                add_tree(archive, code / module, 'code/' + module,
                         lambda p: p.suffix in {'.py', '.json', '.sh', '.md'})
            # The bundle also supplies the imported native scorer and immutable historical inputs.
            source_manifest = bundle / 'MANIFEST_SHA256.json'
            archive.add(source_manifest, 'bundle/' + source_manifest.name)
            for name in sorted(load(source_manifest)['files']):
                if Path(name).is_absolute() or '..' in Path(name).parts:
                    raise ValueError(f'Unexpected bundle member {name}')
                archive.add(bundle / name, 'bundle/' + name)
            for name in ('DESIGN_FREEZE.json', 'resolved_bindings.json', 'panels.json',
                         'single_seed/GPU_COMPLETE.json', 'single_seed/MAIN_REUSE.json', 'training_design/manifest.json'):
                add_run_file(archive, run, run / name)
            for folder in ('evaluation/freeze', 'probe_inputs'):
                add_tree(archive, run / folder, 'run/' + folder, lambda p: p.suffix in {'.json', '.jsonl', '.png'})
            add_tree(archive, out, 'run/analysis/single_seed',
                     lambda p: p.suffix in {'.csv', '.json', '.jsonl', '.png', '.pdf', '.parquet', '.md', '.svg'})
            json_lines(archive, 'run/single_seed/plan.jsonl', rows)
            archive_jobs(archive, run, rows)
            manifest = dict(train_seed=SEED, training_paths=16, evaluation_endpoints=68, probe_endpoints=128,
                files=archive.records, offline_rescore='PYTHONPATH=code python -m sr_rule_speed.single_delivery --rescore .')
            z.writestr('ARTIFACT_MANIFEST.json', encode(manifest))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def rescore(root):
    from sr_rule_mechanism.runtime.scorer import score_response
    cases = {(r['root_id'], r['view']): r['materialized']['private_case'] for r in
             read_rows(root / 'run/evaluation/freeze/cases.jsonl')}
    counts = dict(evaluation=0, training=0)
    for path in (root / 'text/evaluation').rglob('attempt-*.jsonl'):
        for row in read_rows(path):
            req = row['request']
            result = score_response(row['full_text'], cases[req['root_id'], req['view']], row['finish_reason'],
                                    bundle=root / 'bundle')
            if encode(result) != encode(row['score']):
                raise ValueError(f"Evaluation score differs: {row['request_id']}")
            counts['evaluation'] += 1
    for path in (root / 'text/paths').rglob('RAW.jsonl'):
        folder = root / 'run' / path.parent.relative_to(root / 'text')
        inputs = {rid: g['private_case'] for g in read_rows(folder / 'CASES.jsonl') for rid in g['request_ids']}
        scores = {r['request_id']: r for r in read_rows(folder / 'SCORES.jsonl')}
        for row in read_rows(path):
            rid = row['request_id']
            result = score_response(row['full_text'], inputs[rid], row['finish_reason'], bundle=root / 'bundle')
            if encode(dict(result, request_id=rid)) != encode(scores[rid]):
                raise ValueError(f'Training score differs: {rid}')
            counts['training'] += 1
    if counts != dict(evaluation=91264, training=16 * 24 * 128):
        raise ValueError(f'Incomplete archived responses: {counts}')
    return counts


def finish(run):
    run = run.resolve()
    rows = checked_scope(run)
    out = run / 'analysis/single_seed'
    out.mkdir(parents=True, exist_ok=True)
    marker = run / 'single_seed/COMPLETE.json'
    with queue.take_lock(marker.with_suffix('.lock'), blocking=True):
        if marker.exists():
            done = load(marker)
            if (done['gpu_complete_sha256'] != sha(run / 'single_seed/GPU_COMPLETE.json')
                    or done['sha256'] != sha(out / ARCHIVE)):
                raise ValueError('Published archive differs from its completion digest')
            return done
        from sr_rule_speed import single_mechanism, single_results
        single_results.analyze(run, out)
        single_mechanism.analyze(run, out)
        combine_reports(out)
        dst = package(run, out, rows)
        digest = sha(dst)
        dst.with_suffix('.zip.sha256').write_text(f'{digest}  {dst.name}\n')
        done = dict(status='COMPLETE', train_seed=SEED, archive=str(dst), bytes=dst.stat().st_size,
                    sha256=digest, gpu_complete_sha256=sha(run / 'single_seed/GPU_COMPLETE.json'))
        queue.write_json(marker, done, freeze=True)
        return done


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument('--run', type=Path)
    args.add_argument('--rescore', type=Path)
    options = parser.parse_args()
    print(encode(finish(options.run) if options.run else rescore(options.rescore.resolve())))

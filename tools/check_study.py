"""Independently check private study bytes and replay from one fresh reset.

This coordinator-only program never starts an actor or restores recorded states.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dexhand_agent.study_collection import (asset_bindings, contacts, digest, make_adapter,
    model_bytes, source_bindings, validate_protocol, GUIDE)
from dexhand_agent.study_evaluate import StudyEvaluator


def same(actual, expected):
    if isinstance(actual, dict):
        return isinstance(expected, dict) and actual.keys() == expected.keys() and all(same(v, expected[k]) for k, v in actual.items())
    if isinstance(actual, (list, tuple)):
        return isinstance(expected, (list, tuple)) and len(actual) == len(expected) and all(same(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, (float, int)) and not isinstance(actual, bool):
        return isinstance(expected, (float, int)) and np.isfinite([actual, expected]).all() and abs(actual-expected) <= 1e-8
    return actual == expected


def inside(output, name):
    path = (output / name).resolve()
    if not path.is_relative_to(output.resolve()):
        raise ValueError('Recorded path outside episode')
    return path


def recorded_controls(output, manifest):
    controls, endpoints, states, times = [], [], [], []
    for chunk in manifest['chunks']:
        path = inside(output, chunk['path'])
        with np.load(path, allow_pickle=False) as values:
            for key in ('control', 'endpoint', 'joints', 'time_s'):
                if values[key].dtype != np.float64 or not np.isfinite(values[key]).all():
                    raise ValueError('Original float64 precision required: ' + key)
            count = chunk['rows']
            if values['control'].shape != (count, 27) or values['joints'].shape != (count, 31) or len(values['endpoint']) != count:
                raise ValueError('Invalid student/control chunk shape')
            if len(values['image']) != count or any(not inside(output, str(name)).is_file() for name in values['image']):
                raise ValueError('Missing 20 Hz student image')
            if len(values['image_sha256']) != count or any(digest(inside(output, str(name)).read_bytes()) != sha
                    for name, sha in zip(values['image'], values['image_sha256'])):
                raise ValueError('Student image hash mismatch')
            controls.extend(values['control'])
            endpoints.extend(values['endpoint'])
            states.extend(values['joints'])
            times.extend(values['time_s'])
        if digest(path.read_bytes()) != chunk['sha256']:
            raise ValueError('Control chunk hash mismatch')
    return controls, endpoints, states, times


def verify_episode(output):
    output = Path(output).resolve()
    errors, count, maximum = [], 0, 0.
    adapter, evaluation, finished = None, {'success': False}, False
    try:
        manifest = json.loads((output / 'manifest.json').read_text(encoding='utf8'))
        if manifest['format'] != 'public_scan_study_episode_v1':
            raise ValueError('Unknown episode format')
        if manifest['source_sha256'] != source_bindings():
            raise ValueError('Current active source binding mismatch')
        archive = output / 'audit/source.zip'
        if digest(archive.read_bytes()) != manifest['source_archive_sha256']:
            raise ValueError('Recorded source archive hash mismatch')
        with zipfile.ZipFile(archive) as stream:
            if set(stream.namelist()) != set(manifest['source_sha256']):
                raise ValueError('Unexpected/missing source modules')
            if any(digest(stream.read(name)) != value for name, value in manifest['source_sha256'].items()):
                raise ValueError('Archived source bytes differ from bindings')
        for name, value in manifest['asset_sha256'].items():
            if digest(Path(name).read_bytes()) != value:
                raise ValueError('Current source asset changed: ' + name)
        if digest((output / 'model.mjb').read_bytes()) != manifest['model_sha256']:
            raise ValueError('Recorded compiled model hash mismatch')
        if manifest['protocol_path'] is not None and digest(Path(manifest['protocol_path']).read_bytes()) != manifest['protocol_sha256']:
            raise ValueError('Frozen protocol source drift')
        if digest(GUIDE.read_bytes()) != manifest['guide_sha256']:
            raise ValueError('Guide source drift')
        snapshot = inside(output, manifest['asset_manifest_snapshot'])
        if digest(snapshot.read_bytes()) != manifest['asset_manifest_sha256']:
            raise ValueError('Immutable asset manifest snapshot changed')
        original = inside(output, manifest['asset_manifest_original_snapshot'])
        if digest(original.read_bytes()) != manifest['asset_manifest_source_sha256']:
            raise ValueError('Original cache manifest snapshot changed')
        budgets = manifest['budgets']
        validate_protocol(manifest['protocol_path'], manifest['task'], manifest['source_sha256'],
            manifest['model_sha256'], budgets['max_choices'], budgets['max_sim_s'], budgets['wall_s'], original)
        controls, endpoints, states, times = recorded_controls(output, manifest)
        if len(controls) != manifest['outcome']['control_rows'] or not controls:
            raise ValueError('Missing or inconsistent held controls')
        decision_path = output / 'audit/decisions.json'
        if digest(decision_path.read_bytes()) != manifest['decisions_sha256']:
            raise ValueError('Decision/error event archive hash mismatch')
        decisions = json.loads(decision_path.read_text(encoding='utf8'))
        outcome = manifest['outcome']
        if (len(decisions) != outcome['choices'] or len(decisions) > budgets['max_choices']
                or sum('action' in event for event in decisions) != outcome['commands']
                or sum(event['status'] == 'rejected' for event in decisions) != outcome['rejected_commands']
                or len(controls) > int(budgets['max_sim_s']*20)):
            raise ValueError('Choice/command/rejection/control budget record mismatch')
        finished = bool(decisions and decisions[-1]['status'] == 'finished'
                        and decisions[-1]['action']['operation'] == 'finish'
                        and outcome['finished'] and not outcome['truncated'] and not outcome['error']
                        and outcome['collection_wall_s'] <= budgets['wall_s'])
        physics = output / 'audit/physics.jsonl.gz'
        if digest(physics.read_bytes()) != manifest['physics_sha256']:
            raise ValueError('Physics archive hash mismatch')
        adapter = make_adapter(manifest['task'], manifest['seed'], snapshot)
        if digest(model_bytes(adapter)) != manifest['model_sha256']:
            raise ValueError('Fresh model differs from recorded model')
        if asset_bindings(adapter) != manifest['asset_sha256']:
            raise ValueError('Fresh model uses different asset source paths/bytes')
        if not same(adapter.runtime.physical_sample(), manifest['initial_sample']):
            raise ValueError('Fresh reset differs from recorded initial physical sample')
        evaluator = StudyEvaluator(manifest['task'], manifest['initial_sample'])
        with gzip.open(physics, 'rt', encoding='utf8') as stream:
            def inspect(sample):
                nonlocal count, maximum
                line = stream.readline()
                if not line:
                    raise ValueError('Missing 500 Hz physical row')
                record = json.loads(line)
                if not same(sample, record['sample']) or record['time_s'] != record['sample']['time_s']:
                    raise ValueError('Raw physical sample differs from independently replayed geometry/contacts')
                for key in ('qpos', 'qvel', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'eq_active'):
                    value = np.asarray(record[key], dtype=float)
                    actual = np.asarray(getattr(adapter.data, key), dtype=float)
                    if value.shape != actual.shape or not np.isfinite(value).all():
                        raise ValueError('Invalid raw physical field: ' + key)
                    if key.endswith('applied') and np.any(value):
                        raise ValueError('Unauthorized applied force: ' + key)
                    error = float(np.max(np.abs(value-actual))) if value.size else 0.
                    maximum = max(maximum, error)
                    if error > 1e-8:
                        raise ValueError('Raw physical state mismatch: ' + key)
                if np.any(record['eq_active']) or not same(contacts(adapter), record['contacts']):
                    raise ValueError('Attachment or full contact force6/distance mismatch')
                evaluator.update(record['sample'])
                count += 1
            adapter.on_tick = inspect
            for control, endpoint, state, time_s in zip(controls, endpoints, states, times):
                if abs(adapter.data.time-time_s) > 1e-8 or np.max(np.abs(adapter.data.qpos[adapter._qadr]-state)) > 1e-8:
                    raise ValueError('20 Hz student state/time mismatch')
                adapter.step(control)
                measured = np.r_[adapter.data.qpos, adapter.data.qvel]
                endpoint = np.asarray(endpoint)
                if endpoint.shape != measured.shape or np.max(np.abs(measured-endpoint)) > 1e-8:
                    raise ValueError('20 Hz replay endpoint mismatch')
            if stream.readline():
                raise ValueError('Unexpected trailing 500 Hz samples')
        if count != len(controls)*25 or count != manifest['outcome']['physics_ticks']:
            raise ValueError('500 Hz physical sample count mismatch')
        evaluation = evaluator.summary()
        if adapter.evaluator.summary()['success'] != evaluation['success']:
            raise ValueError('Fresh and independent raw physical gates disagree')
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    finally:
        if adapter is not None:
            adapter.close()
    verified = not errors and count > 0
    return {'verified': verified, 'accepted': bool(verified and finished and evaluation['success']),
            'errors': errors, 'raw_samples': count,
            'max_state_error': maximum, 'evaluation': evaluation,
            'method': 'one fresh reset, every original float64 held control, no state restoration; independent raw-sample gates'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    args = parser.parse_args()
    result = verify_episode(args.episode)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result['verified'] else 1)


if __name__ == '__main__':
    main()

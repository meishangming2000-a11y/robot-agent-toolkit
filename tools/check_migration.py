"""Verify a saved private demonstration and independently rerun its dynamics."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import mujoco
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dexhand_agent.migration import replay_controls
from dexhand_agent.migration_audit import audit_physics
from dexhand_agent.migration_collection import components
from dexhand_agent.migration_audit_v2 import recorded_initial, recorded_endpoints, verify_replay
from dexhand_agent.qualification_v2 import qualification_version
from dexhand_agent.vla_data import load_episode_manifest, validate_episode


def recorded_controls(path, manifest):
    """Physical replay uses archive precision; student float32 conversion is separate."""
    actions = []
    for chunk in manifest['chunks']:
        with np.load(Path(path)/chunk['path'], allow_pickle=False) as archive:
            actions.extend(control.copy() for control in archive['action'])
    return actions


def verify_source_bindings(provenance):
    root = Path(__file__).resolve().parents[1]/'dexhand_agent'
    task_files = {
        'legacy_hammer_egg': {'legacy_hammer_egg.py', 'hammer_egg.py', 'hammer_egg_runtime.py', 'hammer_egg_evaluate.py'},
        'long_tweezers_transfer': {'long_tweezers.py', 'long_tweezers_evaluate.py'},
        'screwdriver': {'screwdriver.py', 'screwdriver_evaluate.py'},
        'two_pass_wrench': {'two_pass_wrench.py', 'two_pass_wrench_evaluate.py'},
        'scanned_screwdriver_v1': {'scanned_screwdriver.py', 'screwdriver.py', 'screwdriver_evaluate.py', 'screwdriver_reference.py'},
        'scanned_tweezers_v1': {'scanned_tweezers.py', 'long_tweezers.py', 'long_tweezers_evaluate.py',
            'scanned_tweezers_controller.py', 'scanned_tweezers_reference.py', 'scanned_tweezers_config.py',
            'scanned_tweezers_fixture.py', 'scanned_tweezers_feedback.py', 'scanned_tweezers_clearance.py'},
    }
    task = provenance.get('task')
    if task not in task_files:
        return {'matches': False, 'mismatches': [], 'missing': ['supported migration task']}
    sources = provenance.get('source_sha256', {})
    required = task_files[task] | {'runtime.py', 'scene.py', 'migration.py', 'migration_audit.py', 'vla_data.py'}
    try:
        version = qualification_version(provenance)
    except ValueError as exc:
        return {'matches': False, 'mismatches': [str(exc)], 'missing': []}
    if version == 2:
        required |= {'qualification_v2.py', 'migration_audit_v2.py', 'migration_collection.py'}
    missing = sorted(required-set(sources))
    mismatches = []
    for name, expected in sources.items():
        path = root/name
        if (Path(name).name != name or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            mismatches.append(name)
    return {'matches': not missing and not mismatches, 'missing': missing, 'mismatches': mismatches}


def verify_source_archive(path, provenance):
    item = provenance['source_archive']
    if item['path'] != 'audit/source.zip':
        raise ValueError('Invalid source archive path')
    payload = (path/item['path']).read_bytes()
    if len(payload) != item['bytes'] or hashlib.sha256(payload).hexdigest() != item['sha256']:
        raise ValueError('Source archive hash/size mismatch')
    with zipfile.ZipFile(path/item['path']) as archive:
        names = archive.namelist()
        expected = {'dexhand_agent/'+name for name in provenance['source_sha256']}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError('Source archive entries differ from unique source inventory')
        for name, sha in provenance['source_sha256'].items():
            if hashlib.sha256(archive.read('dexhand_agent/'+name)).hexdigest() != sha:
                raise ValueError('Archived source differs: '+name)


def verify(path):
    path = Path(path)
    data = validate_episode(path)
    result = {'data': data, 'accepted': False}
    if not data['valid']:
        return result
    manifest = load_episode_manifest(path)
    provenance = manifest['provenance']
    result['verifier_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        version = qualification_version(provenance)
    except ValueError as exc:
        result['error'] = str(exc)
        return result
    result['source_bindings'] = verify_source_bindings(provenance)
    if not result['source_bindings']['matches']:
        result['error'] = 'Current code differs; use the recorded frozen source/environment'
        return result
    task, seed = provenance['task'], provenance['seed']
    perturbation = provenance.get('perturbation', {})
    if version == 2:
        try:
            verify_source_archive(path, provenance)
            actions = recorded_controls(path, manifest)
            audit = verify_replay(path/'audit/physics.jsonl.gz',
                lambda: components(task, seed, perturbation, qualification_version=2)[0],
                actions, recorded_endpoints(path/'audit/physics.jsonl.gz'), provenance=provenance,
                initial_start=recorded_initial(path/manifest['chunks'][0]['path']))
            result.update(audit=audit, dynamics_replay=audit['dynamics_replay'],
                          model_matches_current_factory=audit['source_model_initialization_match'])
            result['accepted'] = bool(data['expert_qualified'] and audit['verified']
                and audit['fresh_trace_verified'] and audit['evaluation']['success']
                and audit['peak_normal_force_n'] <= 25 and audit['max_penetration_m'] <= .002)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
        return result
    make = lambda: components(task, seed, perturbation)[0]
    adapter = make()
    try:
        binary = np.empty(mujoco.mj_sizeModel(adapter.model), dtype=np.uint8)
        mujoco.mj_saveModel(adapter.model, None, binary)
        result['model_matches_current_factory'] = hashlib.sha256(binary).hexdigest() == provenance['model_binary']['sha256']
    finally:
        adapter.close()
    if not result['model_matches_current_factory']:
        result['error'] = 'Current model differs; use the recorded frozen source/environment'
        return result
    audit, endpoints = audit_physics(path/'audit/physics.jsonl.gz', make, manifest['rows']*25)
    result['audit'] = audit
    if not audit['verified']:
        return result
    actions = recorded_controls(path, manifest)
    result['dynamics_replay'] = replay_controls(make, actions, endpoints)
    result['accepted'] = bool(data['expert_qualified'] and audit['evaluation']['success']
        and audit['peak_normal_force_n'] <= 25 and audit['max_penetration_m'] <= .002
        and result['dynamics_replay']['verified']
        and result['dynamics_replay']['evaluation']['success'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify(args.episode)
    text = json.dumps(result, allow_nan=False, indent=2)
    if args.output:
        with args.output.open('x', encoding='utf8') as handle:
            handle.write(text+'\n')
    print(text)
    return 0 if result['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

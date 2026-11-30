"""Run on the remote study host: four pytest files, then deterministic native I/O.

The smoke actor only holds unchanged controls for 0.1 s and finishes. This checks
recording/replay, not a model, A/B effect, task feasibility or successful demo.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TESTS = [f'tests/test_study_{name}.py' for name in ('assets', 'runtime', 'evaluate', 'collection')]
TASK = 'marker_button_press'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')


def run_tests(output, basetemp):
    env = os.environ.copy()
    paths = [str(ROOT)]
    mesh_path = None
    if any(importlib.util.find_spec(name) is None for name in ('trimesh', 'scipy')):
        mesh_path = next((path for path in (ROOT / '.mesh_packages', ROOT.parent / '.mesh_packages') if path.is_dir()), None)
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    command = [sys.executable, '-m', 'pytest', '-q', *TESTS,
               '--junitxml', str(output / 'pytest.xml')]
    if mesh_path is not None:
        # Append after base packages: do not shadow the tested NumPy/Pytest.
        command = [sys.executable, '-c',
            'import sys; sys.path.append(sys.argv.pop(1)); import pytest; raise SystemExit(pytest.main(sys.argv[1:]))',
            str(mesh_path), *command[3:]]
    if basetemp is not None:
        # pytest may clear this directory; never hand it an existing user path.
        basetemp = Path(basetemp).resolve()
        if basetemp.exists():
            raise FileExistsError('Choose a new --pytest-basetemp; existing directory preserved')
        command.extend(['--basetemp', str(basetemp)])
    with (output / 'pytest.log').open('w', encoding='utf8') as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False, timeout=1800)
    counts = {}
    if (output / 'pytest.xml').is_file():
        suites = ET.parse(output / 'pytest.xml').getroot()
        counts = {key: sum(int(suite.get(key, 0)) for suite in suites.iter('testsuite'))
                  for key in ('tests', 'failures', 'errors', 'skipped')}
    return {'skipped': False, 'exit_code': result.returncode, 'counts': counts,
            'log': 'pytest.log', 'junit': 'pytest.xml',
            'mesh_packages_child_path': str(mesh_path) if mesh_path else None}


def smoke(output, asset_manifest, script_sha):
    sys.path.insert(0, str(ROOT))
    from dexhand_agent import study_collection as collection
    from dexhand_agent.file_backend import _write_json
    from dexhand_agent.study_runtime import read_asset_spec
    from tools.check_study import verify_episode

    selected = Path(asset_manifest).resolve()
    spec = read_asset_spec(selected, TASK)
    if spec.get('qualified') is not True:
        raise ValueError('Smoke requires an actually qualified marker cache; no override')
    actor = {'model': 'deterministic_io_smoke', 'reasoning_effort': 'none',
             'version': script_sha, 'origin': 'deterministic_io_smoke',
             'purpose': 'native file exchange and recording smoke only; no model/A/B result'}
    adapter = collection.make_adapter(TASK, 0, selected)
    try:
        model_sha = collection.digest(collection.model_bytes(adapter))
    finally:
        adapter.close()
    sources = collection.source_bindings()
    template = json.loads((ROOT / 'experiments/public-scan-value-study-v1.json').read_text(encoding='utf8'))
    contract = next(item for item in template['tasks'] if item['task_id'] == TASK)
    contract['asset_qualified'] = True
    budgets = {'online_choices': 2, 'robot_commands': 2, 'simulated_time_s': .1,
               'actor_wall_time_s': 1200., 'local_feedback_allowance': 0,
               'ik_allowance': 'none requested by deterministic smoke'}
    protocol = {'protocol_id': 'deterministic-native-io-smoke-' + script_sha[:12],
        'protocol_state': 'frozen', 'purpose': actor['purpose'], 'privacy': 'private',
        'tasks': [contract], 'budgets': budgets,
        **{key: template[key] for key in ('physical_scope', 'proposed_common_quality', 'proposed_gates')},
        'freeze': {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
            'code_revision': collection.digest(collection.canonical(sources)), 'code_file_sha256': sources,
            'compiled_model_sha256_by_task': {TASK: model_sha},
            'asset_manifest_sha256': collection.digest(selected.read_bytes()),
            'evaluator_sha256': sources['dexhand_agent/study_evaluate.py'],
            'generic_guide_sha256': collection.digest(collection.GUIDE.read_bytes()),
            'contract_sha256_by_task': {TASK: collection.digest(collection.canonical(contract))},
            'budgets_sha256': collection.digest(collection.canonical(budgets)), 'actor': actor,
            'environment': {'python': platform.python_version(), 'numpy': collection.np.__version__,
                'mujoco': collection.mujoco.__version__, 'platform': platform.platform(), 'host': platform.node()},
            'seeds_and_order': [{'task_id': TASK, 'seed': 0, 'arm': 'A', 'actor_origin': actor['origin']}]}}
    protocol_path = output / 'smoke-protocol.json'
    save(protocol_path, protocol)
    original_backend = collection.FileBackend

    class SmokeBackend(original_backend):
        """Exercise actual fresh FileBackend requests/replies with a fixed sender."""
        def decide(self, request, image_paths):
            sequence = request['sequence']
            if sequence not in (0, 1):
                raise ValueError('Smoke permits exactly hold then finish')
            action = {'operation': 'hold' if sequence == 0 else 'finish', 'targets': [],
                      'palm_target_m': None, 'palm_quat_wxyz': None, 'duration_s': .1,
                      'memory': 'Deterministic I/O smoke; unchanged controls, no task policy.'}
            step = self.work_dir / 'steps' / f'{sequence:03d}'
            stopped, sender_errors = threading.Event(), []

            def reply():
                try:
                    deadline = time.monotonic() + min(self.timeout_s, 30.)
                    while not (step / 'request.json').is_file():
                        if stopped.wait(.01):
                            return
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Native smoke request was not published')
                    fresh = json.loads((step / 'request.json').read_text(encoding='utf8'))
                    if fresh['request_id'] != request['request_id'] or fresh['action_schema'] != collection.ACTION_SCHEMA:
                        raise ValueError('Smoke sender observed mismatched request/schema')
                    if len(fresh['images']) != 2 or any(not Path(path).is_file() for path in fresh['images']):
                        raise ValueError('Fresh overview/working-view PNGs missing')
                    _write_json(step / 'reply.json', {'request_id': fresh['request_id'], 'action': action})
                except Exception as exc:
                    sender_errors.append(f'{type(exc).__name__}: {exc}')
                    if step.is_dir():
                        _write_json(step / 'reply.json', {'smoke_sender_error': sender_errors[-1]})

            sender = threading.Thread(target=reply, daemon=True)
            sender.start()
            try:
                result = super().decide(request, image_paths)
            finally:
                stopped.set()
                sender.join(timeout=1.)
            if sender_errors or sender.is_alive():
                raise RuntimeError('Deterministic smoke sender failed: ' + '; '.join(sender_errors))
            return result

    collection.FileBackend = SmokeBackend
    try:
        result = collection.collect(output / 'episode', TASK, protocol=protocol_path, arm='A',
            seed=0, max_choices=2, max_sim_s=.1, wall_s=1200., actor_context=actor,
            asset_manifest=selected)
    finally:
        collection.FileBackend = original_backend
    checked = verify_episode(output / 'episode')
    save(output / 'smoke-check.json', checked)
    ok = (result['finished'] and result['error'] is None and not result['accepted']
          and result['verification']['verified'] and checked['verified'] and not checked['accepted']
          and not checked['evaluation']['success'] and checked['raw_samples'] == 50
          and result['control_rows'] == 2 and result['choices'] == 2 and result['rejected_commands'] == 0)
    return {'ok': bool(ok), 'actor_origin': actor['origin'], 'script_sha256': script_sha,
            'collector_error': result['error'], 'collector_accepted': result['accepted'],
            'checker_verified': checked['verified'], 'checker_accepted': checked['accepted'],
            'checker_errors': checked['errors'], 'raw_samples': checked['raw_samples'],
            'control_rows': result['control_rows'], 'protocol': protocol_path.name, 'episode': 'episode'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pytest-basetemp', type=Path)
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).read_bytes()
    (output / 'study_ci.source.py').write_bytes(script)
    summary = {'kind': 'remote_deterministic_native_io_ci', 'ok': False,
               'script_sha256': hashlib.sha256(script).hexdigest(), 'host': platform.node(),
               'model_or_ab_trial': False, 'pytest': {'skipped': args.skip_tests}, 'smoke': None, 'errors': []}
    save(output / 'ci-summary.json', summary)
    for phase in (('pytest', lambda: run_tests(output, args.pytest_basetemp)),
                  ('smoke', lambda: smoke(output, args.asset_manifest, summary['script_sha256']))):
        name, run = phase
        if name == 'pytest' and args.skip_tests:
            continue
        try:
            summary[name] = run()
        except Exception as exc:
            summary['errors'].append(f'{name}: {type(exc).__name__}: {exc}')
            with (output / 'errors.log').open('a', encoding='utf8') as stream:
                traceback.print_exc(file=stream)
        save(output / 'ci-summary.json', summary)
    summary['ok'] = bool(not summary['errors'] and (args.skip_tests or summary['pytest'].get('exit_code') == 0)
                         and summary['smoke'] and summary['smoke']['ok'])
    save(output / 'ci-summary.json', summary)
    print(json.dumps(summary, separators=(',', ':'), allow_nan=False), flush=True)
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

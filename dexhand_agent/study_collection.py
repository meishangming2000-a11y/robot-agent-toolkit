"""Private native-only study recording. No reference controller is constructed."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import zipfile

import mujoco
import numpy as np
from PIL import Image

from .file_backend import FileBackend
from .migration import FixedRateAdapter
from .runtime import ACTION_SCHEMA, InvalidAction
from .study_evaluate import StudyEvaluator, TASK_TARGET_COUNTS
from .study_runtime import MANIFEST, TASK_ASSETS, StudyRuntime, read_asset_spec

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / 'experiments/public-scan-value-study-generic-guide.md'
API_GUIDE = ('Use only this goal, fresh observation, named actuators and action_schema. '
    'State-assisted simulator, not vision-only. Each action is one online decision; '
    'palm targets use the shared bounded IK. Commands are interpolated to absolute '
    'original-actuator targets at20Hz, held for25 actual500Hz ticks. '
    'Named actuator values are absolute targets in their declared ranges; omitted '
    'actuators retain their commanded targets. FF/MF/RF/LF J3 flex proximal fingers, '
    'J4 spread them, and J0 commands the sum of middle/distal angles. THJ5..THJ1 '
    'control the thumb; WRJ1/2 control the wrist. Palm poses are world-frame '
    'positions and unit wxyz quaternions; translation is bounded to0.18m/s. '
    'Read each fresh request and images in a read-only call, wait, then submit '
    'one separate reply. '
    'No runtime/evaluator/source access, references, object writes or attachments. '
    'Rejected validation consumes a choice and is reported without physics progress. '
    'Finish is an explicit choice; observation and assistance do not imply success.')
MODULES = ('__init__', 'scene', 'runtime', 'migration', 'study_runtime', 'study_evaluate',
           'study_collection', 'file_backend', 'codex_backend')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda value: value.tolist()) + '\n', encoding='utf8')


def source_files():
    return {**{f'dexhand_agent/{name}.py': ROOT / f'dexhand_agent/{name}.py' for name in MODULES},
            'tools/check_study.py': ROOT / 'tools/check_study.py'}


def source_bindings():
    return {name: digest(path.read_bytes()) for name, path in source_files().items()}


def model_bytes(adapter):
    value = np.empty(mujoco.mj_sizeModel(adapter.model), dtype=np.uint8)
    mujoco.mj_saveModel(adapter.model, None, value)
    return value.tobytes()


def asset_bindings(adapter):
    spec = adapter.runtime.asset_spec
    paths = [*[Path(spec[key]) for key in ('visual_obj', 'texture_png', 'collision_source_ply') if spec.get(key)],
             *map(Path, spec.get('collision_objs', []))]
    for folder, filename in (('franka_emika_panda', 'panda_nohand.xml'), ('shadow_hand', 'right_hand.xml')):
        paths.append(ROOT / 'assets/vendor' / folder / filename)
        paths.extend(path for path in (ROOT / 'assets/vendor' / folder / 'assets').iterdir() if path.is_file())
    return {str(path.resolve()): digest(path.read_bytes()) for path in paths}


def contacts(adapter):
    result = []
    for index, contact in enumerate(adapter.data.contact):
        force = np.zeros(6)
        mujoco.mj_contactForce(adapter.model, adapter.data, index, force)
        result.append({'geoms': [int(contact.geom1), int(contact.geom2)],
                       'force': force.tolist(), 'dist': float(contact.dist),
                       'position_m': contact.pos.tolist(),
                       'frame_world': contact.frame.tolist()})
    return result


def make_adapter(task, seed=0, manifest_path=None):
    selected = Path(manifest_path or os.environ.get('ROBOT_AGENT_STUDY_MANIFEST', MANIFEST))
    spec = read_asset_spec(selected, task)
    runtime = StudyRuntime(task, seed=seed, asset_spec=spec)
    return FixedRateAdapter(runtime, StudyEvaluator(task, runtime.physical_sample()), width=512, height=384)


def validate_protocol(path, task, sources, model_sha, max_choices, max_sim_s, wall_s, asset_manifest=None):
    if path is None:
        raise ValueError('A frozen --protocol is required')
    protocol = json.loads(Path(path).read_text(encoding='utf8'))
    if protocol['protocol_state'] != 'frozen':
        raise ValueError('Protocol is not frozen; actors must not start')
    contract = next(item for item in protocol['tasks'] if item['task_id'] == task)
    freeze, budgets = protocol['freeze'], protocol['budgets']
    expected = {'online_choices': max_choices, 'simulated_time_s': max_sim_s, 'actor_wall_time_s': wall_s}
    checks = [contract.get('asset_qualified') is True, freeze['code_file_sha256'] == sources,
        freeze['compiled_model_sha256_by_task'][task] == model_sha,
        freeze['asset_manifest_sha256'] == digest(Path(asset_manifest or MANIFEST).read_bytes()),
        freeze['evaluator_sha256'] == sources['dexhand_agent/study_evaluate.py'],
        freeze['generic_guide_sha256'] == digest(GUIDE.read_bytes()),
        freeze['contract_sha256_by_task'][task] == digest(canonical(contract)),
        freeze['budgets_sha256'] == digest(canonical(budgets)),
        all(budgets.get(key) == value for key, value in expected.items()),
        bool(freeze.get('frozen_at_utc')),
        all(freeze['actor'].get(key) for key in ('model', 'reasoning_effort', 'version'))]
    if not all(checks):
        raise ValueError('Frozen protocol source/model/asset/contract/guide/budget binding mismatch')
    return protocol


def actor_images(adapter, folder, sequence):
    cameras = ['overview']
    try:
        adapter.model.camera('work_closeup')
        cameras.append('work_closeup')
    except KeyError:
        cameras.append('front')
    paths = []
    for camera in cameras:
        path = folder / f'decision_{sequence:03d}_{camera}.png'
        Image.fromarray(adapter.runtime.render(camera, width=512, height=384)).save(path)
        paths.append(path)
    return paths


def collect(output, task, *, protocol=None, arm, seed=0, max_choices=48, max_sim_s=120.,
            wall_s=1200., actor_context=None, video=False, asset_manifest=None):
    if task not in TASK_TARGET_COUNTS or arm not in ('A', 'B'):
        raise ValueError('Unknown study task or arm')
    if max_choices < 1 or not np.isfinite([max_sim_s, wall_s]).all() or min(max_sim_s, wall_s) <= 0:
        raise ValueError('Positive finite budgets required')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('audit', 'chunks', 'student'):
        (output / name).mkdir()
    manifest = {'format': 'public_scan_study_episode_v1', 'task': task, 'seed': seed, 'arm': arm,
                'chunks': [], 'source_sha256': source_bindings(), 'asset_sha256': {},
                'model_sha256': None, 'initial_sample': None, 'schema': None,
                'budgets': {'max_choices': max_choices, 'max_sim_s': max_sim_s, 'wall_s': wall_s},
                'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                                'mujoco': mujoco.__version__, 'platform': platform.platform()},
                'usage': 'private demonstration utility study; no training or expert qualification',
                'image_cameras': {'student': 'front', 'actor_second': 'work_closeup if available; else front'}}
    decisions, rows, errors = [], [], []
    adapter = video_writer = None
    finished = False
    started, actor_wait_s, control_count, rejected = time.monotonic(), 0., 0, 0

    def flush():
        if not rows:
            return
        path = output / 'chunks' / f'{len(manifest["chunks"]):05d}.npz'
        np.savez_compressed(path, control=np.array([r[0] for r in rows], dtype=np.float64),
            joints=np.array([r[1] for r in rows], dtype=np.float64),
            endpoint=np.array([r[2] for r in rows], dtype=np.float64),
            time_s=np.array([r[3] for r in rows], dtype=np.float64),
            image=np.array([r[4] for r in rows]), image_sha256=np.array([r[5] for r in rows]))
        manifest['chunks'].append({'path': path.relative_to(output).as_posix(), 'rows': len(rows),
                                    'sha256': digest(path.read_bytes())})
        rows.clear()

    try:
        selected = Path(asset_manifest or os.environ.get('ROBOT_AGENT_STUDY_MANIFEST', MANIFEST)).resolve()
        snapshot = output / 'asset-manifest.json'
        original = output / 'audit/asset-manifest.source.json'
        original.write_bytes(selected.read_bytes())
        write_json(snapshot, {'assets': {TASK_ASSETS[task]: read_asset_spec(selected, task)}})
        manifest.update(asset_manifest_source_path=str(selected), asset_manifest_snapshot=snapshot.name,
                        asset_manifest_sha256=digest(snapshot.read_bytes()),
                        asset_manifest_original_snapshot=original.relative_to(output).as_posix(),
                        asset_manifest_source_sha256=digest(original.read_bytes()))
        adapter = make_adapter(task, seed, snapshot)
        blob = model_bytes(adapter)
        (output / 'model.mjb').write_bytes(blob)
        manifest.update(model_sha256=digest(blob), schema=adapter.schema,
            asset_sha256=asset_bindings(adapter), initial_sample=adapter.runtime.physical_sample(),
            asset_spec=adapter.runtime.asset_spec,
            physics_assumptions='Published YCB tool mass; uniform bounding-box COM/inertia; contact friction .6 assumed; declared passive spring button only.')
        frozen = validate_protocol(protocol, task, manifest['source_sha256'], manifest['model_sha256'],
                                   max_choices, max_sim_s, wall_s, original)
        context = actor_context or frozen['freeze']['actor']
        if any(context.get(key) != frozen['freeze']['actor'][key] for key in ('model', 'reasoning_effort', 'version')):
            raise ValueError('Declared actor context differs from frozen actor')
        manifest.update(protocol_sha256=digest(Path(protocol).read_bytes()) if protocol else None,
                        protocol_path=str(Path(protocol).resolve()) if protocol else None,
                        actor_context=context, protocol_id=frozen['protocol_id'], guide_sha256=digest(GUIDE.read_bytes()))
        with zipfile.ZipFile(output / 'audit/source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, path in source_files().items():
                archive.writestr(name, path.read_bytes())
        manifest['source_archive_sha256'] = digest((output / 'audit/source.zip').read_bytes())
        write_json(output / 'audit/initial_sample.json', manifest['initial_sample'])
        actor = FileBackend(output / 'actor', timeout_s=min(600., wall_s))
        if video:
            import cv2
            video_writer = cv2.VideoWriter(str(output / 'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (512, 384))
            if not video_writer.isOpened():
                raise RuntimeError('Could not open optional video')
        with gzip.open(output / 'audit/physics.jsonl.gz', 'wt', encoding='utf8', compresslevel=3) as stream:
            def retain(sample):
                record = {'time_s': sample['time_s'], 'sample': sample, 'contacts': contacts(adapter),
                    **{key: getattr(adapter.data, key).tolist() for key in
                       ('qpos', 'qvel', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'eq_active')}}
                stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
            adapter.on_tick = retain
            for sequence in range(max_choices):
                remaining = wall_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError('Episode wall budget exhausted')
                if source_bindings() != manifest['source_sha256']:
                    raise RuntimeError('Active source drift during collection')
                images = actor_images(adapter, output / 'audit', sequence)
                request = {'request_id': f'{manifest["protocol_id"]}-{output.name}-{sequence}', 'sequence': sequence,
                    'goal': next(t['workflow'] for t in frozen['tasks'] if t['task_id'] == task),
                    'physical_contract': {key: frozen.get(key) for key in
                        ('physical_scope', 'proposed_common_quality', 'proposed_gates')},
                    'api_guide': API_GUIDE, 'observation': adapter.runtime.observe(), 'action_schema': ACTION_SCHEMA,
                    'budgets': manifest['budgets'], 'generic_guide': GUIDE.read_text(encoding='utf8') if arm == 'B' else None}
                event = {'sequence': sequence, 'time_s': float(adapter.data.time), 'status': 'requested'}
                decisions.append(event)
                remaining = wall_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError('Episode wall budget exhausted during observation')
                actor.timeout_s = min(600., remaining)
                wait = time.monotonic()
                try:
                    action = actor.decide(request, images)
                finally:
                    actor_wait_s += time.monotonic() - wait
                event.update(action=action, status='received')
                if time.monotonic() - started > wall_s:
                    raise TimeoutError('Actor reply exceeded episode wall budget')
                try:
                    controls = adapter.macro_controls(action)
                except InvalidAction as exc:
                    rejected += 1
                    event.update(status='rejected', error=str(exc))
                    adapter.runtime.last_result = {'status': 'rejected', 'error': str(exc), 'time_s': float(adapter.data.time)}
                    continue
                if action['operation'] == 'finish':
                    finished = True
                    event['status'] = 'finished'
                    break
                for control in controls:
                    if control_count >= int(max_sim_s * 20) or time.monotonic() - started > wall_s:
                        raise TimeoutError('Simulation/control or wall budget exhausted')
                    image = output / 'student' / f'{control_count:06d}.png'
                    pixels = adapter.runtime.render('front', width=512, height=384)
                    Image.fromarray(pixels).save(image)
                    state, t = adapter.data.qpos[adapter._qadr].copy(), float(adapter.data.time)
                    try:
                        adapter.step(control)
                    finally:
                        rows.append((control.copy(), state, np.r_[adapter.data.qpos, adapter.data.qvel],
                                     t, image.relative_to(output).as_posix(), digest(image.read_bytes())))
                        control_count += 1
                    if len(rows) >= 128:
                        flush()
                    if video_writer is not None and control_count % 2 == 0:
                        video_writer.write(pixels[:, :, ::-1])
                event['status'] = 'completed'
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        if decisions and decisions[-1]['status'] not in ('completed', 'rejected', 'finished'):
            decisions[-1].update(status='error', error=errors[-1])
    finally:
        for cleanup in ([video_writer.release] if video_writer is not None else []) + ([adapter.close] if adapter is not None else []) + [flush]:
            try:
                cleanup()
            except Exception as exc:
                errors.append(f'Cleanup {type(exc).__name__}: {exc}')
    summary = {'accepted': False, 'finished': finished, 'truncated': not finished, 'choices': len(decisions),
               'commands': sum('action' in event for event in decisions), 'commands_include_finish': True,
               'rejected_commands': rejected, 'control_rows': control_count,
               'physics_ticks': adapter.physics_ticks if adapter else 0, 'error': '; '.join(errors) or None,
               'actor_wait_s': actor_wait_s, 'collection_wall_s': time.monotonic() - started,
               'tokens': None, 'actual_ik_calls': None, 'assistance_cpu_s': None,
               'palm_pose_requests': sum(bool(d.get('action', {}).get('palm_target_m') is not None or
                   d.get('action', {}).get('palm_quat_wxyz') is not None) for d in decisions)}
    manifest['outcome'] = summary
    write_json(output / 'audit/decisions.json', decisions)
    manifest['decisions_sha256'] = digest((output / 'audit/decisions.json').read_bytes())
    manifest['physics_sha256'] = digest((output / 'audit/physics.jsonl.gz').read_bytes()) if (output / 'audit/physics.jsonl.gz').exists() else None
    write_json(output / 'manifest.json', manifest)
    from tools.check_study import verify_episode
    verification = verify_episode(output)
    summary['verification'] = verification
    summary['accepted'] = bool(not errors and verification['accepted'])
    write_json(output / 'summary.json', summary)
    manifest['outcome'] = summary
    write_json(output / 'manifest.json', manifest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASK_TARGET_COUNTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-choices', type=int, default=48)
    parser.add_argument('--max-sim-s', type=float, default=120.)
    parser.add_argument('--wall-s', type=float, default=1200.)
    parser.add_argument('--actor-context', type=Path)
    parser.add_argument('--asset-manifest', type=Path)
    parser.add_argument('--video', action='store_true')
    args = vars(parser.parse_args())
    if args['actor_context']:
        args['actor_context'] = json.loads(args['actor_context'].read_text(encoding='utf8'))
    print(json.dumps(collect(**args), allow_nan=False))


if __name__ == '__main__':
    main()

"""Collect private, qualified tool demonstrations without launching training.

Engineering and online controllers share the exact held-control dynamics path.
Student rows contain camera/state/language; detailed simulator truth is audit.
"""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile

import mujoco
import numpy as np
from PIL import Image

from .migration import FixedRateAdapter
from .migration_audit_v2 import physical_record, recorded_initial, state_snapshot, verify_replay
from .qualification_v2 import ATOL, METHOD, TASK_PROTOCOLS, initial_conditions, make_evaluator
from .runtime import ACTION_SCHEMA, InvalidAction
from .vla_data import SPLITS, StreamingEpisodeWriter, validate_episode


TASKS = ('legacy_hammer_egg', 'long_tweezers_transfer', 'two_pass_wrench', 'screwdriver',
         'scanned_screwdriver_v1', 'scanned_tweezers_v1')
INSTRUCTIONS = {
    'legacy_hammer_egg': '握住510克锤子的柄，锤头朝拇指和食指侧；悬空保持2秒，用锤头击碎鸡蛋，持锤撤离并保持。',
    'long_tweezers_transfer': '拿起200毫米薄片镊子，用两个尖端夹起小物体，悬空搬运至托盘，释放并持镊撤离。',
    'two_pass_wrench': '握住252克扳手，悬空保持，接合被动制动螺母；分两次顺时针转动至少60度，每次撤离并保持已转角度。',
    'screwdriver': '拿起97克一字螺丝刀，用刀尖压入带制动的槽形转子并顺时针转动至少60度，撤离后保持转角。',
    'scanned_screwdriver_v1': '从起始支架拿起真实扫描一字螺丝刀，用刀尖压入匹配的槽形转子，带载顺时针转动至少60度，持刀撤离并保持。',
    'scanned_tweezers_v1': '拿起真实扫描外形的弹性镊子，用两个尖端夹起小物体，搬运至托盘后释放，并持镊撤离。',
}


def safe_json(value):
    """Retain invalid audit numbers as null without losing raw NPZ failure state."""
    if isinstance(value, dict): return {str(k):safe_json(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe_json(v) for v in value]
    if isinstance(value, np.ndarray): return safe_json(value.tolist())
    if isinstance(value, np.generic): return safe_json(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def components(task, seed=0, perturbation=None, *, qualification_version=1):
    if type(qualification_version) is not int or qualification_version not in (1, 2):
        raise ValueError('Unsupported qualification version')
    if task == 'legacy_hammer_egg':
        from .legacy_hammer_egg import LegacyHammerEggRuntime, LegacyHammerEggEvaluator, LegacyHammerEggTeacher
        runtime = LegacyHammerEggRuntime(seed, perturbation)
        evaluator = LegacyHammerEggEvaluator(runtime.initial_height_m)
        reference = LegacyHammerEggTeacher()
    elif task == 'long_tweezers_transfer':
        from .long_tweezers import LongTweezersRuntime, LongTweezersReference
        from .long_tweezers_evaluate import LongTweezersEvaluator
        runtime = LongTweezersRuntime(seed, perturbation)
        evaluator = LongTweezersEvaluator(runtime.initial_height_m, runtime.initial_object_height_m,
                                         runtime.initial_object_position_m, runtime.initial_sample)
        reference = LongTweezersReference()
    elif task == 'screwdriver':
        from .screwdriver import ScrewdriverRuntime
        from .screwdriver_evaluate import ScrewdriverEvaluator
        from .screwdriver_reference import ScrewdriverReference
        runtime = ScrewdriverRuntime(seed, perturbation)
        evaluator = ScrewdriverEvaluator(runtime.initial_height_m, runtime.initial_rotor_angle_rad)
        reference = ScrewdriverReference()
    elif task == 'two_pass_wrench':
        from .two_pass_wrench import TwoPassWrenchRuntime, TwoPassWrenchReference
        from .two_pass_wrench_evaluate import TwoPassWrenchEvaluator
        runtime = TwoPassWrenchRuntime(seed, perturbation)
        evaluator = TwoPassWrenchEvaluator(runtime.initial_height_m, runtime.initial_nut_angle_rad)
        reference = TwoPassWrenchReference()
    elif task == 'scanned_screwdriver_v1':
        from .scanned_screwdriver import make_components
        runtime, evaluator, reference = make_components(seed, perturbation)
    elif task == 'scanned_tweezers_v1':
        from .scanned_tweezers import make_components
        runtime, evaluator, reference = make_components(seed, perturbation)
    else:
        raise ValueError('Unknown migration task: '+task)
    if qualification_version == 2 and not getattr(reference, 'preserve_factory_evaluator', False):
        evaluator = make_evaluator(task, runtime)
    if task == 'scanned_tweezers_v1':
        return FixedRateAdapter(runtime, evaluator, width=384, height=384), reference
    return FixedRateAdapter(runtime, evaluator), reference


def descriptor(path, root):
    return {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def collect(output, task, *, backend='reference', seed=0, perturbation=None,
            max_decisions=None, max_control_steps=None, video=False, split='development'):
    if split not in SPLITS:
        raise ValueError('Unsupported data split')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if backend not in ('reference', 'native'):
        raise ValueError('Backend must be reference or native')
    adapter = writer = reference = video_writer = renderer = actor = None
    audit_context, audit_entered = None, False
    actions, endpoints, decisions, errors = [], [], [], []
    error, error_phase, finished, rejected, retained_raw = None, None, False, 0, 0
    evaluation = {'task_id': task, 'success': False}
    independent = {'verified': False, 'fresh_trace_verified': False, 'samples': 0,
                   'errors': ['Verification not run'], 'evaluation': {'success': False}}
    replay = {'verified': False, 'evaluation': {'success': False}}
    source_root = Path(__file__).parent
    sources, provenance = {}, {}
    phase = 'components'

    def fail(stage, exc):
        nonlocal error, error_phase
        message = f'{type(exc).__name__}: {exc}'
        errors.append({'phase': stage, 'error': message})
        if error is None:
            error, error_phase = message, stage

    def failure_result():
        # A pre-existing target is never claimed or modified. If writer setup
        # failed after directory creation, preserve the partial files without
        # claiming ownership of an output that could have raced our preflight.
        receipt = None
        try:
            if writer is not None or not output.exists():
                if not output.exists():
                    output.mkdir(parents=True, exist_ok=False)
                with (output/'failure.json').open('x', encoding='utf8') as handle:
                    json.dump({'accepted': False, 'phase': error_phase, 'error': error,
                               'errors': errors, 'complete_manifest_saved': (output/'manifest.json').is_file()}, handle, indent=2)
                receipt = 'failure.json'
        except OSError as exc:
            errors.append({'phase': 'failure_receipt', 'error': str(exc)})
        return {'accepted': False, 'validation': {'valid': False, 'expert_qualified': False,
                'errors': errors}, 'summary': {'task_success': False, 'expert_qualified': False,
                'error': error, 'error_phase': error_phase, 'errors': errors,
                'complete_manifest_saved': (output/'manifest.json').is_file(), 'failure_receipt': receipt}}

    try:
        adapter, reference = components(task, seed, perturbation, qualification_version=2)
        engineering = reference if backend=='reference' else None
        decision_limit = getattr(engineering, 'collection_decision_limit', None)
        control_limit = getattr(engineering, 'collection_control_limit', None)
        max_decisions = (decision_limit or 400) if max_decisions is None else max_decisions
        max_control_steps = (control_limit or 2400) if max_control_steps is None else max_control_steps
        if type(max_decisions) is not int or max_decisions<=0 or type(max_control_steps) is not int or max_control_steps<=0:
            raise ValueError('Collection budgets must be positive integers')
        if decision_limit is not None: max_decisions = min(max_decisions,decision_limit)
        if control_limit is not None: max_control_steps = min(max_control_steps,control_limit)
        phase = 'model_serialization'
        model_bytes = np.empty(mujoco.mj_sizeModel(adapter.model), dtype=np.uint8)
        mujoco.mj_saveModel(adapter.model, None, model_bytes)
        phase = 'source_archive'
        # Complete package inventory: hashes and unique ZIP entries use the
        # exact same bytes, including imports performed later by a backend.
        package = {p.name: p.read_bytes() for p in sorted(source_root.glob('*.py'))}
        sources = {name: hashlib.sha256(data).hexdigest() for name, data in package.items()}
        revision = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as frozen:
            for name, data in package.items():
                frozen.writestr('dexhand_agent/'+name, data)
        source_archive = archive.getvalue()
        provenance = {'task': task, 'seed': seed, 'split': split,
            'instruction': INSTRUCTIONS[task], 'robot_id': adapter.schema['robot_id'],
            'source_sha256': sources, 'perturbation': perturbation or {},
            'environment': {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                            'numpy': np.__version__, 'platform': platform.system()},
            'source_archive': {'path': 'audit/source.zip', 'bytes': len(source_archive),
                               'sha256': hashlib.sha256(source_archive).hexdigest()},
            'teacher': {'kind': 'agent_tuned_engineering_reference' if backend == 'reference' else 'online_codex_agent',
                'revision': revision, 'controller_origin': 'engineering_program' if backend == 'reference' else 'online_model',
                'observation_mode': 'privileged_simulator_feedback'},
            'model_binary': {'file': 'model.mjb', 'bytes': int(model_bytes.size),
                             'sha256': hashlib.sha256(model_bytes).hexdigest()},
            'qualification': {'version': 2, 'task_protocol_version': TASK_PROTOCOLS[task],
                'replay_method': METHOD, 'numeric_atol': ATOL, 'numeric_rtol': 0,
                'initial_conditions': initial_conditions(task, adapter.runtime),
                'initial_state': state_snapshot(adapter)}}
        if task in ('scanned_screwdriver_v1', 'scanned_tweezers_v1'):
            provenance['asset_provenance'] = adapter.runtime.asset_provenance
        phase = 'writer_setup'
        writer = StreamingEpisodeWriter(output, adapter.schema, provenance)
        (output/'model.mjb').write_bytes(model_bytes.tobytes())
        (output/'audit').mkdir()
        (output/'audit/source.zip').write_bytes(source_archive)
        if backend == 'native':
            from .file_backend import FileBackend
            actor = FileBackend(output/'actor', timeout_s=600)
        phase = 'collection'
        audit_context = gzip.open(output/'audit/physics.jsonl.gz', 'xt', encoding='utf8', compresslevel=3)
        audit = audit_context.__enter__()
        audit_entered = True
        if video:
            import cv2
            video_writer = cv2.VideoWriter(str(output/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (960, 720))
            if not video_writer.isOpened():
                raise RuntimeError('Could not open demonstration video')
            renderer = mujoco.Renderer(adapter.model, height=720, width=960)
        def retain(sample):
            nonlocal retained_raw
            audit.write(json.dumps(physical_record(adapter, sample), allow_nan=False,
                                   separators=(',', ':'))+'\n')
            retained_raw += 1
            if engineering is not None and hasattr(engineering, 'on_native_sample'):
                engineering.on_native_sample(adapter, sample)
        adapter.on_tick = retain
        for sequence in range(max_decisions):
            observation = adapter.runtime.observe()
            if actor:
                image_path = output/'audit'/f'decision_{sequence:03d}.png'
                # Independent renderer avoids changing the student's image size.
                if renderer is None:
                    renderer = mujoco.Renderer(adapter.model, height=720, width=960)
                renderer.update_scene(adapter.data, camera='overview')
                Image.fromarray(renderer.render()).save(image_path)
                action = actor.decide({'request_id': f'{revision[:12]}-{sequence}', 'sequence': sequence,
                    'goal': INSTRUCTIONS[task], 'observation': observation, 'action_schema': ACTION_SCHEMA}, [image_path])
            else:
                action = reference.decide(observation)
            decisions.append({'sequence': sequence, 'time_s': float(adapter.data.time),
                              'observation': observation, 'action': action})
            if engineering is not None and hasattr(engineering, 'validate_action'):
                engineering.validate_action(adapter.runtime, action)
            targets = adapter.macro_controls(action)
            if len(actions)+len(targets)>max_control_steps:
                raise RuntimeError('Declared control-step budget would be exceeded')
            if action['operation'] == 'finish':
                finished = True
                break
            for target in targets:
                if len(actions) >= max_control_steps:
                    raise RuntimeError('Declared control-step budget exhausted')
                metadata = {'decision': sequence, 'memory': action.get('memory', '')}
                if engineering is not None and hasattr(engineering, 'refine_control'):
                    target, refinement = engineering.refine_control(adapter.runtime.observe(), target, action)
                    metadata['refinement'] = refinement
                writer.record_step(adapter, target, metadata)
                actions.append(target.copy())
                endpoints.append(np.r_[adapter.data.qpos, adapter.data.qvel])
                if engineering is not None and hasattr(engineering, 'check_after_control'):
                    engineering.check_after_control(adapter, action)
                if video_writer and len(actions) % 2 == 0:
                    renderer.update_scene(adapter.data, camera='overview')
                    video_writer.write(renderer.render()[:, :, ::-1])
            print(json.dumps({'decision': sequence, 'time_s': float(adapter.data.time),
                              'memory': action.get('memory', ''), 'evaluation': adapter.evaluator.summary()}, ensure_ascii=True), flush=True)
    except Exception as exc:
        rejected += int(isinstance(exc, InvalidAction))
        fail(phase, exc)
    finally:
        # Preserve raw actual state before any observation/JSON/finalization can fail.
        if adapter is not None and writer is not None:
            try:
                np.savez_compressed(output/'audit/final_native_state.npz',
                    time_s=np.asarray(float(adapter.data.time)), qpos=adapter.data.qpos.copy(),
                    qvel=adapter.data.qvel.copy(), ctrl=adapter.data.ctrl.copy())
            except Exception as exc:
                fail('raw_final_state', exc)
        # Record a collection failure before audit teardown can replace it.
        if audit_context is not None:
            try:
                if audit_entered:
                    audit_context.__exit__(None, None, None)
                else:
                    audit_context.close()
            except Exception as exc:
                fail('audit_close', exc)
        if adapter is not None:
            try:
                evaluation = adapter.evaluator.summary()
            except Exception as exc:
                fail('evaluation_summary', exc)
        for name, resource, close_method in [('video_close', video_writer, 'release'),
                ('renderer_close', renderer, 'close'), ('adapter_close', adapter, 'close')]:
            if resource is not None:
                try:
                    getattr(resource, close_method)()
                except Exception as exc:
                    fail(name, exc)
    if writer is None:
        return failure_result()
    complete = (adapter.quality_complete and adapter.time_advance_complete
                and adapter.physics_ticks == len(actions)*25 == retained_raw
                and writer._incomplete is None)
    try:
        writer._flush()
        if complete and finished and not error and not rejected and actions:
            independent = verify_replay(output/'audit/physics.jsonl.gz',
                lambda: components(task, seed, perturbation, qualification_version=2)[0],
                actions, endpoints, provenance=provenance,
                initial_start=recorded_initial(output/'chunks/000000.npz'))
            replay = independent['dynamics_replay']
    except Exception as exc:
        fail('fresh_replay', exc)
    try:
        source_unchanged = bool(sources) and all((source_root/name).is_file()
            and hashlib.sha256((source_root/name).read_bytes()).hexdigest() == value
            for name, value in sources.items())
    except OSError as exc:
        source_unchanged = False
        fail('source_verification', exc)
    qualified = bool(finished and not error and not rejected and evaluation['success'] and complete
        and replay['verified'] and replay['evaluation']['success'] and independent['verified']
        and independent['evaluation']['success'] and source_unchanged
        and adapter.peak_force_n <= 25 and adapter.max_penetration_m <= .002)
    summary = {'task_success': bool(evaluation['success']), 'expert_qualified': qualified,
        'collection_budgets': {'outer_decisions': max_decisions, 'control_rows': max_control_steps},
        'finished': finished, 'terminal_stable': bool(evaluation['success']),
        'valid_finish': bool(finished and not error and not rejected), 'error': error,
        'error_phase': error_phase, 'errors': errors, 'rejected_actions': rejected,
        'truncated': not finished, 'original_evaluation': evaluation, 'dynamics_replay': replay,
        'independent_audit': independent, 'source_unchanged_during_collection': source_unchanged,
        'contact_quality': {'complete': complete, 'samples': adapter.physics_ticks,
            'sampled_ticks': adapter.sampled_ticks, 'retained_ticks': retained_raw,
            'retained_callback_returns': adapter.retained_ticks,
            'time_advance_complete': adapter.time_advance_complete,
            'peak_normal_force_n': adapter.peak_force_n, 'max_penetration_m': adapter.max_penetration_m}}
    try:
        physics = {**descriptor(output/'audit/physics.jsonl.gz', output),
                   'samples': retained_raw, 'source_sha256': sources}
        np.savez_compressed(output/'audit/controls.npz', controls=np.asarray(actions), endpoints=np.asarray(endpoints))
        if backend=='reference' and hasattr(reference, 'audit_summary'):
            (output/'audit/controller.json').write_text(json.dumps(safe_json(reference.audit_summary()), allow_nan=False),encoding='utf8')
        (output/'audit/decisions.json').write_text(json.dumps(safe_json(decisions), ensure_ascii=False, allow_nan=False), encoding='utf8')
        manifest = writer.finalize(safe_json(summary), physics_audit=physics)
        validation = validate_episode(output)
        (output/'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf8')
        return {'accepted': bool(manifest['outcome']['accepted'] and validation['expert_qualified']),
                'validation': validation, 'summary': summary}
    except Exception as exc:
        fail('finalization', exc)
        return failure_result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('reference', 'native'), default='reference')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-decisions', type=int)
    parser.add_argument('--max-control-steps', type=int)
    args = parser.parse_args()
    print(json.dumps(collect(args.output, args.task, backend=args.backend, video=args.video, seed=args.seed,
        max_decisions=args.max_decisions, max_control_steps=args.max_control_steps), allow_nan=False))


if __name__ == '__main__':
    main()

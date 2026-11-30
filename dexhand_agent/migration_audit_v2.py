"""Source-bound fresh 500 Hz comparison using the existing control replay."""
import copy
import gzip
import hashlib
import json
import math
import platform
from pathlib import Path

import mujoco
import numpy as np

from .migration import replay_controls
from .qualification_v2 import ATOL, METHOD, initial_conditions, qualification_version

STATE_FIELDS = ('qpos', 'qvel', 'ctrl', 'act', 'mocap_pos', 'mocap_quat', 'userdata',
                'qfrc_applied', 'xfrc_applied', 'eq_active')


def state_snapshot(adapter):
    return {'time_s': float(adapter.data.time), **{
        name: np.asarray(getattr(adapter.data, name)).tolist()
        for name in STATE_FIELDS if hasattr(adapter.data, name)}}


def physical_record(adapter, sample):
    contacts = getattr(adapter.runtime, 'tick_contacts', None)
    if contacts is None:
        contacts = []
        for cid, contact in enumerate(adapter.data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(adapter.model, adapter.data, cid, force)
            contacts.append({'geoms': [int(contact.geom1), int(contact.geom2)],
                             'force': force.tolist(), 'dist': float(contact.dist),
                             'position_world_m': contact.pos.tolist(),
                             'frame_world': contact.frame.tolist()})
    return {**state_snapshot(adapter), 'sample': copy.deepcopy(sample),
            'contacts': copy.deepcopy(contacts)}


def compare_values(expected, actual, *, path='record', atol=ATOL):
    maximum = 0.
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or expected.keys() != actual.keys():
            raise ValueError(path+': keys differ')
        for key in actual:
            maximum = max(maximum, compare_values(expected[key], actual[key], path=path+'.'+key, atol=atol))
    elif isinstance(actual, list):
        if not isinstance(expected, list) or len(expected) != len(actual):
            raise ValueError(path+': list shape differs')
        for i, (a, b) in enumerate(zip(expected, actual)):
            maximum = max(maximum, compare_values(a, b, path=f'{path}[{i}]', atol=atol))
    elif isinstance(actual, bool) or actual is None or isinstance(actual, str):
        if type(expected) is not type(actual) or expected != actual:
            raise ValueError(path+': value differs')
    elif type(actual) is int:
        if type(expected) is not int or expected != actual:
            raise ValueError(path+': integer value differs')
    elif isinstance(actual, float):
        if (type(expected) not in (float, int) or not math.isfinite(expected)
                or not math.isfinite(actual) or abs(expected-actual) > atol):
            raise ValueError(path+': numeric value differs or is non-finite')
        maximum = abs(expected-actual)
    else:
        raise ValueError(path+': unsupported measured value')
    return maximum


def model_sha256(adapter):
    binary = np.empty(mujoco.mj_sizeModel(adapter.model), dtype=np.uint8)
    mujoco.mj_saveModel(adapter.model, None, binary)
    return hashlib.sha256(binary).hexdigest()


def verify_sources(provenance):
    root = Path(__file__).parent
    sources = provenance.get('source_sha256', {})
    required = {'qualification_v2.py', 'migration_audit_v2.py', 'migration_collection.py',
                'migration.py', 'runtime.py', 'scene.py', 'vla_data.py'}
    if not required <= sources.keys():
        raise ValueError('Missing qualification v2 source bindings')
    if set(sources) != {p.name for p in root.glob('*.py')}:
        raise ValueError('Incomplete or mixed qualification v2 source inventory')
    for name, expected in sources.items():
        path = root/name
        if (Path(name).name != name or not name.endswith('.py') or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError('Current source differs: '+name+'; use recorded frozen source/environment')


def recorded_initial(chunk_path):
    with np.load(chunk_path, allow_pickle=False) as chunk:
        result = {'time_s': float(chunk['time_s'][0]), **{
            key.removeprefix('privileged_start_'): chunk[key][0].tolist()
            for key in chunk.files if key.startswith('privileged_start_')}}
        if 'privileged_start_eq_active' in chunk.files:
            flags = chunk['privileged_start_eq_active'][0]
            if flags.ndim != 1 or flags.dtype != np.bool_:
                raise ValueError('Invalid archived initial eq_active: expected one-dimensional boolean flags')
            # The generic writer deliberately archives equality flags as bool;
            # MuJoCo exposes uint8. Normalize only this documented archive field.
            result['eq_active'] = flags.astype(np.uint8).tolist()
        return result


def recorded_endpoints(path):
    """Only 20 Hz endpoints accumulate; the full tick stream remains streaming."""
    result = []
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for index, line in enumerate(stream, 1):
            if index % 25 == 0:
                row = json.loads(line)
                result.append(np.r_[row['qpos'], row['qvel']])
    return result


def verify_replay(path, make_adapter, actions, endpoints, *, provenance, initial_start, atol=ATOL):
    errors, count, peak, depth, maximum = [], 0, 0., 0., 0.
    replay = {'verified': False, 'evaluation': {'success': False}}
    binding_ok = False
    try:
        if qualification_version(provenance) != 2 or atol != ATOL:
            raise ValueError('Fresh replay requires the frozen qualification v2 protocol/tolerance')
        verify_sources(provenance)
        compare_values(provenance.get('environment'), {
            'python': platform.python_version(), 'mujoco': mujoco.__version__,
            'numpy': np.__version__, 'platform': platform.system()}, path='environment')
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            def prepare():
                nonlocal binding_ok
                adapter = make_adapter()
                try:
                    if model_sha256(adapter) != provenance['model_binary']['sha256']:
                        raise ValueError('Current model differs; use recorded frozen source/environment')
                    if 'asset_provenance' in provenance:
                        compare_values(provenance['asset_provenance'], adapter.runtime.asset_provenance,
                                       path='asset_provenance')
                    declared = provenance['qualification']
                    compare_values(declared['initial_conditions'], initial_conditions(provenance['task'], adapter.runtime), path='initial_conditions')
                    fresh = state_snapshot(adapter)
                    compare_values(declared['initial_state'], fresh, path='initial_state')
                    required = {'time_s', 'qpos', 'qvel', 'ctrl'} | (set(fresh) & {
                        'act', 'mocap_pos', 'mocap_quat', 'userdata', 'qfrc_applied', 'xfrc_applied', 'eq_active'})
                    if not isinstance(initial_start, dict) or not required <= initial_start.keys():
                        raise ValueError('First complete row lacks raw initial state')
                    for key, value in initial_start.items():
                        if key not in fresh:
                            raise ValueError('Unexpected initial state field: '+key)
                        compare_values(value, fresh[key], path='first_start.'+key)
                    binding_ok = True
                    previous = fresh['time_s']
                    def compare_tick(sample):
                        nonlocal count, peak, depth, previous, maximum
                        line = stream.readline(1024*1024+1)
                        if not line or len(line) > 1024*1024:
                            raise ValueError(f'tick {count+1}: missing or oversized raw record')
                        expected = json.loads(line)
                        actual = physical_record(adapter, sample)
                        if abs(actual['time_s']-previous-.002) > ATOL:
                            raise ValueError(f'tick {count+1}: non-500Hz time')
                        maximum = max(maximum, compare_values(expected, actual, path=f'tick[{count+1}]'))
                        compare_values(np.asarray(actions[count//25], dtype=np.float64).tolist(),
                                       actual['ctrl'], path=f'tick[{count+1}].held_control')
                        for name in ('qfrc_applied', 'xfrc_applied'):
                            if np.any(np.asarray(actual[name])):
                                raise ValueError('Unapproved applied object/robot force')
                        for contact in actual['contacts']:
                            if (len(contact['geoms']) != 2 or any(type(g) is not int for g in contact['geoms'])
                                    or len(contact['force']) != 6):
                                raise ValueError('Invalid measured contact structure')
                            peak = max(peak, contact['force'][0])
                            depth = max(depth, -contact['dist'])
                        previous = actual['time_s']
                        count += 1
                    adapter.on_tick = compare_tick
                    return adapter
                except Exception as primary:
                    try:
                        adapter.close()
                    except Exception as exc:
                        primary.add_note('Replay preparation close failed: '+str(exc))
                    raise
            replay = replay_controls(prepare, actions, endpoints, atol=atol)
            if stream.read(1):
                raise ValueError('Extra raw records after final control')
        if count != len(actions)*25 or not count:
            raise ValueError('Fresh replay sample count mismatch')
        if not replay['verified']:
            raise ValueError('Fresh replay endpoint mismatch')
        verify_sources(provenance)
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        errors.extend(getattr(exc, '__notes__', []))
    verified = bool(not errors and count == len(actions)*25 and count)
    return {'verified': verified, 'fresh_trace_verified': verified, 'method': METHOD,
            'source_model_initialization_match': binding_ok, 'errors': errors, 'samples': count,
            'max_matched_tick_numeric_error': maximum,
            'peak_normal_force_n': peak, 'max_penetration_m': depth,
            'evaluation': replay['evaluation'], 'dynamics_replay': replay}

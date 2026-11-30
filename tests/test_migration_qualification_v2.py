"""Pure integrating fakes; never construct a MuJoCo model or step MuJoCo."""
from types import SimpleNamespace

import numpy as np
import pytest

from dexhand_agent.migration import FixedRateAdapter


class Evaluator:
    def __init__(self, fail_tick=None):
        self.samples = 0
        self.fail_tick = fail_tick

    def update(self, sample):
        self.samples += 1
        if self.samples == self.fail_tick:
            raise RuntimeError('evaluation failed')

    def summary(self):
        return {'task_id': 'screwdriver', 'protocol_version': 2, 'success': False}


class Runtime:
    def __init__(self, failure=None):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), nu=27,
            actuator_ctrlrange=np.array([[-1., 1.]] * 27),
            joint=lambda name: SimpleNamespace(qposadr=[int(name[1:])]))
        self.data = SimpleNamespace(time=0., qpos=np.zeros(31), qvel=np.zeros(31),
            ctrl=np.zeros(27), qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((1, 6)),
            eq_active=np.array([1], dtype=np.uint8), act=np.zeros(0), mocap_pos=np.zeros((0, 3)),
            mocap_quat=np.zeros((0, 4)), userdata=np.zeros(0), contact=[])
        self.actuator_ids = {f'a{i}': i for i in range(27)}
        self.failure = failure
        self.closed = 0
        self.initial_height_m = 0.
        self.initial_rotor_angle_rad = 0.
        self.initial_nut_angle_rad = 0.
        self.initial_object_height_m = 0.
        self.initial_object_position_m = [0., 0., 0.]
        self.initial_sample = {'time_s': 0.}
        self.tick_contacts = []

    def robot_observation(self):
        return {'joints_rad': {f'j{i}': 0. for i in range(31)}}

    def _physics_step(self):
        if self.failure == 'before':
            raise RuntimeError('before step')
        self.data.time += .002
        self.data.qpos[:27] += self.data.ctrl * .002
        if self.failure == 'after':
            raise RuntimeError('after step')

    def physical_sample(self):
        return {'time_s': self.data.time, 'max_contact_force_n': 1., 'max_penetration_m': .0001}

    def close(self):
        self.closed += 1

    def render(self, *args, **kwargs):
        return np.zeros((8, 10, 3), dtype=np.uint8)

    def observe(self):
        return {'time_s': self.data.time}

    def _validate(self, action):
        return action['operation'], .05, np.full(27, .2)


@pytest.fixture(autouse=True)
def no_real_mujoco(monkeypatch):
    import mujoco
    monkeypatch.setattr(mujoco, 'mj_forward', lambda *args: None)
    def forbidden(*args, **kwargs):
        raise AssertionError('Real MuJoCo construction/step is forbidden in pure tests')
    monkeypatch.setattr(mujoco, 'MjModel', forbidden)
    monkeypatch.setattr(mujoco, 'MjData', forbidden)
    monkeypatch.setattr(mujoco, 'mj_step', forbidden)


@pytest.mark.parametrize('failure,expected', [('before', 0), ('after', 1)])
def test_counts_observed_advance_even_if_runtime_raises(failure, expected):
    adapter = FixedRateAdapter(Runtime(failure), Evaluator())
    retained = []
    adapter.on_tick = retained.append
    with pytest.raises(RuntimeError, match=f'{failure} step'):
        adapter.step(np.zeros(27))
    assert adapter.physics_ticks == expected
    assert retained == []
    assert adapter.quality_complete is False


def test_evaluator_failure_retains_executed_sample_before_raising():
    adapter = FixedRateAdapter(Runtime(), Evaluator(fail_tick=7))
    retained = []
    adapter.on_tick = retained.append
    with pytest.raises(RuntimeError, match='evaluation failed'):
        adapter.step(np.zeros(27))
    assert adapter.physics_ticks == 7
    assert len(retained) == 7
    assert retained[-1]['time_s'] == pytest.approx(.014)
    assert adapter.quality_complete is False


def test_callback_failure_marks_quality_incomplete_without_double_counting():
    adapter = FixedRateAdapter(Runtime(), Evaluator())
    retained = []
    def retain(sample):
        retained.append(sample)
        if len(retained) == 7:
            raise RuntimeError('recording failed')
    adapter.on_tick = retain
    with pytest.raises(RuntimeError, match='recording failed'):
        adapter.step(np.zeros(27))
    assert adapter.physics_ticks == 7
    assert len(retained) == 7
    assert adapter.quality_complete is False


def replay_fixture(tmp_path, monkeypatch):
    import gzip
    import json
    import hashlib
    import platform
    import mujoco
    from pathlib import Path
    from dexhand_agent import migration_audit_v2 as audit
    from dexhand_agent.qualification_v2 import initial_conditions, METHOD
    original = FixedRateAdapter(Runtime(), Evaluator())
    initial = audit.state_snapshot(original)
    original.runtime.tick_contacts = [{'geoms': [0, 1], 'force': [1., 0., 0., 0., 0., 0.],
        'dist': -.0001, 'position_world_m': [0., 0., 0.], 'frame_world': [1., 0., 0., 0., 1., 0., 0., 0., 1.]}]
    rows = []
    original.on_tick = lambda sample: rows.append(audit.physical_record(original, sample))
    actions = [np.full(27, .2, dtype=np.float64)]
    original.step(actions[0])
    endpoints = [np.r_[original.data.qpos, original.data.qvel]]
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(audit.__file__).parent.glob('*.py')}
    provenance = {'task': 'screwdriver', 'source_sha256': sources,
        'environment': {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                        'numpy': np.__version__, 'platform': platform.system()},
        'model_binary': {'sha256': 'model'}, 'qualification': {'version': 2,
        'task_protocol_version': 2, 'replay_method': METHOD, 'numeric_atol': 1e-8, 'numeric_rtol': 0,
        'initial_conditions': initial_conditions('screwdriver', original.runtime), 'initial_state': initial}}
    made = []
    def make():
        adapter = FixedRateAdapter(Runtime(), Evaluator())
        adapter.runtime.tick_contacts = original.runtime.tick_contacts
        made.append(adapter)
        return adapter
    monkeypatch.setattr(audit, 'model_sha256', lambda adapter: 'model')
    path = tmp_path/'physics.jsonl.gz'
    def write():
        with gzip.open(path, 'wt', encoding='utf8') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')
    def run(start=None):
        write()
        return audit.verify_replay(path, make, actions, endpoints, provenance=provenance,
                                   initial_start=initial if start is None else start)
    return rows, initial, provenance, made, run


def test_one_fresh_reset_can_verify_a_failed_task_without_accepting_it(tmp_path, monkeypatch):
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    result = run()
    assert result['verified'], result
    assert result['evaluation']['success'] is False
    assert len(made) == 1 and made[0].physics_ticks == 25 and made[0].runtime.closed == 1
    assert result['samples'] == 25


@pytest.mark.parametrize('field', ['qpos', 'qvel', 'ctrl', 'sample', 'contacts', 'eq_active'])
def test_mid_tick_corruption_cannot_hide_behind_unchanged_endpoints(tmp_path, monkeypatch, field):
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    if field == 'sample': rows[6][field]['max_contact_force_n'] += .01
    elif field == 'contacts': rows[6][field][0]['frame_world'][0] += .01
    elif field == 'eq_active': rows[6][field][0] = False
    else: rows[6][field][0] += .01
    result = run()
    assert not result['verified']
    assert 'tick[7].'+field in result['errors'][0]
    assert made[0].runtime.closed == 1


@pytest.mark.parametrize('field', ['qpos', 'qvel', 'ctrl', 'act', 'mocap_pos', 'userdata'])
def test_initial_only_tamper_is_rejected_before_first_control(tmp_path, monkeypatch, field):
    import copy
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    damaged = copy.deepcopy(initial)
    if damaged[field]: damaged[field][0] += .01
    else: damaged[field] = [1.]
    result = run(damaged)
    assert not result['verified'] and 'first_start.'+field in result['errors'][0]
    assert made[0].physics_ticks == 0 and made[0].runtime.closed == 1


def test_hammer_uint8_runtime_matches_actual_writer_boolean_initial_archive(tmp_path, monkeypatch):
    import copy
    from dexhand_agent.migration_audit_v2 import recorded_initial
    from dexhand_agent.vla_data import StreamingEpisodeWriter
    monkeypatch.setattr(Evaluator, 'summary', lambda self: {
        'task_id': 'legacy_hammer_egg', 'protocol_version': 1, 'success': False})
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    provenance['task'] = 'legacy_hammer_egg'
    provenance['qualification']['task_protocol_version'] = 1
    provenance['qualification']['initial_conditions'] = {'initial_height_m': 0.}
    adapter = FixedRateAdapter(Runtime(), Evaluator())
    assert adapter.data.eq_active.dtype == np.uint8
    lineage = copy.deepcopy(provenance)
    lineage.update(seed=0, split='development', instruction='pure hammer archive interface',
        robot_id=adapter.schema['robot_id'], teacher={'kind': 'existing_engineering_reference', 'revision': 'a'*64},
        model_binary={'file': 'model.mjb', 'bytes': 1, 'sha256': 'a'*64})
    writer = StreamingEpisodeWriter(tmp_path/'writer', adapter.schema, lineage)
    writer.record_step(adapter, np.full(27, .2))
    writer._flush()
    chunk = tmp_path/'writer/chunks/000000.npz'
    with np.load(chunk, allow_pickle=False) as archive:
        assert archive['privileged_start_eq_active'].dtype == np.bool_
        assert archive['privileged_start_eq_active'][0].tolist() == [True]
    start = recorded_initial(chunk)
    result = run(start)
    assert result['verified'], result
    assert start['eq_active'] == [1] and type(start['eq_active'][0]) is int
    start['eq_active'][0] = 0
    assert not run(start)['verified']  # first-row seam flags remain bound


@pytest.mark.parametrize('flags', [np.array([1.]), np.array([1], dtype=np.uint8),
                                   np.array([2], dtype=np.int64), np.array([[True]])])
def test_initial_archive_rejects_non_boolean_or_wrong_rank_equality_flags(tmp_path, flags):
    from dexhand_agent.migration_audit_v2 import recorded_initial
    path = tmp_path/'invalid.npz'
    np.savez_compressed(path, time_s=np.array([0.]), privileged_start_eq_active=np.array([flags]))
    with pytest.raises(ValueError, match='archived initial eq_active'):
        recorded_initial(path)


def test_first_start_equality_omission_is_rejected_before_control(tmp_path, monkeypatch):
    import copy
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    provenance['task'] = 'legacy_hammer_egg'
    provenance['qualification']['task_protocol_version'] = 1
    provenance['qualification']['initial_conditions'] = {'initial_height_m': 0.}
    missing = copy.deepcopy(initial)
    missing.pop('eq_active')
    result = run(missing)
    assert result['verified'] is False
    assert made[0].physics_ticks == 0
    assert 'initial state' in result['errors'][0]


def test_v2_marker_cannot_be_downgraded_by_removing_named_v2_sources():
    import hashlib
    from pathlib import Path
    from dexhand_agent import qualification_v2
    from tools.check_migration import verify_source_bindings
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(qualification_v2.__file__).parent.glob('*.py')}
    for name in ('qualification_v2.py', 'migration_audit_v2.py'):
        sources.pop(name)
    provenance = {'task': 'screwdriver', 'source_sha256': sources}
    with pytest.raises(ValueError, match='[vV]2'):
        qualification_v2.qualification_version(provenance)
    assert verify_source_bindings(provenance)['matches'] is False
    assert qualification_v2.qualification_version({**provenance, 'task': 'hammer_button'}) == 1


@pytest.mark.parametrize('damage', ['missing', 'extra', 'nonfinite'])
def test_stream_shape_and_finiteness_are_required(tmp_path, monkeypatch, damage):
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    if damage == 'missing': rows.pop()
    if damage == 'extra': rows.append(rows[-1])
    if damage == 'nonfinite': rows[6]['qpos'][0] = float('nan')
    assert not run()['verified']


def test_cached_empty_contacts_are_not_replaced_by_forward_contacts(monkeypatch):
    from dexhand_agent.migration_audit_v2 import physical_record
    adapter = FixedRateAdapter(Runtime(), Evaluator())
    adapter.data.contact = [object()]
    import mujoco
    monkeypatch.setattr(mujoco, 'mj_contactForce', lambda *args: pytest.fail('cached contacts replaced'))
    assert physical_record(adapter, adapter.runtime.physical_sample())['contacts'] == []


def test_fallback_contacts_retain_solver_world_position_and_frame(monkeypatch):
    import mujoco
    from dexhand_agent.migration_audit_v2 import physical_record
    adapter = FixedRateAdapter(Runtime(), Evaluator())
    del adapter.runtime.tick_contacts
    contact = SimpleNamespace(geom1=0, geom2=1, dist=-.0001,
        pos=np.array([.1, .2, .3]), frame=np.eye(3).reshape(9))
    adapter.data.contact = [contact]
    monkeypatch.setattr(mujoco, 'mj_contactForce', lambda model, data, cid, force: force.fill(1.))
    measured = physical_record(adapter, adapter.runtime.physical_sample())['contacts'][0]
    assert measured['position_world_m'] == [.1, .2, .3]
    assert measured['frame_world'] == np.eye(3).reshape(9).tolist()


def test_omitted_task_source_binding_rejected_before_runtime(tmp_path, monkeypatch):
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    provenance['source_sha256'].pop('screwdriver_reference.py')
    result = run()
    assert result['verified'] is False
    assert made == []
    assert 'source inventory' in result['errors'][0]


@pytest.mark.parametrize('field', ['geom_id', 'eq_active'])
def test_discrete_ids_and_equality_require_exact_integer_type(tmp_path, monkeypatch, field):
    rows, initial, provenance, made, run = replay_fixture(tmp_path, monkeypatch)
    if field == 'geom_id': rows[6]['contacts'][0]['geoms'][1] = 1.+1e-10
    else: rows[6]['eq_active'][0] = 1.+1e-10
    result = run()
    assert result['verified'] is False
    assert 'integer value differs' in result['errors'][0]


def test_strict_classes_match_frozen_ast_without_threshold_changes():
    import ast
    from pathlib import Path
    from dexhand_agent import qualification_v2
    root = Path(__file__).parents[1]
    old = ast.parse((root/'tests/fixtures/strict_evaluate_v2.py').read_text(encoding='utf8'))
    new = ast.parse(Path(qualification_v2.__file__).read_text(encoding='utf8'))
    classes = lambda tree: {n.name: ast.dump(n, include_attributes=False) for n in tree.body if isinstance(n, ast.ClassDef)}
    assert classes(old) == classes(new)


def collector_fixture(monkeypatch, *, evaluate_error=False, summary_error=False, close_error=False, eq_flags=None):
    import mujoco
    from dexhand_agent import migration_collection as collection
    made = []
    class Reference:
        def __init__(self): self.calls = 0
        def decide(self, observation):
            self.calls += 1
            return {'operation': 'move' if self.calls == 1 else 'finish', 'memory': 'pure test'}
    def make(*args, **kwargs):
        adapter = FixedRateAdapter(Runtime(), Evaluator(fail_tick=7 if evaluate_error else None))
        if eq_flags is not None:
            adapter.data.eq_active = np.array(eq_flags, dtype=np.uint8)
        if summary_error:
            def broken_summary(): raise RuntimeError('summary failed')
            adapter.evaluator.summary = broken_summary
        if close_error:
            def broken_close():
                adapter.runtime.closed += 1
                raise RuntimeError('close failed')
            adapter.close = broken_close
        made.append(adapter)
        return adapter, Reference()
    monkeypatch.setattr(collection, 'components', make)
    monkeypatch.setattr(mujoco, 'mj_sizeModel', lambda model: 1)
    monkeypatch.setattr(mujoco, 'mj_saveModel', lambda model, path, binary: binary.fill(0))
    return collection, made


def test_collector_keeps_partial_tick_primary_error_and_secondary_failures(tmp_path, monkeypatch):
    import gzip
    import json
    collection, made = collector_fixture(monkeypatch, evaluate_error=True, summary_error=True, close_error=True)
    result = collection.collect(tmp_path/'episode', 'screwdriver')
    assert not result['accepted']
    assert result['summary']['error'] == 'RuntimeError: evaluation failed'
    assert result['summary']['error_phase'] == 'collection'
    assert {'evaluation_summary', 'adapter_close'} <= {e['phase'] for e in result['summary']['errors']}
    manifest = json.loads((tmp_path/'episode/manifest.json').read_text(encoding='utf8'))
    assert manifest['incomplete_step']['ticks'] == 7
    with gzip.open(tmp_path/'episode/audit/physics.jsonl.gz', 'rt') as stream:
        assert len(list(stream)) == 7
    assert made[0].physics_ticks == 7 and made[0].runtime.closed == 1
    assert len(made) == 1  # incomplete attempts never launch a fresh physics replay


def test_audit_close_failure_cannot_replace_controller_primary(tmp_path, monkeypatch):
    import json
    collection, made = collector_fixture(monkeypatch)
    original_components = collection.components
    def components(*args, **kwargs):
        adapter, reference = original_components(*args, **kwargs)
        original_decide = reference.decide
        def decide(observation):
            if reference.calls:
                raise RuntimeError('PRIMARY controller failure')
            return original_decide(observation)
        reference.decide = decide
        return adapter, reference
    monkeypatch.setattr(collection, 'components', components)
    original_open = collection.gzip.open
    class ClosingFault:
        def __init__(self, file): self.file = file
        def __enter__(self): return self.file.__enter__()
        def __exit__(self, kind, error, traceback):
            self.file.__exit__(kind, error, traceback)
            raise RuntimeError('SECONDARY gzip close failure') from error
    def open_audit(path, mode='rb', *args, **kwargs):
        file = original_open(path, mode, *args, **kwargs)
        return ClosingFault(file) if mode == 'xt' else file
    monkeypatch.setattr(collection.gzip, 'open', open_audit)
    path = tmp_path/'episode'
    result = collection.collect(path, 'screwdriver')
    assert not result['accepted']
    assert result['summary']['error'] == 'RuntimeError: PRIMARY controller failure'
    assert {'phase': 'audit_close', 'error': 'RuntimeError: SECONDARY gzip close failure'} in result['summary']['errors']
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    assert 'PRIMARY controller failure' in manifest['outcome']['summary']['error']
    assert manifest['rows'] == 1 and made[0].runtime.closed == 1


def test_pre_writer_setup_failure_has_exclusive_truthful_receipt(tmp_path, monkeypatch):
    import json
    collection, made = collector_fixture(monkeypatch)
    import mujoco
    def broken(*args): raise RuntimeError('model serialization failed')
    monkeypatch.setattr(mujoco, 'mj_sizeModel', broken)
    path = tmp_path/'episode'
    result = collection.collect(path, 'screwdriver')
    assert not result['accepted'] and not (path/'manifest.json').exists()
    receipt = json.loads((path/'failure.json').read_text(encoding='utf8'))
    assert receipt['phase'] == 'model_serialization' and receipt['complete_manifest_saved'] is False
    assert made[0].runtime.closed == 1
    with pytest.raises(FileExistsError): collection.collect(path, 'screwdriver')
    assert json.loads((path/'failure.json').read_text(encoding='utf8')) == receipt


def test_collector_replay_failure_still_finalizes_and_archive_matches_inventory(tmp_path, monkeypatch):
    import hashlib
    import json
    import zipfile
    collection, made = collector_fixture(monkeypatch)
    def broken(*args, **kwargs): raise RuntimeError('replay failed')
    monkeypatch.setattr(collection, 'verify_replay', broken)
    path = tmp_path/'episode'
    result = collection.collect(path, 'screwdriver')
    assert not result['accepted'] and result['summary']['error'] == 'RuntimeError: replay failed'
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    assert manifest['rows'] == 1 and manifest['provenance']['qualification']['version'] == 2
    with zipfile.ZipFile(path/'audit/source.zip') as archive:
        names = archive.namelist()
        sources = manifest['provenance']['source_sha256']
        assert len(names) == len(set(names)) == len(sources)
        for name, sha in sources.items():
            assert hashlib.sha256(archive.read('dexhand_agent/'+name)).hexdigest() == sha
    assert made[0].runtime.closed == 1


def test_collector_and_independent_checker_share_fresh_verifier(tmp_path, monkeypatch):
    collection, made = collector_fixture(monkeypatch)
    path = tmp_path/'episode'
    result = collection.collect(path, 'screwdriver')
    assert not result['accepted']  # fake evaluator truthfully reports physical failure
    assert result['summary']['independent_audit']['verified'], result
    assert result['validation']['valid'], result
    assert len(made) == 2 and all(a.runtime.closed == 1 for a in made)
    from tools import check_migration
    monkeypatch.setattr(check_migration, 'components', collection.components)
    checked = check_migration.verify(path)
    assert checked['audit']['fresh_trace_verified'], checked
    assert checked['accepted'] is False


@pytest.mark.parametrize('task', ['legacy_hammer_egg', 'long_tweezers_transfer', 'two_pass_wrench', 'screwdriver'])
def test_all_v2_migration_first_rows_bind_equality_including_empty_arrays(tmp_path, monkeypatch, task):
    from dexhand_agent.qualification_v2 import TASK_PROTOCOLS
    from dexhand_agent.migration_audit_v2 import recorded_initial
    flags = [1] if task == 'legacy_hammer_egg' else []
    collection, made = collector_fixture(monkeypatch, eq_flags=flags)
    monkeypatch.setattr(Evaluator, 'summary', lambda self: {
        'task_id': task, 'protocol_version': TASK_PROTOCOLS[task], 'success': False})
    path = tmp_path/'episode'
    result = collection.collect(path, task)
    assert result['summary']['independent_audit']['verified'], result
    assert result['validation']['valid'], result
    from dexhand_agent.vla_data import validate_episode
    assert validate_episode(path)['valid']
    from tools import check_migration
    monkeypatch.setattr(check_migration, 'components', collection.components)
    checked = check_migration.verify(path)
    assert checked['data']['valid'], checked
    assert checked['source_bindings']['matches'], checked
    assert checked['audit']['fresh_trace_verified'], checked
    assert result['accepted'] is False and checked['accepted'] is False
    chunk = path/'chunks/000000.npz'
    with np.load(chunk, allow_pickle=False) as archive:
        assert archive['privileged_start_eq_active'].dtype == np.bool_
    assert recorded_initial(chunk)['eq_active'] == flags


def test_replay_preserves_step_error_when_close_also_fails(monkeypatch):
    from dexhand_agent.migration import replay_controls
    adapter = FixedRateAdapter(Runtime('after'), Evaluator())
    def broken_close(): raise RuntimeError('close failed')
    adapter.close = broken_close
    with pytest.raises(RuntimeError, match='after step') as error:
        replay_controls(lambda: adapter, [np.zeros(27)], [np.zeros(62)])
    assert 'close failed' in ' '.join(error.value.__notes__)


@pytest.mark.parametrize('version', [0, 3, True, '2'])
def test_unknown_components_version_rejected_before_runtime(version):
    from dexhand_agent.migration_collection import components
    with pytest.raises(ValueError, match='qualification version'):
        components('screwdriver', qualification_version=version)


import math

from dexhand_agent.qualification_v2 import StrictScrewdriverEvaluator, StrictWrenchEvaluator


def screw_stream(kind, evaluator_class=StrictScrewdriverEvaluator):
    evaluator = evaluator_class(0.)
    counter = 0
    def feed(angle, contact, count=1, held=True):
        nonlocal counter
        for _ in range(count):
            counter += 1
            evaluator.update(dict(time_s=counter*.002, rotor_angle_rad=-math.radians(angle),
                screwdriver_pos_m=[0., 0., .1], thumb_force_n=1. if held else 0.,
                finger_force_n=1. if held else 0., support_force_n=0.,
                tip_contact_force_n=1. if contact else 0., tip_axial_force_n=.3 if contact else 0.,
                tool_rotor_force_n=1. if contact else 0., tip_clearance_m=0. if contact else .03,
                idle_angle_rad=0., robot_rotor_force_n=0., brake_torque_nm=.003,
                max_contact_force_n=1., max_penetration_m=.0001))
    feed(0., False, 300)
    if kind == 'premature_withdrawal':
        for i in range(551):
            feed(i*.1, True)
        feed(55., False, 506)
        for i in range(1, 62):
            feed(55.+i*.1, True)
    else:
        for i in range(611):
            feed(i*.1, True)
        feed(61., False, 506)
        if kind == 'drop':
            feed(61., False, held=False)
    return evaluator.summary()


def wrench_stream(kind):
    evaluator = StrictWrenchEvaluator(0.)
    counter = 0
    def feed(angle, contact, count=1, held=True):
        nonlocal counter
        for _ in range(count):
            counter += 1
            evaluator.update(dict(time_s=counter*.002, nut_cw_deg=angle,
                wrench_pos_m=[0., 0., .03], hand_tool_contacts=['thumb', 'index'] if held else [],
                tool_support_contacts=[], jaw_side_force_n=.1 if contact else 0.,
                brake_torque_nm=.003 if contact else 0., robot_nut_contact=False,
                tool_nut_contact=contact, head_clearance_m=0. if contact else .03,
                xfrc_applied_max=0., qfrc_applied_max=0.))
    feed(0., False, 300)
    if kind == 'air_increments':
        feed(0., True)
        feed(0., False)
        feed(60., True)
        feed(60., False, 503)
        feed(120., True)
        feed(120., False, 503)
    else:
        for baseline in (0., 60.):
            for i in range(601):
                feed(baseline+i*.1, True)
            feed(baseline+60., False, 503)
    if kind == 'drop':
        feed(120., False, held=False)
    return evaluator.summary()


def test_screw_requires_withdrawal_after_full_loaded_turn():
    assert screw_stream('premature_withdrawal')['success'] is False


def test_screw_must_still_be_held_and_withdrawn_at_finish():
    assert screw_stream('drop')['success'] is False


def test_screw_complete_ordered_stream_remains_valid():
    assert screw_stream('valid')['success'] is True


def test_wrench_does_not_credit_air_to_contact_angle_jumps():
    assert wrench_stream('air_increments')['success'] is False


def test_wrench_must_still_be_held_at_finish():
    assert wrench_stream('drop')['success'] is False


def test_wrench_complete_ordered_stream_remains_valid():
    assert wrench_stream('valid')['success'] is True

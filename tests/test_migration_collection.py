import numpy as np
import pytest
import gzip
import json

from dexhand_agent.legacy_hammer_egg import LegacyHammerEggRuntime, LegacyHammerEggEvaluator
from dexhand_agent.migration import FixedRateAdapter, replay_controls
from dexhand_agent.runtime import InvalidAction
from dexhand_agent.migration_audit import audit_physics


def adapter():
    runtime = LegacyHammerEggRuntime()
    return FixedRateAdapter(runtime, LegacyHammerEggEvaluator(runtime.initial_height_m))


def test_20hz_action_is_held_for_25_real_physics_ticks():
    instance = adapter()
    try:
        before = instance.data.time
        target = instance.data.ctrl.copy()
        times, controls = [], []
        instance.on_tick = lambda sample: (times.append(sample['time_s']), controls.append(instance.data.ctrl.copy()))
        instance.step(target)
        assert len(times) == 25
        np.testing.assert_allclose(times, before+np.arange(1, 26)*.002, atol=1e-10)
        np.testing.assert_array_equal(controls, np.tile(target, (25, 1)))
    finally:
        instance.close()


def test_invalid_control_does_not_advance_or_modify_state():
    instance = adapter()
    try:
        before = instance.data.qpos.copy(), instance.data.time, instance.data.ctrl.copy()
        with pytest.raises(InvalidAction):
            instance.step(np.full(27, np.nan))
        np.testing.assert_array_equal(instance.data.qpos, before[0])
        assert instance.data.time == before[1]
        np.testing.assert_array_equal(instance.data.ctrl, before[2])
    finally:
        instance.close()


def test_dynamics_replay_integrates_controls_and_detects_endpoint_mismatch():
    instance = adapter()
    try:
        actions, endpoints = [], []
        for _ in range(3):
            action = instance.data.ctrl.copy()
            instance.step(action)
            actions.append(action)
            endpoints.append(np.r_[instance.data.qpos, instance.data.qvel])
    finally:
        instance.close()
    assert replay_controls(adapter, actions, endpoints)['verified']
    endpoints[-1] = endpoints[-1].copy()
    endpoints[-1][0] += .01
    result = replay_controls(adapter, actions, endpoints)
    assert not result['verified']
    assert result['first_mismatch_row'] == 2


def test_independent_audit_rejects_missing_tick_and_applied_force(tmp_path):
    instance = adapter()
    records = []
    def retain(sample):
        records.append({'time_s': sample['time_s'], 'sample': sample, 'contacts': [],
                        **{name: getattr(instance.data, name).tolist()
                           for name in ('qpos', 'qvel', 'ctrl', 'qfrc_applied', 'xfrc_applied')}})
    try:
        instance.on_tick = retain
        instance.step(instance.data.ctrl.copy())
    finally:
        instance.close()
    path = tmp_path/'physics.jsonl.gz'
    def write(values):
        with gzip.open(path, 'wt', encoding='utf8') as handle:
            for record in values:
                handle.write(json.dumps(record)+'\n')
    write(records)
    result, endpoints = audit_physics(path, adapter, 25)
    assert result['verified']
    assert not result['evaluation']['success']
    assert len(endpoints) == 1
    write(records[:10]+records[11:])
    assert not audit_physics(path, adapter, 25)[0]['verified']
    records[0]['xfrc_applied'][0][0] = 1.
    write(records)
    assert not audit_physics(path, adapter, 25)[0]['verified']


def test_saved_replay_uses_original_float64_controls(tmp_path):
    from tools.check_migration import recorded_controls
    target = np.full((1, 27), .9763313232421871, dtype=np.float64)
    assert float(target[0, 0]) != float(np.float32(target[0, 0]))
    np.savez_compressed(tmp_path/'chunk.npz', action=target)
    result = recorded_controls(tmp_path, {'chunks': [{'path': 'chunk.npz'}]})
    np.testing.assert_array_equal(result, target)


def test_saved_replay_rejects_changed_or_missing_runtime_source():
    from tools.check_migration import verify_source_bindings
    result = verify_source_bindings({'task': 'legacy_hammer_egg',
        'source_sha256': {'runtime.py': '0'*64}})
    assert not result['matches']
    assert 'runtime.py' in result['mismatches']
    assert 'hammer_egg_evaluate.py' in result['missing']


def test_video_startup_failure_keeps_failed_attempt_and_closes_runtime(tmp_path, monkeypatch):
    import cv2
    import mujoco
    from dexhand_agent import migration_collection as collection
    instance = adapter()
    closed = []
    original_close = instance.close
    def close():
        closed.append(True)
        original_close()
    instance.close = close
    monkeypatch.setattr(collection, 'components', lambda *a, **kw: (instance, object()))
    class Video:
        def isOpened(self): return True
        def release(self): pass
    monkeypatch.setattr(cv2, 'VideoWriter', lambda *a, **kw: Video())
    def broken_renderer(*a, **kw):
        raise RuntimeError('injected renderer startup failure')
    monkeypatch.setattr(mujoco, 'Renderer', broken_renderer)
    path = tmp_path/'failed_video'
    result = collection.collect(path, 'legacy_hammer_egg', video=True)
    assert not result['accepted']
    assert 'injected renderer' in result['summary']['error']
    assert (path/'manifest.json').is_file()
    assert closed


def test_components_explicit_v2_preserves_legacy_default_without_constructing_model(monkeypatch):
    from types import SimpleNamespace
    from dexhand_agent import screwdriver
    from dexhand_agent.migration_collection import components
    from dexhand_agent.qualification_v2 import StrictScrewdriverEvaluator
    from dexhand_agent.screwdriver_evaluate import ScrewdriverEvaluator
    from dexhand_agent import migration_collection
    runtime = SimpleNamespace(initial_height_m=.2, initial_rotor_angle_rad=0.)
    monkeypatch.setattr(screwdriver, 'ScrewdriverRuntime', lambda *args: runtime)
    monkeypatch.setattr(migration_collection, 'FixedRateAdapter', lambda r, e: (r, e))
    legacy, _ = components('screwdriver')
    strict, _ = components('screwdriver', qualification_version=2)
    assert type(legacy[1]) is ScrewdriverEvaluator
    assert type(strict[1]) is StrictScrewdriverEvaluator

"""Factory/metadata contracts only; no model is constructed on the local host."""
import sys
from types import SimpleNamespace

import pytest

from dexhand_agent import migration_collection as collection
from dexhand_agent import qualification_v2 as qualification
from dexhand_agent.vla_data import MIGRATION_TASKS


@pytest.mark.parametrize('task,module', [
    ('scanned_screwdriver_v1', 'scanned_screwdriver'),
    ('scanned_tweezers_v1', 'scanned_tweezers'),
])
def test_scanned_tasks_use_their_versioned_factory_and_judge(monkeypatch, task, module):
    runtime, judge, reference = object(), object(), object()
    calls = []
    def make_components(seed=0, perturbation=None):
        calls.append((seed, perturbation))
        return runtime, object(), reference
    fake = SimpleNamespace(make_components=make_components, make_evaluator=lambda r: judge if r is runtime else None)
    monkeypatch.setitem(sys.modules, 'dexhand_agent.'+module, fake)
    adapter_options = []
    def make_adapter(r, e, **options):
        adapter_options.append(options)
        return r, e
    monkeypatch.setattr(collection, 'FixedRateAdapter', make_adapter)
    adapter, actual_reference = collection.components(task, 7, {'dx_m': .001}, qualification_version=2)
    assert adapter == (runtime, judge)
    assert actual_reference is reference
    assert adapter_options == ([{'width': 384, 'height': 384}] if task == 'scanned_tweezers_v1' else [{}])
    assert calls == [(7, {'dx_m': .001})]
    assert task in collection.TASKS and task in collection.INSTRUCTIONS and task in MIGRATION_TASKS
    assert qualification.TASK_PROTOCOLS[task] == 1


def test_scanned_initial_conditions_include_task_specific_fresh_reset_state():
    runtime = SimpleNamespace(initial_height_m=.3, initial_rotor_angle_rad=.1,
        initial_object_height_m=.2, initial_object_position_m=[.4, .1, .2], initial_sample={'time_s': 0.})
    assert qualification.initial_conditions('scanned_screwdriver_v1', runtime) == {
        'initial_height_m': .3, 'initial_rotor_angle_rad': .1}
    assert qualification.initial_conditions('scanned_tweezers_v1', runtime) == {
        'initial_height_m': .3, 'initial_object_height_m': .2,
        'initial_object_position_m': [.4, .1, .2], 'initial_sample': {'time_s': 0.}}


def test_invalid_split_is_rejected_before_output_or_simulation(tmp_path):
    output = tmp_path/'episode'
    with pytest.raises(ValueError, match='split'):
        collection.collect(output, 'scanned_screwdriver_v1', split='unknown')
    assert not output.exists()


@pytest.mark.parametrize('task', ['scanned_screwdriver_v1', 'scanned_tweezers_v1'])
@pytest.mark.parametrize('assets', [None, {}, {'task_id': 'screwdriver'},
    {'task_id': 'scanned_screwdriver_v1', 'profile_sha256': 'invalid', 'physically_calibrated': False}])
def test_scanned_qualification_requires_matching_pinned_asset_metadata(task, assets):
    conditions = {'initial_height_m': .3, 'initial_rotor_angle_rad': 0.,
        'initial_object_height_m': .2, 'initial_object_position_m': [.4, .1, .2], 'initial_sample': {'time_s': 0.}}
    provenance = {'task': task, 'qualification': {'version': 2, 'task_protocol_version': 1,
        'replay_method': qualification.METHOD, 'numeric_atol': qualification.ATOL, 'numeric_rtol': 0,
        'initial_conditions': conditions, 'initial_state': {'time_s': 0., 'qpos': [], 'qvel': [], 'ctrl': [], 'eq_active': []}}}
    if assets is not None:
        provenance['asset_provenance'] = assets
    with pytest.raises(ValueError, match='asset'):
        qualification.qualification_version(provenance)
    provenance['asset_provenance'] = {'task_id': task, 'profile_sha256': 'a'*64, 'physically_calibrated': False}
    assert qualification.qualification_version(provenance) == 2

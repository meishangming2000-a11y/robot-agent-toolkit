"""Model-free normal-controller contracts; safe to move directly into tests/."""
from copy import deepcopy
import hashlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from dexhand_agent import migration, scanned_tweezers as scan, vla_data
from dexhand_agent import scanned_tweezers_controller as controller
from dexhand_agent.migration_audit_v2 import compare_values
from dexhand_agent.scanned_tweezers_reference import PortableScannedTweezersReference


@pytest.fixture(autouse=True)
def no_native_model_or_steps(monkeypatch):
    monkeypatch.setattr(migration.mujoco, "mj_forward", lambda *args: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("This contract test must not construct or step a native model")
    for name in ("MjModel", "MjData", "mj_step", "mj_step1", "mj_step2"):
        monkeypatch.setattr(migration.mujoco, name, forbidden)


def bare_reference(**values):
    reference = controller.NormalScannedTweezersReference.__new__(controller.NormalScannedTweezersReference)
    reference.__dict__.update(values)
    return reference


def macro_runtime():
    data = NS(ctrl=np.zeros(27), qpos=np.zeros(31), qvel=np.zeros(31), time=1.)
    runtime = NS(data=data, arm_aids=list(range(7)), actuator_ids={"actuator"+str(i+1): i for i in range(7)})
    def validate(action):
        target = data.ctrl.copy()
        for item in action["targets"]:
            target[runtime.actuator_ids[item["actuator"]]] = item["value"]
        return action["operation"], action["duration_s"], target
    runtime._validate = validate
    return runtime


def test_warmup_emits_68_recordable_controls_and_holds_arm():
    runtime = macro_runtime(); runtime.actuator_ids["rh_A_THJ2"] = 12
    reference = bare_reference(warmup_actions=0, profile={"reference_grasp": {"pregrasp_actuators": {"rh_A_THJ2": -.1}}})
    adapter = migration.FixedRateAdapter.__new__(migration.FixedRateAdapter)
    adapter.runtime, adapter.data = runtime, runtime.data
    counts = []
    for _ in range(2):
        action = reference.decide({}); controls = adapter.macro_controls(action)
        counts.append(len(controls))
        for control in controls:
            assert np.array_equal(control[:7], np.zeros(7))
            runtime.data.ctrl[:] = control
    assert counts == [24, 44]
    assert reference.warmup_actions == 2


@pytest.mark.parametrize("passed", [True, False])
def test_fresh24_preflight_uses_both_new_branches_and_original_rejection(monkeypatch, passed):
    names = [f"rh_fixture_{i}" for i in range(22)] + ["rh_WRJ1", "rh_WRJ2"]
    measured = {name: .01*(i+1) for i, name in enumerate(names)}
    runtime = NS(data=NS(ctrl=np.zeros(27), qpos=np.zeros(31), qvel=np.zeros(31), time=4.4,
        body=lambda name: NS(xmat=np.eye(3))), robot_observation=lambda: {"joints_rad": {**measured, "joint1": 0.}})
    reference = bare_reference(runtime=runtime, control_rows=67, native_ticks=1700,
        frozen_arm_commands=np.zeros(7), profile={}, warmup_active=True, prepared=False)
    seen = []
    monkeypatch.setattr(controller.config, "make_grasp", lambda *args: {"pregrasp_actuators": {}, "actuators": {}, "alignment_feedback": {"pads": []}})
    monkeypatch.setattr(controller.clearance, "finger_pose", lambda *args: {name: 0. for name in names[:22]})
    def preflight(current, grasp, nominal, actual, certificates):
        seen.append((current, nominal, actual, certificates))
        return {"passed": passed, "assumptions": [{"name": "nominal"}, {"name": "measured10"}]}
    monkeypatch.setattr(controller.clearance, "static_preflight", preflight)
    with pytest.raises(RuntimeError, match="68 controls"):
        reference._finish_warmup()
    assert not seen
    reference.control_rows = 68
    reference.native_ticks = 1699
    with pytest.raises(RuntimeError, match="1700 native ticks"):
        reference._finish_warmup()
    assert not seen
    reference.native_ticks = 1700
    if passed:
        reference._finish_warmup()
        assert reference.prepared and not reference.warmup_active
    else:
        with pytest.raises(RuntimeError, match="preflight rejected"):
            reference._finish_warmup()
        assert not reference.prepared and reference.warmup_active
    current, nominal, actual, certificates = seen[0]
    assert current is runtime and actual == measured and len(actual) == 24
    assert nominal is not actual and nominal["rh_WRJ1"] == nominal["rh_WRJ2"] == 0.
    assert runtime.clearance_certificates is certificates
    assert runtime.static_preflight["assumptions"][1]["name"] == "fresh_warmup_measured24"
    measured.pop(names[0])
    with pytest.raises(ValueError, match="all24"):
        controller.measure_all24(runtime)


def test_three_segment_queue_does_not_request_new_reference_goals(monkeypatch):
    runtime = macro_runtime(); goals = []
    reference = bare_reference(runtime=runtime, warmup_actions=2, prepared=True, work_queue=[], work_segment_trace=[],
        phase=5, _preparation_stage="work", _operating_ready=False, continuation_started=False,
        preparation_reference_decisions=0, _work_moves=0)
    validate = runtime._validate
    def validate_goal(action):
        if action["palm_target_m"] is not None:
            goals.append(action)
            target = runtime.data.ctrl.copy(); target[:7] += .1
            return "move", 2.5, target
        return validate(action)
    runtime._validate = validate_goal
    decisions = []
    def decide(ref, observation):
        decisions.append(observation); ref._working_macro = True; ref._work_moves += 1
        return scan._action("work_fixture", 2.5, [0., 0., 0.], [1., 0., 0., 0.])
    monkeypatch.setattr(PortableScannedTweezersReference, "decide", decide)
    adapter = migration.FixedRateAdapter.__new__(migration.FixedRateAdapter)
    adapter.runtime, adapter.data = runtime, runtime.data
    for segment in range(9):
        action = reference.decide({"segment": segment})
        assert action["palm_target_m"] is None and len(action["targets"]) == 7
        controls = adapter.macro_controls(action)
        assert len(controls) == 50
        assert all(np.array_equal(value[7:], runtime.data.ctrl[7:]) for value in controls)
        runtime.data.ctrl[:] = controls[-1]
        runtime.data.ctrl[18] += .0005  # A measured hand update must survive the next queued segment.
    assert len(decisions) == len(goals) == reference._work_moves == 3
    assert not reference.work_queue and reference.preparation_reference_decisions == 3
    np.testing.assert_allclose(runtime.data.ctrl[:7], .3, atol=1e-15)


def test_same_observation_mf_then_ff_changes_only_ff_and_keeps_shared_anchor(monkeypatch):
    reference = bare_reference(warmup_active=False, _working_macro=True,
        actuator_ids={"rh_A_FFJ3": 7, "rh_A_MFJ3": 8}, ff_feedback_state={"anchor_command_rad": None},
        frozen_mf_shared_cap=1.06, frozen_mf_preload_anchor=1., frozen_control_ranges={"rh_A_MFJ3": [0., 2.]})
    original_middle = PortableScannedTweezersReference.refine_control
    original_index = controller.refine_index_work
    order, middle_vectors = [], []
    def middle(ref, observation, proposed, action):
        order.append(("MF", observation)); result = original_middle(ref, observation, proposed, action)
        middle_vectors.append(result[0].copy()); return result
    def index(observation, *args):
        order.append(("FF", observation)); return original_index(observation, *args)
    monkeypatch.setattr(PortableScannedTweezersReference, "refine_control", middle)
    monkeypatch.setattr(controller, "refine_index_work", index)
    ff = mf = 1.
    for row in range(450):
        observation = {"time_s": row*.05, "native_feedback": {"time_s": row*.05, "normal_force_n_by_digit": {"index": 0., "middle": 0.}},
            "robot": {"actuators": {"rh_A_FFJ3": {"commanded": ff, "range": [0., 2.]}, "rh_A_MFJ3": {"commanded": mf, "range": [0., 2.]}}}}
        applied, _ = reference.refine_control(observation, np.linspace(-.1, .1, 27), {})
        assert order[-2][0] == "MF" and order[-1][0] == "FF"
        assert order[-2][1] is order[-1][1] is observation
        assert np.delete(applied, 7).tobytes() == np.delete(middle_vectors[-1], 7).tobytes()
        ff, mf = float(applied[7]), float(applied[8])
    assert reference.ff_feedback_state["anchor_command_rad"] == 1.
    assert reference.ff_feedback_state["shared_cap_rad"] == ff == 1.02
    assert reference.ff_feedback_state["work_updates"] == 450 and mf == 1.06
    reference._working_macro = False
    held, _ = reference.refine_control(observation, np.zeros(27), {})
    assert held[7] == ff and reference.ff_feedback_state["anchor_command_rad"] == 1.


@pytest.mark.parametrize("failure", ["writer", "collector", "writer_and_evaluator"])
def test_actual_writer_abort_consumes_each_sample_once_and_preserves_first_error(tmp_path, monkeypatch, failure):
    data = NS(time=0., ctrl=np.zeros(27), qpos=np.zeros(31), qvel=np.zeros(31), act=np.zeros(0))
    runtime = NS(data=data, model=NS(opt=NS(timestep=.002), nu=27, actuator_ctrlrange=np.array([[-1., 1.]]*27),
        joint=lambda name: NS(qposadr=[int(name[1:])])), actuator_ids={f"a{i}": i for i in range(27)},
        robot_observation=lambda: {"joints_rad": {f"j{i}": 0. for i in range(31)}}, render=lambda *args, **kwargs: np.zeros((8, 10, 3), dtype=np.uint8))
    samples, consumed, collected = [], [], []
    def step(): data.time += .002
    def sample():
        value = {"time_s": data.time, "max_contact_force_n": 1., "max_penetration_m": .0001}
        samples.append(value); return value
    def consume(value):
        consumed.append(value)
        if failure == "writer_and_evaluator" and len(consumed) == 7: raise RuntimeError("secondary E failure")
    runtime._physics_step, runtime.physical_sample = step, sample
    adapter = migration.FixedRateAdapter(runtime, NS(update=consume))
    error = RuntimeError("first observer failure")
    def previous(value):
        collected.append(value)
        if failure == "collector" and len(samples) == 7: raise error
    adapter.on_tick = previous
    original_finite = vla_data._finite
    def finite(value, shape, label, *args, **kwargs):
        if label == "tick controls" and len(samples) == 7 and failure != "collector": raise error
        return original_finite(value, shape, label, *args, **kwargs)
    monkeypatch.setattr(vla_data, "_finite", finite)
    provenance = {"task": "hammer_button", "seed": 0, "split": "development", "instruction": "fixture", "robot_id": adapter.schema["robot_id"],
        "teacher": {"kind": "existing_engineering_reference", "revision": "a"*64}, "source_sha256": {"fixture.py": "a"*64},
        "model_binary": {"file": "model.mjb", "bytes": 5, "sha256": hashlib.sha256(b"model").hexdigest()}}
    writer = vla_data.StreamingEpisodeWriter(tmp_path/"episode", adapter.schema, provenance)
    target = np.full(27, .123456789012345, dtype=np.float64)
    with pytest.raises(RuntimeError) as caught: writer.record_step(adapter, target)
    assert caught.value is error and adapter.on_tick is previous
    assert adapter.physics_ticks == adapter.sampled_ticks == len(samples) == len(consumed) == 7
    assert all(left is right for left, right in zip(samples, consumed))
    assert len(collected) == (7 if failure == "collector" else 6)
    assert adapter.retained_ticks == 6 and not adapter.quality_complete
    assert writer._incomplete["ticks"] == (7 if failure == "collector" else 6)
    with np.load(tmp_path/"episode"/writer._incomplete["chunk"]["path"], allow_pickle=False) as partial:
        assert partial["action"].tobytes() == target.tobytes()
        assert np.array_equal(partial["privileged_start_ctrl"], np.zeros(27))
    if failure == "writer_and_evaluator": assert "secondary E failure" in " ".join(error.__notes__)


@pytest.fixture
def provenance_runtime(monkeypatch):
    """Exercise the real constructor's metadata boundary while replacing its reset/model ports."""
    def make(boxes):
        monkeypatch.setattr(scan, "_scene_components", lambda *args: ("opaque, never compiled", {"boxes": boxes}))
        ready = {"tool_support_contacts": ["rack_cup26_floor"], "robot_tool_contact_count": 0, "robot_cup_contact_count": 0,
            "robot_object_contact": False, "robot_fixture_contact": False, "tool_object_contact": False}
        def parent_init(self, *args):
            self.reset_samples = [ready.copy() for _ in range(500)]
            self.data = NS(body=lambda name: NS(xpos=np.array([0., 0., .285])))
        monkeypatch.setattr(scan.HandRuntime, "__init__", parent_init)
        monkeypatch.setattr(scan.ScannedTweezersRuntime, "physical_sample", lambda self: {})
        return scan.ScannedTweezersRuntime(profile={"files": {}, "physics_assumptions": {}})
    return make


def raw_boxes():
    return [dict(name="floor", center_m=[np.float64(-.00005), np.float64(.086), np.float64(-0.)],
        halfsize_m=[np.float64(.003), np.float64(.002), np.float64(.009)])]


def test_initial_provenance_is_builtin_float_independent_copy(provenance_runtime):
    boxes = raw_boxes(); before = deepcopy(boxes)
    runtime = provenance_runtime(boxes); projected = runtime.asset_provenance["runtime_rack_supports"]
    assert runtime.fixture_geometry["boxes"] is boxes and projected is not boxes
    assert projected[0] is not boxes[0]
    for key in ("center_m", "halfsize_m"):
        assert projected[0][key] is not boxes[0][key]
        assert all(type(value) is float for value in projected[0][key])
        assert np.asarray(projected[0][key], dtype=np.float64).tobytes() == np.asarray(boxes[0][key], dtype=np.float64).tobytes()
    assert compare_values(runtime.asset_provenance, provenance_runtime(raw_boxes()).asset_provenance) == 0.
    projected[0]["center_m"][0] += 1.
    assert boxes == before


@pytest.mark.parametrize("damage", ["numeric", "nan", "shape"])
def test_initial_provenance_keeps_original_numeric_and_structure_guards(provenance_runtime, damage):
    good = provenance_runtime(raw_boxes()).asset_provenance; bad = deepcopy(good)
    values = bad["runtime_rack_supports"][0]["center_m"]
    if damage == "numeric": values[0] += 2e-8
    elif damage == "nan": values[0] = float("nan")
    else: values.pop()
    with pytest.raises(ValueError): compare_values(good, bad)

"""Streaming/alignment regressions; graphics and physics are isolated adapters."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dexhand_agent.vla_data import (
    StreamingEpisodeWriter, iter_episode_rows, load_episode_manifest, validate_episode,
)


def schema():
    return {"robot_id": "panda-shadow", "joint_names": [f"j{i}" for i in range(31)],
            "actuator_names": [f"a{i}" for i in range(27)],
            "actuator_ctrlrange": [[-1., 1.]] * 27,
            "control_hz": 20, "physics_hz": 500}


def provenance(split="train", kind="existing_engineering_reference"):
    return {"task": "hammer_button", "seed": 7, "split": split,
            "instruction": "Press the button with the hammer.", "robot_id": "panda-shadow",
            "teacher": {"kind": kind, "revision": "a" * 64, "parameters": {}},
            "source_sha256": {"dexhand_agent/vla_runtime.py": "a" * 64},
            "model_binary": {"file": "model.mjb", "bytes": 5,
                             "sha256": hashlib.sha256(b"model").hexdigest()}}


def summary(**updates):
    value = {"task_success": True, "expert_qualified": True, "finished": True,
             "error": None, "rejected_actions": 0, "truncated": False,
             "terminal_stable": True, "valid_finish": True,
             "contact_quality": {"complete": True, "samples": 25,
                                 "peak_normal_force_n": 24., "max_penetration_m": .0019}}
    value.update(updates)
    return value


class Adapter:
    """Deterministic integrating plant; callback observes the actual held controls."""

    def __init__(self):
        self.schema = schema()
        self.data = SimpleNamespace(time=0., qpos=np.zeros(40), qvel=np.zeros(38),
                                    ctrl=np.zeros(27), act=np.zeros(0))
        self.runtime = SimpleNamespace()
        self.on_tick = None
        self.fail_tick = None
        self.steps = 25
        self.drift = False

    def observe_student(self):
        return {"observation.images.front": np.full((8, 10, 3), round(self.data.time * 100), np.uint8),
                "observation.state": self.data.qpos[:31].astype(np.float32)}

    def step(self, action):
        self.data.ctrl[:] = action
        for tick in range(self.steps):
            self.data.time += .002
            self.data.qpos[:27] += self.data.ctrl * .002
            if self.drift and tick == 3:
                self.data.ctrl[0] += .1
            if self.on_tick:
                self.on_tick({"time_s": self.data.time})
            if self.fail_tick == tick + 1:
                raise RuntimeError("plant failed")


def writer(path, **kwargs):
    value = StreamingEpisodeWriter(path, schema(), kwargs.pop("provenance", provenance()), **kwargs)
    (path / "model.mjb").write_bytes(b"model")
    return value


def test_streams_aligned_before_action_rows_and_actual_ticks(tmp_path):
    path = tmp_path / "episode"
    rec, adapter = writer(path, chunk_size=2), Adapter()
    seen = []
    previous = seen.append
    adapter.on_tick = previous
    for _ in range(2):
        rec.record_step(adapter, np.full(27, .2), {"macro": "move"})
    assert len(list((path / "images").glob("*.png"))) == 2
    assert len(list((path / "chunks").glob("*.npz"))) == 1
    assert adapter.on_tick is previous
    rec.record_step(adapter, np.full(27, -.3))
    manifest = rec.finalize(summary(contact_quality={"complete": True, "samples": 75,
        "peak_normal_force_n": 24., "max_penetration_m": .0019}))
    assert manifest["rows"] == 3
    assert manifest["outcome"]["accepted"] is True
    assert len(seen) == 75
    rows = list(iter_episode_rows(path))
    assert set(rows[0]) == {"time_s", "image", "state", "action", "dt", "task", "instruction"}
    np.testing.assert_allclose([r["time_s"] for r in rows], [0., .05, .1])
    np.testing.assert_allclose(rows[1]["state"][:27], .01)
    np.testing.assert_array_equal(rows[0]["image"], np.zeros((8, 10, 3), np.uint8))
    with np.load(path / manifest["chunks"][0]["path"], allow_pickle=False) as chunk:
        np.testing.assert_allclose(chunk["tick_time_s"][0], np.arange(1, 26) * .002)
        np.testing.assert_allclose(chunk["tick_ctrl"][0], .2)
        assert chunk["privileged_start_qpos"].shape == (2, 40)
        np.testing.assert_array_equal(chunk["privileged_start_qpos"][0], 0.)
    assert validate_episode(path)["valid"]


def test_failed_partial_step_retains_prior_rows_and_partial_ticks(tmp_path):
    path, adapter = tmp_path / "failure", Adapter()
    rec = writer(path, chunk_size=64)
    rec.record_step(adapter, np.zeros(27))
    adapter.fail_tick = 7
    with pytest.raises(RuntimeError, match="plant failed"):
        rec.record_step(adapter, np.ones(27))
    manifest = rec.finalize(summary(task_success=False, expert_qualified=False, error="plant failed"))
    assert manifest["rows"] == 1
    assert not manifest["outcome"]["accepted"]
    assert manifest["incomplete_step"]["ticks"] == 7
    assert manifest["incomplete_step"]["error"] == "plant failed"
    assert (path / manifest["incomplete_step"]["image"]["path"]).is_file()
    assert validate_episode(path)["valid"]
    assert len(list(iter_episode_rows(path))) == 1


@pytest.mark.parametrize("changed", [
    {"contact_quality": {}}, {"contact_quality": {"complete": True, "samples": 25,
        "peak_normal_force_n": 25.01, "max_penetration_m": .001}},
    {"terminal_stable": False}, {"truncated": True}, {"rejected_actions": 1},
    {"task_success": False}, {"expert_qualified": False}, {"valid_finish": False},
])
def test_qualification_fails_closed_preserving_original_labels(tmp_path, changed):
    path = tmp_path / "episode"
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    original = summary(**changed)
    manifest = rec.finalize(original)
    assert not manifest["outcome"]["accepted"]
    assert manifest["outcome"]["summary"] == original
    result = validate_episode(path)
    assert result["valid"]
    assert not result["expert_qualified"]
    assert result["qualification_failures"]


def test_student_rollout_never_becomes_expert(tmp_path):
    path = tmp_path / "student"
    rec = writer(path, provenance=provenance(kind="vla_policy"))
    rec.record_step(Adapter(), np.zeros(27))
    assert not rec.finalize(summary())["outcome"]["accepted"]


@pytest.mark.parametrize("field,value", [("split", "test"), ("seed", -1),
    ("instruction", ""), ("source_sha256", {}), ("model_binary", {})])
def test_provenance_and_no_overwrite_guards(tmp_path, field, value):
    path = tmp_path / "guard"
    bad = provenance()
    bad[field] = value
    with pytest.raises(ValueError):
        StreamingEpisodeWriter(path, schema(), bad)
    assert not path.exists()
    rec = writer(path)
    with pytest.raises(FileExistsError):
        StreamingEpisodeWriter(path, schema(), provenance())
    rec.finalize(summary(task_success=False, expert_qualified=False))
    with pytest.raises(RuntimeError):
        rec.finalize(summary())


@pytest.mark.parametrize("damage", ["image", "chunk", "model"])
def test_hash_corruption_stops_verified_iteration(tmp_path, damage):
    path = tmp_path / "episode"
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    manifest = rec.finalize(summary())
    target = (manifest["images"][0]["path"] if damage == "image" else
              manifest["chunks"][0]["path"] if damage == "chunk" else "model.mjb")
    with (path / target).open("ab") as handle:
        handle.write(b"corruption")
    result = validate_episode(path)
    assert not result["valid"]
    assert any("hash" in error for error in result["errors"])
    with pytest.raises(ValueError):
        list(iter_episode_rows(path))


@pytest.mark.parametrize("bad", ["short", "drift", "nan", "range"])
def test_bad_tick_alignment_and_actions_never_commit_student_row(tmp_path, bad):
    path, adapter = tmp_path / "episode", Adapter()
    rec = writer(path)
    action = np.zeros(27)
    if bad == "short":
        adapter.steps = 24
    elif bad == "drift":
        adapter.drift = True
    elif bad == "nan":
        action[0] = np.nan
    else:
        action[0] = 2.
    with pytest.raises(ValueError):
        rec.record_step(adapter, action)
    manifest = rec.finalize(summary())
    assert manifest["rows"] == 0
    assert not manifest["outcome"]["accepted"]


def test_callback_failure_restores_callback_and_retains_tick(tmp_path):
    path, adapter = tmp_path / "episode", Adapter()
    rec = writer(path)

    def previous(sample):
        raise RuntimeError("observer failed")

    adapter.on_tick = previous
    with pytest.raises(RuntimeError, match="observer failed"):
        rec.record_step(adapter, np.zeros(27))
    assert adapter.on_tick is previous
    assert rec.finalize(summary())["incomplete_step"]["ticks"] == 1


def test_manifest_path_escape_is_rejected_even_without_hash_check(tmp_path):
    path = tmp_path / "episode"
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    rec.finalize(summary())
    manifest_path = path / "manifest.json"
    value = json.loads(manifest_path.read_text())
    value["chunks"][0]["path"] = "../outside.npz"
    manifest_path.write_text(json.dumps(value))
    assert not validate_episode(path)["valid"]
    with pytest.raises(ValueError):
        list(iter_episode_rows(path, verify=False))


def rewrite_chunk(path, manifest, transform):
    descriptor = manifest["chunks"][0]
    archive = path / descriptor["path"]
    with np.load(archive, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    transform(arrays)
    with archive.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    descriptor["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    descriptor["bytes"] = archive.stat().st_size
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("field", ["state", "tick_ctrl", "tick_time_s"])
def test_checker_checks_alignment_and_finite_values_beyond_hashes(tmp_path, field):
    path = tmp_path / "episode"
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    manifest = rec.finalize(summary())

    def corrupt(arrays):
        arrays[field].flat[0] = np.nan if field == "state" else 1.

    rewrite_chunk(path, manifest, corrupt)
    result = validate_episode(path)
    assert not result["valid"]
    assert not any("hash" in error for error in result["errors"])
    with pytest.raises(ValueError):
        list(iter_episode_rows(path))


def test_checker_detects_forged_accepted_label(tmp_path):
    path = tmp_path / "episode"
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    manifest = rec.finalize(summary(contact_quality={}))
    manifest["outcome"].update(accepted=True, label="accepted")
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = validate_episode(path)
    assert not result["valid"]
    assert "accepted label" in result["errors"][0]


def test_chunk_and_image_memory_do_not_grow_with_episode_length(tmp_path):
    path, adapter = tmp_path / "episode", Adapter()
    rec = writer(path, chunk_size=3)
    for _ in range(23):
        rec.record_step(adapter, np.zeros(27))
        assert len(rec._rows) <= 2
        assert all("image" not in row and "rgb" not in row for row in rec._rows)
    manifest = rec.finalize(summary(contact_quality={"complete": True, "samples": 575,
        "peak_normal_force_n": 0., "max_penetration_m": 0.}))
    assert len(manifest["chunks"]) == 8
    assert [item["rows"] for item in manifest["chunks"]] == [3] * 7 + [2]
    assert validate_episode(path)["expert_qualified"]


def test_check_tool_distinguishes_physical_failure_and_train_split(tmp_path, capsys):
    from tools.check_vla_data import main

    path = tmp_path / "validation"
    rec = writer(path, provenance=provenance(split="validation"))
    rec.record_step(Adapter(), np.zeros(27))
    rec.finalize(summary(task_success=False, expert_qualified=False))
    assert main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    assert main([str(path), "--require-expert"]) == 1
    capsys.readouterr()
    assert main([str(path), "--split", "train"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["episodes"][0]["split"] == "validation"


def test_unrecorded_simulation_time_cannot_contaminate_sequence(tmp_path):
    path, adapter = tmp_path / "episode", Adapter()
    rec = writer(path)
    rec.record_step(adapter, np.zeros(27))
    adapter.data.time += .002
    with pytest.raises(ValueError, match="unrecorded physics"):
        rec.record_step(adapter, np.zeros(27))
    assert not rec.finalize(summary())["outcome"]["accepted"]


def test_missing_model_artifact_blocks_acceptance_and_integrity(tmp_path):
    path = tmp_path / "episode"
    rec = StreamingEpisodeWriter(path, schema(), provenance())
    rec.record_step(Adapter(), np.zeros(27))
    manifest = rec.finalize(summary())
    assert not manifest["outcome"]["accepted"]
    assert not validate_episode(path)["valid"]


def test_float64_actuator_endpoints_are_not_rounded_outside_runtime_limits(tmp_path):
    path, adapter = tmp_path / "episode", Adapter()
    adapter.schema["robot_id"] = "public_panda_shadow"
    adapter.schema["actuator_ctrlrange"] = [[.1, .2]] * 27
    original_step = adapter.step

    def strict_step(action):
        if np.any(action.astype(np.float64) > .2) or np.any(action.astype(np.float64) < .1):
            raise ValueError("outside original float64 runtime limits")
        return original_step(action)

    adapter.step = strict_step
    lineage = provenance()
    lineage["robot_id"] = "public_panda_shadow"
    rec = StreamingEpisodeWriter(path, adapter.schema, lineage)
    (path / "model.mjb").write_bytes(b"model")
    rec.record_step(adapter, np.full(27, .2, dtype=np.float64))
    rec.record_step(adapter, np.full(27, .1, dtype=np.float64))
    rec.finalize(summary(contact_quality={"complete": True, "samples": 50,
        "peak_normal_force_n": 0., "max_penetration_m": 0.}))
    assert validate_episode(path)["expert_qualified"]
    assert list(iter_episode_rows(path))[0]["action"].dtype == np.float32


@pytest.mark.parametrize("actual", [-2.0112592057010223, -2.040902483980079])
def test_real_collection_controls_are_checked_before_student_float32_conversion(tmp_path, actual):
    # Real first-four row45, actuator4: float32 loses more than the 1e-7
    # physical-alignment tolerance although the raw controls match exactly.
    path, adapter = tmp_path / "episode", Adapter()
    adapter.schema["actuator_ctrlrange"] = [[-3., 3.]] * 27
    rec = StreamingEpisodeWriter(path, adapter.schema, provenance())
    (path / "model.mjb").write_bytes(b"model")
    action = np.zeros(27, dtype=np.float64)
    action[3] = actual
    assert abs(actual - float(np.float32(actual))) > 1e-7
    rec.record_step(adapter, action)
    manifest = rec.finalize(summary())
    with np.load(path / manifest["chunks"][0]["path"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["tick_ctrl"][0], np.broadcast_to(action, (25, 27)))
    result = validate_episode(path)
    assert result["valid"], result
    assert result["expert_qualified"]
    row = next(iter_episode_rows(path))
    assert row["action"].dtype == np.float32
    np.testing.assert_array_equal(row["action"], action.astype(np.float32))

    def corrupt(arrays):
        arrays["tick_ctrl"][0, 3, 3] += 2e-7

    rewrite_chunk(path, manifest, corrupt)
    broken = validate_episode(path)
    assert not broken["valid"]
    assert "25-tick action alignment mismatch" in broken["errors"]


@pytest.mark.parametrize('damage', ['fresh_flag', 'fresh_count', 'protocol', 'initial'])
def test_migration_v2_requires_fresh_trace_and_unmixed_protocol(tmp_path, damage):
    prov = provenance()
    prov['task'] = 'screwdriver'
    prov['qualification'] = {'version': 2, 'task_protocol_version': 2,
        'replay_method': 'one_reset_fresh_500hz_v2', 'numeric_atol': 1e-8, 'numeric_rtol': 0,
        'initial_conditions': {'initial_height_m': 0., 'initial_rotor_angle_rad': 0.},
        'initial_state': {'time_s': 0., 'qpos': [0.]*40, 'qvel': [0.]*38,
                          'ctrl': [0.]*27, 'eq_active': []}}
    physical = {'task_id': 'screwdriver', 'protocol_version': 2, 'success': True}
    audit = {'verified': True, 'fresh_trace_verified': True,
             'source_model_initialization_match': True, 'method': 'one_reset_fresh_500hz_v2',
             'samples': 25, 'evaluation': physical, 'peak_normal_force_n': 1., 'max_penetration_m': .0001}
    if damage == 'fresh_flag': audit.pop('fresh_trace_verified')
    if damage == 'fresh_count': audit['samples'] = 24
    if damage == 'protocol': physical['protocol_version'] = 1
    if damage == 'initial': prov['qualification']['initial_state'].pop('ctrl')
    rec = writer(tmp_path/'episode', provenance=prov)
    adapter = Adapter()
    adapter.data.eq_active = np.array([], dtype=np.uint8)
    rec.record_step(adapter, np.zeros(27))
    result = rec.finalize(summary(source_unchanged_during_collection=True,
        original_evaluation=physical, dynamics_replay={'verified': True, 'evaluation': physical},
        independent_audit=audit))
    assert result['outcome']['accepted'] is False


@pytest.mark.parametrize('flags', [np.empty((1, 0), dtype=np.bool_),
                                   np.ones((1, 1), dtype=np.uint8),
                                   np.ones((1, 1, 1), dtype=np.bool_)])
def test_generic_v1_initial_equality_schema_stays_nonempty_boolean_matrix(tmp_path, flags):
    path = tmp_path/'episode'
    rec = writer(path)
    rec.record_step(Adapter(), np.zeros(27))
    manifest = rec.finalize(summary())
    rewrite_chunk(path, manifest, lambda arrays: arrays.update(privileged_start_eq_active=flags))
    result = validate_episode(path)
    assert not result['valid']
    assert 'invalid privileged eq_active schema' in result['errors']

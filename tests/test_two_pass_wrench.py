import math
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from dexhand_agent.two_pass_wrench import (
    SPEC, TwoPassWrenchRuntime, make_two_pass_wrench_model, passive_brake_torque,
)
from dexhand_agent.two_pass_wrench_evaluate import TwoPassWrenchEvaluator


def test_original_geometry_and_mass_and_initial_only_perturbation():
    a, da = make_two_pass_wrench_model()
    b, db = make_two_pass_wrench_model(perturbation={"dx_m": .005, "dy_m": -.005, "yaw_deg": 3})
    assert a.nu == 27
    assert a.body("wrench").mass[0] == pytest.approx(.252)
    assert a.body("hexnut").mass[0] == pytest.approx(.075)
    assert a.body("hexnut").inertia[2] == pytest.approx(.00008)
    assert np.allclose(da.body("hexnut").xpos, db.body("hexnut").xpos)
    assert np.allclose(db.body("wrench").xpos-da.body("wrench").xpos, [.005, -.005, 0])
    assert a.neq == 0
    assert SPEC["nut_across_flats_m"] == .0228
    assert {a.geom(f"wrench_{name}").type[0] for name in ("handle", "tail", "head", "fixed_jaw", "movable_jaw")} == {mujoco.mjtGeom.mjGEOM_MESH}


def test_wrench_tensor_preserves_source_declaration_and_volume_estimate_is_positive():
    path = Path(__file__).resolve().parents[1]/"assets/two_pass_wrench/inertia.json"
    estimate = json.loads(path.read_text())
    expected = np.diag(estimate["source_declared_local_inertia_diag_kg_m2"])
    assert np.linalg.eigvalsh(estimate["tensor_at_declared_com_kg_m2"]).min() > 0
    assert estimate["volume_m3"]*estimate["common_density_kg_m3"] == pytest.approx(.252)
    model, _ = make_two_pass_wrench_model()
    body = model.body("wrench")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, body.iquat)
    rotation = rotation.reshape(3, 3)
    measured = rotation @ np.diag(body.inertia) @ rotation.T
    assert np.allclose(measured, expected, rtol=0, atol=1e-12)


def test_passive_brake_is_capped_dissipative_and_callback_isolated():
    for speed in (-100, -1, -.001, 0, .001, 1, 100):
        torque = passive_brake_torque(speed)
        assert abs(torque) <= .003
        assert torque * speed <= 0
    assert passive_brake_torque(math.radians(10)) == pytest.approx(-.001)
    previous = mujoco.get_mjcb_passive()
    runtime = TwoPassWrenchRuntime()
    try:
        other = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size=".01"/></body></worldbody></mujoco>')
        data = mujoco.MjData(other)
        data.qvel[0] = 1
        mujoco.mj_forward(other, data)
        assert data.qfrc_passive[0] == 0
        with runtime._brake_scope():
            mujoco.mj_forward(other, data)
        assert data.qfrc_passive[0] == 0
        runtime.data.qvel[runtime._nut_dof] = 1
        runtime._physics_step()
        assert runtime.data.qvel[runtime._nut_dof] == pytest.approx(.925, abs=.003)
        assert np.count_nonzero(runtime.data.xfrc_applied) == 0
        assert np.count_nonzero(runtime.data.qfrc_applied) == 0
    finally:
        runtime.close()
    assert mujoco.get_mjcb_passive() is previous


def test_coasting_past_sixty_after_only_fifty_loaded_does_not_pass():
    e = TwoPassWrenchEvaluator(.24, 0)
    for i in range(1000):
        t = (i+1)*.002
        e.update(_sample(t, min(70, i*.2), jaw=i<=250, clear=i>250))
    assert not e.summary()["success"]
    assert e.summary()["passes"] == []


def test_brake_chains_and_restores_existing_callback_on_normal_and_error_exit():
    calls = []
    previous = mujoco.get_mjcb_passive()
    callback = lambda m, d: calls.append(m)
    mujoco.set_mjcb_passive(callback)
    runtime = None
    try:
        runtime = TwoPassWrenchRuntime()
        runtime._physics_step()
        assert calls
        assert mujoco.get_mjcb_passive() is callback
        with pytest.raises(RuntimeError):
            with runtime._brake_scope():
                raise RuntimeError("test")
        assert mujoco.get_mjcb_passive() is callback
        runtime.close()
        assert mujoco.get_mjcb_passive() is callback
    finally:
        if runtime is not None:
            runtime.close()
        mujoco.set_mjcb_passive(previous)


def test_withdraw_retention_is_relative_to_each_pass_and_cannot_skip_reengagement():
    e = TwoPassWrenchEvaluator(.24, 0)
    for i in range(1000):
        e.update(_sample((i+1)*.002, min(65, i*.2), jaw=i<350, clear=i>=350))
    assert len(e.summary()["passes"]) == 1
    for i in range(1000, 2000):
        e.update(_sample((i+1)*.002, 65, jaw=False, clear=True))
    assert len(e.summary()["passes"]) == 1
    assert not e.summary()["success"]


def _sample(t, angle, *, jaw=True, held=True, clear=False):
    return {"time_s": t, "nut_cw_deg": angle, "jaw_side_force_n": 1 if jaw else 0,
            "hand_tool_contacts": ["thumb", "index"] if held else [],
            "tool_support_contacts": [], "tool_nut_contact": jaw,
            "robot_nut_contact": False, "head_clearance_m": .04 if clear else 0,
            "brake_torque_nm": -.003, "wrench_pos_m": [0, 0, .3]}


def test_two_independent_passes_with_signed_loaded_advance_and_retention():
    e = TwoPassWrenchEvaluator(.24, 0)
    t = 0
    for baseline in (0, 62):
        for angle in np.linspace(baseline, baseline+62, 311):
            t += .002
            e.update(_sample(t, angle))
        for _ in range(510):
            t += .002
            e.update(_sample(t, baseline+62, jaw=False, clear=True))
    s = e.summary()
    assert s["success"]
    assert len(s["passes"]) == 2
    assert min(x["qualified_signed_cw_deg"] for x in s["passes"]) >= 50


def test_one_cumulative_turn_cannot_count_twice_and_reverse_motion_debits():
    e = TwoPassWrenchEvaluator(.24, 0)
    t = 0
    for angle in np.r_[np.linspace(0, 40, 201), np.linspace(40, 0, 201), np.linspace(0, 60, 301)]:
        t += .002
        e.update(_sample(t, angle))
    for _ in range(510):
        t += .002
        e.update(_sample(t, 60, jaw=False, clear=True))
    s = e.summary()
    assert not s["success"]
    assert len(s["passes"]) == 1
    assert s["passes"][0]["qualified_signed_cw_deg"] == pytest.approx(60)


def test_top_contact_or_unheld_or_direct_hand_contact_cannot_qualify():
    for held, jaw, direct in ((True, False, False), (False, True, False), (True, True, True)):
        e = TwoPassWrenchEvaluator(.24, 0)
        for i in range(1200):
            sample = _sample((i+1)*.002, min(120, i*.2), held=held, jaw=jaw, clear=i>700)
            sample["robot_nut_contact"] = direct
            e.update(sample)
        assert not e.summary()["success"]

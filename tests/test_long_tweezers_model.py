"""Source dimensions and mechanical invariants of the long200 migration."""

import mujoco
import numpy as np

from dexhand_agent.long_tweezers import LONG_TWEEZERS_SPEC, make_long_tweezers_model


def test_source_thin_leaves_mass_and_passive_hinge():
    model, data = make_long_tweezers_model()
    assert model.nu == 27 and model.neq == 0
    assert model.joint("tweezers_free").type == mujoco.mjtJoint.mjJNT_FREE
    assert model.joint("object_free").type == mujoco.mjtJoint.mjJNT_FREE
    for body, mass, handle in (("tweezers", .04337574850299401, [.008, .09, .001]),
                               ("tweezer_leaf", .024214071856287427, [.008, .05, .001])):
        assert np.isclose(model.body(body).mass[0], mass)
        name = "reference" if body == "tweezers" else "moving"
        assert np.allclose(model.geom(f"{name}_handle").size, handle)
        assert np.allclose(model.geom(f"tweezer_tip_{name}").size, [.00125, .01, .00035])
    hinge = model.joint("tweezer_leaf_hinge")
    assert np.allclose(hinge.range, [0, .18])
    assert np.isclose(model.jnt_stiffness[hinge.id], .4, rtol=1e-6)
    assert np.isclose(model.dof_damping[hinge.dofadr[0]], .0008)
    assert np.isclose(model.qpos_spring[hinge.qposadr[0]], .085)
    assert np.all(data.xfrc_applied == 0) and np.all(data.qfrc_applied == 0)
    robot = [model.joint(i).name for i in range(model.njnt)
             if model.joint(i).name.startswith(("joint", "rh_"))]
    assert len(robot) == 31


def test_tool_rack_perturbation_leaves_work_targets_fixed():
    base, _ = make_long_tweezers_model()
    shifted, _ = make_long_tweezers_model(perturbation={"dx_m": .005, "dy_m": -.005, "yaw_deg": 3})
    assert np.allclose(shifted.body("tweezers").pos - base.body("tweezers").pos, [.005, -.005, 0])
    assert not np.allclose(shifted.body("tool_rack").quat, base.body("tool_rack").quat)
    for name in ("small_object", "source_pedestal", "goal_tray"):
        assert np.array_equal(shifted.body(name).pos, base.body(name).pos)
    assert LONG_TWEEZERS_SPEC["variant"] == "long200_reargrip_spring4_v2"


def test_no_extra_handle_or_contact_attachment():
    model, _ = make_long_tweezers_model()
    for name in ("tweezers", "tweezer_leaf"):
        bid = model.body(name).id
        assert sum(model.geom_bodyid == bid) == 2
    assert np.isclose(model.body("small_object").mass[0], .00021491387)


def test_jointed_leaf_filter_matches_usd_collision_enabled_false_default():
    model, _ = make_long_tweezers_model()
    pairs = {frozenset((model.geom(int(a)).name, model.geom(int(b)).name))
             for a, b in zip(model.pair_geom1, model.pair_geom2)}
    assert frozenset(("reference_handle", "moving_handle")) not in pairs
    assert frozenset(("tweezer_tip_reference", "tweezer_tip_moving")) not in pairs

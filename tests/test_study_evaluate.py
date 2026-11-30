"""Independent physical-gate controls; synthetic traces are not robot demos."""

from copy import deepcopy

import pytest

from dexhand_agent.study_evaluate import StudyEvaluator


TASKS = ("spoon_scoop_transfer", "spatula_lift_transfer", "fork_hook_transfer",
         "mug_pour_transfer", "marker_button_press")


def trace(task):
    """Continuous 500 Hz trace with ordered contact, carry, release and withdrawal."""
    mug = task == "mug_pour_transfer"
    marker = task == "marker_button_press"
    result = []
    for tick in range(1501):
        t = tick * .002
        acquisition = min(t / .1, 1.)
        transfer = min(max((t - 1.2) / .4, 0.), 1.)
        withdrawn = min(max((t - 1.9) / .2, 0.), 1.)
        tool_pos = [.08 * transfer, -.06 * withdrawn, .20 + .04 * acquisition]
        contacts = ["thumb", "index"] if tick else []
        item = dict(time_s=t, tool_pos_m=tool_pos, tool_quat_wxyz=[1, 0, 0, 0],
                    tool_palm_relative_pos_m=[0, 0, .08],
                    tool_palm_relative_quat_wxyz=[1, 0, 0, 0],
                    hand_tool_contacts=contacts, tool_support_contacts=["rack"] if not tick else [],
                    hand_rack_contact=False, arm_rack_contact=False, arm_tool_contact=False,
                    robot_fixture_contact=False, robot_target_contact=False,
                    max_contact_force_n=2., max_penetration_m=.0001,
                    unauthorized_state_write=False, applied_object_force=False,
                    grasp_attachment=False, targets=[])
        if marker:
            displacement = .005 if 1.3 <= t <= 1.6 else 0.
            item.update(button_displacement_m=displacement, button_speed_m_s=0.,
                        working_end_button_contact=1.2 <= t < 1.8,
                        other_tool_button_contact=False,
                        button_working_end_clearance_m=.06 * withdrawn)
        else:
            for index in range(3 if mug else 1):
                contact = (t < 1.8) if mug else (1.2 <= t < 1.8)
                lift = .04 * acquisition if mug else .03 * min(max((t - 1.2) / .1, 0.), 1.)
                drop = .01 * min(max((t - 1.8) / .05, 0.), 1.)
                target = dict(id=f"target_{index}", pos_m=[.08 * transfer, .01 * index, .22 + lift - drop],
                              speed_m_s=0. if t >= 1.9 else .2,
                              source_support_contacts=["source"] if t < 1.2 and not mug else [],
                              goal_support=t >= 1.85,
                              working_end_contacts=["interior" if mug else "working"] if contact else [],
                              other_tool_contact=False, goal_distance_xy_m=.08 * (1 - transfer),
                              working_end_clearance_m=.06 * withdrawn,
                              inside_tool=mug and t < 1.8)
                item["targets"].append(target)
            if mug:
                item["mug_tilt_rad"] = .9 if t >= 1.7 else 0.
        result.append(item)
    return result


def evaluate(samples, task="spoon_scoop_transfer"):
    evaluator = StudyEvaluator(task, samples[0])
    for item in samples[1:]:
        evaluator.update(item)
    return evaluator.summary()


@pytest.mark.parametrize("task", TASKS)
def test_ordered_positive_physical_trace(task):
    summary = evaluate(trace(task), task)
    assert summary["success"], summary
    assert all(summary["criteria"].values())
    assert summary["metrics"]["samples"] == 1501


@pytest.mark.parametrize("field", ["robot_target_contact", "robot_fixture_contact", "arm_rack_contact", "arm_tool_contact",
                                  "unauthorized_state_write", "applied_object_force", "grasp_attachment"])
def test_forbidden_assistance_is_latched_even_after_clean_outcome(field):
    samples = trace(TASKS[0])
    samples[700][field] = True
    summary = evaluate(samples)
    assert not summary["success"]
    assert field in summary["violations"]


@pytest.mark.parametrize("field,value", [("max_contact_force_n", 25.001), ("max_penetration_m", .002001)])
def test_quality_violation_is_latched(field, value):
    samples = trace(TASKS[0])
    samples[700][field] = value
    assert not evaluate(samples)["success"]


def test_timestamp_gap_invalidates_acceptance_even_after_later_complete_dwell():
    samples = trace(TASKS[0])
    del samples[10]
    summary = evaluate(samples)
    assert not summary["success"]
    assert "sample_gap" in summary["violations"]


def test_oversampled_trace_does_not_satisfy_declared_500_hz_evidence():
    samples = trace(TASKS[0])
    samples[-1]["time_s"] -= .0001
    assert not evaluate(samples)["success"]


def test_invalid_sample_cannot_be_discarded_to_keep_completed_success():
    samples = trace(TASKS[0])
    evaluator = StudyEvaluator(TASKS[0], samples[0])
    for item in samples[1:]:
        evaluator.update(item)
    assert evaluator.summary()["success"]
    bad = deepcopy(samples[-1])
    bad["time_s"] += .002
    bad["max_penetration_m"] = float("nan")
    with pytest.raises(ValueError):
        evaluator.update(bad)
    assert not evaluator.summary()["success"]
    assert "invalid_sample" in evaluator.summary()["violations"]


def test_teleported_target_cannot_count_as_transfer():
    samples = trace(TASKS[0])
    samples[700]["targets"][0]["pos_m"][0] += .5
    summary = evaluate(samples)
    assert not summary["success"]
    assert "target_pose_jump" in summary["violations"]


def test_static_tool_and_moving_target_are_not_physical_carry():
    samples = trace(TASKS[0])
    for item in samples:
        item["tool_pos_m"][0] = 0.
    summary = evaluate(samples)
    assert not summary["success"]
    assert not summary["criteria"]["airborne_transfer"]


@pytest.mark.parametrize("task", TASKS[:3])
def test_wrong_working_area_cannot_create_a_demo(task):
    samples = trace(task)
    for item in samples:
        if item["targets"][0]["working_end_contacts"]:
            item["targets"][0]["working_end_contacts"] = []
            item["targets"][0]["other_tool_contact"] = True
    assert not evaluate(samples, task)["success"]


def test_supported_tool_never_qualifies_acquisition():
    samples = trace(TASKS[0])
    for item in samples:
        item["tool_support_contacts"] = ["rack"]
    summary = evaluate(samples)
    assert not summary["criteria"]["unsupported_tool_hold"]
    assert not summary["success"]


def test_one_finger_group_multiple_geometries_does_not_qualify_grasp():
    samples = trace(TASKS[0])
    for item in samples[1:]:
        item["hand_tool_contacts"] = ["thumb", "thumb"]
    assert not evaluate(samples)["criteria"]["unsupported_tool_hold"]


def test_hand_braced_on_rack_does_not_count_as_unsupported_hold():
    samples = trace(TASKS[0])
    for item in samples:
        item["hand_rack_contact"] = True
    assert not evaluate(samples)["success"]


def test_tool_braced_on_robot_arm_is_not_free_hold_with_two_finger_contacts():
    samples = trace(TASKS[0])
    for item in samples[1:]:
        item["arm_tool_contact"] = True
    summary = evaluate(samples)
    assert not summary["criteria"]["unsupported_tool_hold"]
    assert "arm_tool_contact" in summary["violations"]
    assert not summary["success"]


def test_dropped_then_reacquired_tool_is_not_retained():
    samples = trace(TASKS[0])
    samples[650]["hand_tool_contacts"] = []
    summary = evaluate(samples)
    assert not summary["success"]
    assert "tool_retention_lost" in summary["violations"]


def test_high_drop_into_receiver_is_not_controlled_release():
    samples = trace(TASKS[0])
    for item in samples:
        if item["time_s"] >= 1.8:
            item["targets"][0]["pos_m"][2] -= .05 * min((item["time_s"] - 1.8) / .1, 1.)
    assert not evaluate(samples)["success"]


def test_earlier_good_release_cannot_rescue_later_high_drop():
    samples = trace(TASKS[0])
    for item in samples:
        t = item["time_s"]
        target = item["targets"][0]
        if 2. <= t < 2.3:
            target["working_end_contacts"] = ["working"]
            target["goal_support"] = False
            target["pos_m"][2] = .24 + .05 * min((t - 2.) / .1, 1.)
        elif t >= 2.3:
            target["pos_m"][2] = .29 - .05 * min((t - 2.3) / .1, 1.)
    assert not evaluate(samples)["success"]


def test_final_robot_target_contact_revokes_completed_success():
    samples = trace(TASKS[0])
    samples[-1]["robot_target_contact"] = True
    assert not evaluate(samples)["success"]


def test_unstable_palm_relative_tool_cannot_satisfy_terminal_dwell():
    samples = trace(TASKS[0])
    for item in samples:
        if item["time_s"] > 1.9:
            item["tool_palm_relative_pos_m"][0] = .03 * (item["time_s"] - 1.9)
    summary = evaluate(samples)
    assert not summary["criteria"]["supported_release_retained_withdraw"]
    assert not summary["success"]


def test_mug_must_transfer_every_identified_bead():
    samples = trace("mug_pour_transfer")
    for item in samples:
        item["targets"][2]["goal_support"] = False
    assert not evaluate(samples, "mug_pour_transfer")["success"]


def test_upright_mug_dump_and_beads_without_initial_containment_fail():
    samples = trace("mug_pour_transfer")
    for item in samples:
        item["mug_tilt_rad"] = 0.
    assert not evaluate(samples, "mug_pour_transfer")["success"]
    samples = trace("mug_pour_transfer")
    samples[0]["targets"][0]["inside_tool"] = False
    assert not evaluate(samples, "mug_pour_transfer")["success"]


def test_mug_normal_gravity_pour_does_not_require_rim_collision():
    samples = trace("mug_pour_transfer")
    assert all("rim" not in target["working_end_contacts"] for item in samples for target in item["targets"])
    assert evaluate(samples, "mug_pour_transfer")["success"]


def test_tilting_empty_mug_after_beads_exit_is_not_pouring():
    samples = trace("mug_pour_transfer")
    for item in samples:
        item["mug_tilt_rad"] = .9 if item["time_s"] >= 2. else 0.
    assert not evaluate(samples, "mug_pour_transfer")["success"]


def test_mug_tilt_must_precede_departure_of_every_bead():
    samples = trace("mug_pour_transfer")
    for item in samples:
        item["mug_tilt_rad"] = .9 if item["time_s"] >= 1.8 else 0.
        if item["time_s"] >= 1.75:
            item["targets"][0]["inside_tool"] = False
            item["targets"][0]["working_end_contacts"] = []
    assert not evaluate(samples, "mug_pour_transfer")["success"]


def test_button_requires_tip_contact_press_release_and_withdrawal():
    for field, value in (("working_end_button_contact", False), ("button_displacement_m", 0.),
                         ("button_working_end_clearance_m", 0.)):
        samples = trace("marker_button_press")
        for item in samples:
            item[field] = value
        assert not evaluate(samples, "marker_button_press")["success"]


@pytest.mark.parametrize("change", ["nan", "duplicate", "missing", "target_id"])
def test_invalid_sample_evidence_is_rejected(change):
    samples = trace(TASKS[0])
    bad = deepcopy(samples[1])
    if change == "nan":
        bad["max_contact_force_n"] = float("nan")
    elif change == "duplicate":
        bad["time_s"] = samples[0]["time_s"]
    elif change == "missing":
        del bad["targets"][0]["working_end_contacts"]
    else:
        bad["targets"][0]["id"] = "unexpected_target"
    evaluator = StudyEvaluator(TASKS[0], samples[0])
    with pytest.raises((ValueError, KeyError)):
        evaluator.update(bad)

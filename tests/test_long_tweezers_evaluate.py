"""False-positive controls for the independent long tweezers evaluator."""

from dexhand_agent.long_tweezers_evaluate import LongTweezersEvaluator

import pytest


def sample(t, **changes):
    result = dict(time_s=t, tool_pos_m=[0, 0, .3], object_pos_m=[0, 0, .25],
                  hand_tool_contacts=["thumb", "ring"], tool_support_contacts=[],
                  object_tip_contacts=[], object_other_tool_contact=False,
                  tool_object_contact=False, object_fixture_contacts=["source_top"],
                  object_goal_support=False, robot_object_contact=False,
                  robot_fixture_contact=False, max_tip_penetration_m=0.,
                  max_hand_tool_penetration_m=0., object_speed_m_s=0.,
                  tip_object_clearance_m=.06, object_to_goal_xy_m=.1,
                  tool_palm_relative_pos_m=[0, 0, .08],
                  tool_palm_relative_quat_wxyz=[1, 0, 0, 0])
    result.update(changes)
    return result


def test_penetration_limits_cannot_be_rescued_by_later_good_samples():
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25])
    evaluator.update(sample(0.002, max_tip_penetration_m=.000151))
    evaluator.update(sample(.004))
    assert "tip_penetration" in evaluator.summary()["violations"]
    assert not evaluator.summary()["success"]


def test_single_tip_scoop_is_not_airborne_carry():
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25])
    for i in range(1601):
        evaluator.update(sample(i * .002, object_pos_m=[.1, 0, .30],
                                object_fixture_contacts=[], object_tip_contacts=["reference"],
                                tool_object_contact=True))
    assert not evaluator.summary()["criteria"]["airborne_carry_half_second"]


def test_continuity_gap_does_not_count_as_two_second_hold():
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25])
    evaluator.update(sample(.002))
    evaluator.update(sample(2.1))
    assert not evaluator.summary()["criteria"]["tool_lift_hold_2s"]


def test_hand_braced_on_acquisition_rack_is_not_free_tool_hold():
    evaluator = LongTweezersEvaluator(.2,.25,[0,0,.25])
    for i in range(1101):
        evaluator.update(sample(i*.002,hand_rack_contact=True))
    assert not evaluator.summary()["criteria"]["tool_lift_hold_2s"]


def test_ordered_complete_physical_trace_and_latched_hand_aid():
    initial = sample(0, tool_pos_m=[0, 0, .2], hand_tool_contacts=[],
                     tool_support_contacts=["rack_front"])
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25], initial)
    for i in range(1, 1101):
        evaluator.update(sample(i * .002))
    for i in range(1101, 1501):
        evaluator.update(sample(i * .002, object_pos_m=[.1, 0, .29],
                                object_fixture_contacts=[], object_tip_contacts=["reference", "moving"],
                                tool_object_contact=True, object_to_goal_xy_m=0.))
    for i in range(1501, 2101):
        evaluator.update(sample(i * .002, object_pos_m=[.1, 0, .28], object_fixture_contacts=[],
                                object_goal_support=True, object_to_goal_xy_m=0.))
    assert evaluator.summary()["success"]
    evaluator.update(sample(4.204, robot_object_contact=True))
    assert not evaluator.summary()["success"]
    assert not evaluator.summary()["criteria"]["object_tool_outcome"]


def test_nonfinite_penetration_is_an_invalid_measurement():
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25])
    with pytest.raises(ValueError, match="finite"):
        evaluator.update(sample(.002, max_tip_penetration_m=float("nan")))


def test_high_airborne_drop_into_tray_is_not_normal_release():
    initial = sample(0, tool_pos_m=[0, 0, .2], hand_tool_contacts=[], tool_support_contacts=["rack_front"])
    evaluator = LongTweezersEvaluator(.2, .25, [0, 0, .25], initial)
    for i in range(1, 1101):
        evaluator.update(sample(i*.002))
    for i in range(1101, 1501):
        evaluator.update(sample(i*.002, object_pos_m=[.1, 0, .29], object_fixture_contacts=[],
                                object_tip_contacts=["reference", "moving"], tool_object_contact=True,
                                object_to_goal_xy_m=0.))
    for i in range(1501, 2201):
        evaluator.update(sample(i*.002, object_pos_m=[.1, 0, .16], object_fixture_contacts=[],
                                object_goal_support=True, object_to_goal_xy_m=0.))
    assert not evaluator.summary()["criteria"]["object_tool_outcome"]

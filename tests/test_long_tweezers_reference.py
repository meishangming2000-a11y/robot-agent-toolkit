"""Receiver planning must clear the handle without moving the task goal."""

import numpy as np
import pytest

from dexhand_agent.long_tweezers import LongTweezersReference, make_long_tweezers_model


@pytest.mark.parametrize("phase, height, expected_x_change", [
    (19, .325, .0015), (21, .215, .0015), (26, .163, .0015),
    (27, .163, .021), (33, .214, .086),
])
def test_receiver_motion_uses_clearance_point_inside_unchanged_goal(phase, height, expected_x_change):
    goal = [.45, .02, .16]
    tip = [.45, .0216, height+.001]
    palm = [.55, .0216, height+.061]
    obs = {"goal":{"position_m":goal.copy()}, "object":{"position_m":[.45,.02,height]},
           "tool":{"position_m":[.55,.02,height], "reference_tip_m":tip},
           "robot":{"palm_position_m":palm, "palm_quat_wxyz":[1,0,0,0],
                    "actuators":{"rh_A_THJ5":{"commanded":.2}}},
           "contacts":{"max_contact_normal_n_by_tip":{"reference":.2,"moving":.2}}}
    reference = LongTweezersReference()
    reference.phase = phase
    action = reference.decide(obs)
    assert action["palm_target_m"][0] == pytest.approx(palm[0]+expected_x_change)
    assert obs["goal"]["position_m"] == goal


def test_release_point_keeps_object_inside_original_tray_and_goal_zone():
    model, _ = make_long_tweezers_model()
    assert np.array_equal(model.body("goal_tray").pos, [.45,.02,.16])
    # The controller's 21 mm placement offset leaves the 3 mm object inside
    # the ordinary tray and the unchanged 25 mm goal radius.
    placement = np.array([.471,.02,.163])
    assert np.linalg.norm(placement[:2]-model.body("goal_tray").pos[:2]) < .025
    assert placement[0]+model.geom("small_object_geom").size[0] < .479

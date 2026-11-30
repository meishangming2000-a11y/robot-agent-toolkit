"""Independent ordered physical gates for the private public-scan study.

Consumes complete 500 Hz physical samples, never actor decisions or references.
Synthetic unit traces only test these gates; qualification still needs actual
physics, audited force/state-write paths and dynamics replay before any trial.
"""

import math

import numpy as np


TASK_TARGET_COUNTS = {"spoon_scoop_transfer": 1, "spatula_lift_transfer": 1,
                      "fork_hook_transfer": 1, "mug_pour_transfer": 3,
                      "marker_button_press": 0}
SAMPLE_FIELDS = ("time_s", "tool_pos_m", "tool_quat_wxyz", "tool_palm_relative_pos_m",
                 "tool_palm_relative_quat_wxyz", "hand_tool_contacts", "tool_support_contacts",
                 "hand_rack_contact", "arm_rack_contact", "arm_tool_contact", "robot_fixture_contact", "robot_target_contact",
                 "max_contact_force_n", "max_penetration_m", "unauthorized_state_write",
                 "applied_object_force", "grasp_attachment", "targets")
TARGET_FIELDS = ("id", "pos_m", "speed_m_s", "source_support_contacts", "goal_support",
                 "working_end_contacts", "other_tool_contact", "goal_distance_xy_m",
                 "working_end_clearance_m", "inside_tool")
BUTTON_FIELDS = ("button_displacement_m", "button_speed_m_s", "working_end_button_contact",
                 "other_tool_button_contact", "button_working_end_clearance_m")


class StudyEvaluator:
    """Whole-episode quality plus ordered acquisition, interaction and release.

    Geometry/contact labels come from the frozen scene, not actor assertions.
    Audit flags are necessary checks, not proof against a dishonest producer.
    """

    PROTOCOL_VERSION = 1

    def __init__(self, task_id, initial_sample):
        if task_id not in TASK_TARGET_COUNTS:
            raise ValueError("Unknown study task")
        self.task_id = task_id
        self.mug = task_id == "mug_pour_transfer"
        self.marker = task_id == "marker_button_press"
        self.criteria = dict.fromkeys(("initial_qualification", "unsupported_tool_hold",
                                      "working_end_interaction", "supported_release_retained_withdraw"), False)
        self.criteria["button_press" if self.marker else "airborne_transfer"] = False
        if self.mug:
            self.criteria["pour_tilt_and_exit"] = False
        self.violations = []
        self.samples = 0
        self.last_time = None
        self._previous = None
        self._starts, self._anchors = {}, {}
        self.best = {"hold": 0., "carry": 0., "press": 0., "terminal": 0.}
        self.peak_force = self.max_penetration = 0.
        self.max_target_transfer = self.max_tool_transfer = 0.
        self._target_ids = None
        self._last_contact = {}
        self._normal_release = set()
        self._previous_inside, self._last_inside_tilt = {}, {}
        self._pour_exits = set()
        self._initial = None
        self._validate(initial_sample)
        self._initial = self._positions(initial_sample)
        self._target_ids = tuple(target["id"] for target in initial_sample["targets"])
        self.update(initial_sample)

    @staticmethod
    def _positions(sample):
        return {"tool": np.array(sample["tool_pos_m"], dtype=float),
                **{target["id"]: np.array(target["pos_m"], dtype=float) for target in sample["targets"]}}

    @staticmethod
    def _number(value, name, *, nonnegative=True):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a finite scalar")
        if not math.isfinite(value) or (nonnegative and value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")

    @staticmethod
    def _vector(value, size, name):
        vector = np.asarray(value, dtype=float)
        if vector.shape != (size,) or not np.isfinite(vector).all():
            raise ValueError(f"{name} must have {size} finite values")
        if size == 4 and not math.isclose(float(np.linalg.norm(vector)), 1., abs_tol=.001):
            raise ValueError(f"{name} must be a unit quaternion")

    @staticmethod
    def _boolean(value, name):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")

    @staticmethod
    def _labels(value, name):
        if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) for v in value):
            raise ValueError(f"{name} must be a list of labels")

    def _validate(self, sample):
        for key in SAMPLE_FIELDS:
            sample[key]
        for key in ("time_s", "max_contact_force_n", "max_penetration_m"):
            self._number(sample[key], key)
        for key in ("tool_pos_m", "tool_palm_relative_pos_m"):
            self._vector(sample[key], 3, key)
        for key in ("tool_quat_wxyz", "tool_palm_relative_quat_wxyz"):
            self._vector(sample[key], 4, key)
        for key in ("hand_tool_contacts", "tool_support_contacts"):
            self._labels(sample[key], key)
        if set(sample["hand_tool_contacts"]) - {"thumb", "index", "middle", "ring", "little", "palm"}:
            raise ValueError("hand_tool_contacts must contain distinct anatomical group labels")
        for key in ("hand_rack_contact", "arm_rack_contact", "arm_tool_contact", "robot_fixture_contact", "robot_target_contact",
                    "unauthorized_state_write", "applied_object_force", "grasp_attachment"):
            self._boolean(sample[key], key)
        targets = sample["targets"]
        if not isinstance(targets, list) or len(targets) != TASK_TARGET_COUNTS[self.task_id]:
            raise ValueError("Fixed target count differs from task contract")
        ids = []
        for target in targets:
            for key in TARGET_FIELDS:
                target[key]
            if not isinstance(target["id"], str) or not target["id"] or target["id"] == "tool":
                raise ValueError("Target IDs must be nonempty and distinct from tool")
            ids.append(target["id"])
            self._vector(target["pos_m"], 3, "target.pos_m")
            for key in ("speed_m_s", "goal_distance_xy_m", "working_end_clearance_m"):
                self._number(target[key], f"target.{key}")
            for key in ("source_support_contacts", "working_end_contacts"):
                self._labels(target[key], f"target.{key}")
            for key in ("goal_support", "other_tool_contact", "inside_tool"):
                self._boolean(target[key], f"target.{key}")
        if len(set(ids)) != len(ids) or (self._target_ids is not None and tuple(ids) != self._target_ids):
            raise ValueError("Target identities/order differ from initial fixed contract")
        if self.mug:
            self._number(sample["mug_tilt_rad"], "mug_tilt_rad")
        if self.marker:
            for key in BUTTON_FIELDS:
                sample[key]
            for key in ("button_displacement_m", "button_speed_m_s", "button_working_end_clearance_m"):
                self._number(sample[key], key)
            for key in ("working_end_button_contact", "other_tool_button_contact"):
                self._boolean(sample[key], key)
        t = sample["time_s"]
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("time_s must be strictly increasing")

    def _violate(self, name):
        if name not in self.violations:
            self.violations.append(name)

    def _dwell(self, name, condition, sample, *, target_stability=False):
        """Restart on any failed condition or drift; measure actual elapsed time."""
        t = sample["time_s"]
        if not condition:
            self._starts.pop(name, None)
            self._anchors.pop(name, None)
            return 0.
        position = np.asarray(sample["tool_palm_relative_pos_m"])
        quaternion = np.asarray(sample["tool_palm_relative_quat_wxyz"])
        w, x, y, z = sample["tool_quat_wxyz"]
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        relative = [rotation.T @ (np.asarray(target["pos_m"]) - sample["tool_pos_m"])
                    for target in sample["targets"]]
        anchor = self._anchors.get(name)
        stable = anchor is not None and np.linalg.norm(position-anchor[0]) <= .005 + 1e-12
        stable = stable and abs(float(np.dot(quaternion, anchor[1]))) >= math.cos(math.radians(5)/2) - 1e-12
        if stable and target_stability:
            stable = all(np.linalg.norm(a-b) <= .025 + 1e-12 for a, b in zip(relative, anchor[2]))
        if not stable:
            self._starts[name] = t
            self._anchors[name] = (position.copy(), quaternion.copy(), relative)
        elapsed = t - self._starts[name]
        self.best[name] = max(self.best[name], elapsed)
        return elapsed

    def _initial_valid(self, sample):
        common = (sample["tool_support_contacts"] and not sample["hand_tool_contacts"]
                  and not sample["arm_tool_contact"] and not sample["robot_target_contact"] and not sample["robot_fixture_contact"])
        if self.marker:
            return bool(common and sample["button_displacement_m"] <= .001
                        and not sample["working_end_button_contact"] and not sample["other_tool_button_contact"])
        targets = sample["targets"]
        supported = all(target["inside_tool"] and target["working_end_contacts"] for target in targets) if self.mug else all(
            target["source_support_contacts"] and not target["working_end_contacts"] for target in targets)
        return bool(common and supported and all(not target["goal_support"] and not target["other_tool_contact"] for target in targets))

    def update(self, sample):
        try:
            self._validate(sample)
        except (ValueError, KeyError, TypeError, OverflowError):
            self._violate("invalid_sample")
            raise
        t = sample["time_s"]
        gap = self.last_time is not None and t - self.last_time > .002000001
        if self.last_time is not None and t - self.last_time < .001999999:
            self._violate("sample_rate")
        if gap:
            self._violate("sample_gap")
            self._starts.clear()
            self._anchors.clear()
        positions = self._positions(sample)
        if self._previous is not None:
            for name, position in positions.items():
                if np.linalg.norm(position-self._previous[name]) > 5 * (t-self.last_time) + 1e-9:
                    self._violate("tool_pose_jump" if name == "tool" else "target_pose_jump")
        self.peak_force = max(self.peak_force, sample["max_contact_force_n"])
        self.max_penetration = max(self.max_penetration, sample["max_penetration_m"])
        for name, value, limit in (("contact_force", self.peak_force, 25.),
                                    ("penetration", self.max_penetration, .002)):
            if value > limit + 1e-12:
                self._violate(name)
        for name in ("arm_rack_contact", "arm_tool_contact", "robot_fixture_contact", "robot_target_contact",
                     "unauthorized_state_write", "applied_object_force", "grasp_attachment"):
            if sample[name]:
                self._violate(name)
        if self.samples == 0:
            self.criteria["initial_qualification"] = self._initial_valid(sample)
        held = len(set(sample["hand_tool_contacts"])) >= 2
        free = not sample["tool_support_contacts"] and not sample["hand_rack_contact"] and not sample["arm_tool_contact"]
        acquired = self.criteria["unsupported_tool_hold"]
        if acquired and sample["hand_rack_contact"]:
            self._violate("post_acquisition_hand_rack_contact")
        if acquired and not sample["hand_tool_contacts"]:
            self._violate("tool_retention_lost")
        interacting = sample["working_end_button_contact"] if self.marker else any(
            target["working_end_contacts"] for target in sample["targets"])
        if interacting and not acquired and not self.mug:
            self._violate("out_of_order_interaction")
        lifted = positions["tool"][2] - self._initial["tool"][2] >= .02 - 1e-12
        if self._dwell("hold", held and free and lifted and (self.mug or not interacting), sample) >= 1 - 1e-9:
            self.criteria["unsupported_tool_hold"] = True
        if self.marker:
            self._button(sample, held and free)
        else:
            self._transfer(sample, positions, held and free)
        self.last_time, self._previous = t, positions
        self.samples += 1

    def _transfer(self, sample, positions, retained):
        acquired = self.criteria["unsupported_tool_hold"]
        targets = sample["targets"]
        if any(target["other_tool_contact"] for target in targets):
            self._violate("wrong_working_end_contact")
        working = all(target["inside_tool"] if self.mug else target["working_end_contacts"] for target in targets)
        if acquired and retained and working:
            self.criteria["working_end_interaction"] = True
        carry = (acquired and retained and working and all(
            not target["source_support_contacts"] and not target["goal_support"]
            and positions[target["id"]][2]-self._initial[target["id"]][2] >= .015 - 1e-12 for target in targets))
        elapsed = self._dwell("carry", carry, sample, target_stability=True)
        tool_transfer = float(np.linalg.norm((positions["tool"]-self._initial["tool"])[:2]))
        target_transfer = min(float(np.linalg.norm((positions[target["id"]]-self._initial[target["id"]])[:2])) for target in targets)
        if carry:
            self.max_tool_transfer = max(self.max_tool_transfer, tool_transfer)
            self.max_target_transfer = max(self.max_target_transfer, target_transfer)
        if elapsed >= .25 - 1e-9 and tool_transfer >= .04 - 1e-12 and target_transfer >= .06 - 1e-12:
            self.criteria["airborne_transfer"] = True
        for target in targets:
            identity = target["id"]
            self._normal_release.discard(identity)
            contact = target["inside_tool"] if self.mug else bool(target["working_end_contacts"])
            if self.mug:
                if contact:
                    self._pour_exits.discard(identity)
                    self._last_inside_tilt[identity] = sample["mug_tilt_rad"]
                elif self._previous_inside.get(identity, False):
                    tilted = max(sample["mug_tilt_rad"], self._last_inside_tilt[identity]) >= math.pi/4
                    if self.criteria["airborne_transfer"] and retained and tilted:
                        self._pour_exits.add(identity)
                self._previous_inside[identity] = bool(contact)
            if acquired and retained and contact:
                self._last_contact[identity] = (float(target["pos_m"][2]), target["goal_distance_xy_m"])
            previous = self._last_contact.get(identity)
            if previous and target["goal_support"] and not contact:
                drop = previous[0] - target["pos_m"][2]
                if -.002 <= drop <= (.15 if self.mug else .02) + 1e-12 and previous[1] <= .025 + 1e-12:
                    self._normal_release.add(identity)
        if self.mug:
            self.criteria["pour_tilt_and_exit"] = (len(self._pour_exits) == len(targets)
                                                   and all(not target["inside_tool"] for target in targets))
        terminal = (self.criteria["airborne_transfer"] and retained
                    and (not self.mug or self.criteria["pour_tilt_and_exit"])
                    and len(self._normal_release) == len(targets)
                    and all(target["goal_support"] and not target["source_support_contacts"]
                            and not target["working_end_contacts"] and not target["inside_tool"]
                            and target["goal_distance_xy_m"] <= .025 and target["speed_m_s"] < .02
                            and target["working_end_clearance_m"] >= .04 for target in targets))
        self.criteria["supported_release_retained_withdraw"] = self._dwell("terminal", terminal, sample) >= .5 - 1e-9

    def _button(self, sample, retained):
        acquired = self.criteria["unsupported_tool_hold"]
        if sample["other_tool_button_contact"]:
            self._violate("wrong_working_end_contact")
        working = sample["working_end_button_contact"]
        if acquired and retained and working:
            self.criteria["working_end_interaction"] = True
        press = acquired and retained and working and sample["button_displacement_m"] >= .004
        if self._dwell("press", press, sample) >= .1 - 1e-9:
            self.criteria["button_press"] = True
        terminal = (self.criteria["button_press"] and retained and not working
                    and not sample["other_tool_button_contact"] and sample["button_displacement_m"] <= .001
                    and sample["button_speed_m_s"] < .02 and sample["button_working_end_clearance_m"] >= .04)
        self.criteria["supported_release_retained_withdraw"] = self._dwell("terminal", terminal, sample) >= .5 - 1e-9

    def summary(self):
        return {"task_id": self.task_id, "protocol_version": self.PROTOCOL_VERSION,
                "success": all(self.criteria.values()) and not self.violations,
                "criteria": dict(self.criteria), "violations": list(self.violations),
                "metrics": {"samples": self.samples, "last_time_s": self.last_time,
                            "max_contact_force_n": self.peak_force, "max_penetration_m": self.max_penetration,
                            "qualified_target_transfer_m": self.max_target_transfer,
                            "qualified_tool_transfer_m": self.max_tool_transfer,
                            "normal_release_target_ids": sorted(self._normal_release),
                            "best_continuous_s": dict(self.best)}}

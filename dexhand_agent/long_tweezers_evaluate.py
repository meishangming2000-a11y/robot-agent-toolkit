"""Independent physical gates for the legacy long200 tweezers migration."""

import math

import numpy as np


class LongTweezersEvaluator:
    """Ordered, continuous gates; penetration and forbidden contact are latched."""

    PROTOCOL_VERSION = 1

    def __init__(self, initial_tool_height_m, initial_object_height_m,
                 initial_object_position_m, initial_sample=None):
        self.tool_z = float(initial_tool_height_m)
        self.object_z = float(initial_object_height_m)
        self.object_start = np.asarray(initial_object_position_m)
        self.criteria = dict.fromkeys(("initial_rack_and_separation", "tool_lift_hold_2s",
                                     "object_tool_outcome", "airborne_carry_half_second",
                                     "tip_penetration", "hand_tool_penetration"), False)
        self.criteria.update(tip_penetration=True, hand_tool_penetration=True)
        self.violations = []
        self.started = {"hold": None, "carry": None, "terminal": None}
        self.best = dict.fromkeys(self.started, 0.)
        self.last_time = None
        self.samples = 0
        self.max_tip = self.max_hand = self.max_lift = self.max_transfer = 0.
        self._retention_position = None
        self._retention_quat = None
        self._last_bilateral_height = None
        self._last_bilateral_goal_distance = None
        self.normal_release = False
        if initial_sample is not None:
            self.update(initial_sample)

    def _interval(self, name, condition, time_s, gap):
        if gap or not condition:
            self.started[name] = None
        if condition:
            if self.started[name] is None:
                self.started[name] = time_s
            self.best[name] = max(self.best[name], time_s - self.started[name])
            return time_s - self.started[name]
        return 0.

    def _violate(self, name):
        if name not in self.violations:
            self.violations.append(name)

    def update(self, sample):
        t = float(sample["time_s"])
        for name in ("tool_pos_m", "object_pos_m", "max_tip_penetration_m", "max_hand_tool_penetration_m",
                     "object_speed_m_s", "tip_object_clearance_m", "object_to_goal_xy_m",
                     "tool_palm_relative_pos_m", "tool_palm_relative_quat_wxyz"):
            if not np.isfinite(np.asarray(sample[name], dtype=float)).all():
                raise ValueError(f"{name} must be finite")
        if not math.isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("time_s must be finite and strictly increasing")
        gap = self.last_time is not None and t - self.last_time > .020000001
        if self.samples == 0:
            self.criteria["initial_rack_and_separation"] = bool(
                sample["tool_support_contacts"] and sample["object_fixture_contacts"]
                and not sample["tool_object_contact"] and not sample["robot_object_contact"]
                and not sample["hand_tool_contacts"])
        self.max_tip = max(self.max_tip, sample["max_tip_penetration_m"])
        self.max_hand = max(self.max_hand, sample["max_hand_tool_penetration_m"])
        for key, value, limit in (("tip_penetration", self.max_tip, .00015),
                                  ("hand_tool_penetration", self.max_hand, .002)):
            if value > limit + 1e-12:
                self.criteria[key] = False
                self._violate(key)
        for key in ("robot_object_contact", "robot_fixture_contact"):
            if sample[key]:
                self._violate(key)
        held = len(set(sample["hand_tool_contacts"])) >= 2
        hand_rack = sample.get("hand_rack_contact",False)
        free = not sample["tool_support_contacts"] and not hand_rack
        if hand_rack and self.criteria["tool_lift_hold_2s"]:
            self._violate("robot_fixture_contact")
        if self._interval("hold", held and free and sample["tool_pos_m"][2] - self.tool_z >= .02
                          and not sample["tool_object_contact"], t, gap) >= 2 - 1e-9:
            self.criteria["tool_lift_hold_2s"] = True
        object_pos = np.asarray(sample["object_pos_m"])
        lift = float(object_pos[2] - self.object_z)
        transfer = float(np.linalg.norm(object_pos[:2] - self.object_start[:2]))
        bilateral = {"reference", "moving"}.issubset(sample["object_tip_contacts"])
        if bilateral and held and free:
            self.normal_release = False
            self._last_bilateral_height = float(object_pos[2])
            self._last_bilateral_goal_distance = sample["object_to_goal_xy_m"]
        if sample["object_goal_support"] and not sample["tool_object_contact"] and self._last_bilateral_height is not None:
            self.normal_release |= (abs(self._last_bilateral_height-object_pos[2]) <= .020
                                    and self._last_bilateral_goal_distance <= .025)
        carry = (self.criteria["tool_lift_hold_2s"] and held and free and bilateral
                 and not sample["object_other_tool_contact"]
                 and not sample["object_fixture_contacts"] and not sample["object_goal_support"]
                 and not sample["robot_object_contact"] and lift >= .035)
        if carry:
            self.max_lift = max(self.max_lift, lift)
            self.max_transfer = max(self.max_transfer, transfer)
        if self._interval("carry", carry, t, gap) >= .5 - 1e-9:
            self.criteria["airborne_carry_half_second"] = True
        retained = held and free
        rel = np.asarray(sample["tool_palm_relative_pos_m"])
        quat = np.asarray(sample["tool_palm_relative_quat_wxyz"])
        terminal = (self.criteria["airborne_carry_half_second"] and self.max_transfer >= .085 and self.normal_release
                    and retained and sample["object_goal_support"]
                    and not sample["object_fixture_contacts"]
                    and sample["object_to_goal_xy_m"] <= .025
                    and sample["object_speed_m_s"] < .02
                    and not sample["tool_object_contact"]
                    and not sample["robot_object_contact"]
                    and sample["tip_object_clearance_m"] >= .04)
        if not terminal or gap or self._retention_position is None:
            self._retention_position, self._retention_quat = rel.copy(), quat.copy()
        retained &= (np.linalg.norm(rel - self._retention_position) <= .005
                     and abs(float(np.dot(quat, self._retention_quat))) >= math.cos(math.radians(5) / 2))
        self.criteria["object_tool_outcome"] = self._interval("terminal", terminal and retained, t, gap) >= 1 - 1e-9
        self.last_time, self.samples = t, self.samples + 1

    def summary(self):
        return {"task_id": "long_tweezers_transfer", "protocol_version": self.PROTOCOL_VERSION,
                "success": all(self.criteria.values()) and not self.violations,
                "criteria": dict(self.criteria), "violations": list(self.violations),
                "metrics": {"samples": self.samples, "last_time_s": self.last_time,
                            "max_tip_penetration_m": self.max_tip,
                            "max_hand_tool_penetration_m": self.max_hand,
                            "qualified_object_lift_m": self.max_lift,
                            "qualified_object_transfer_m": self.max_transfer,
                            "normal_release_near_receiver": bool(self.normal_release),
                            "best_continuous_s": dict(self.best)}}

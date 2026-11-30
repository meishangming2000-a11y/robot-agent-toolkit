"""Action-independent, signed, two-stroke wrench evidence evaluator."""

import math


class TwoPassWrenchEvaluator:
    PROTOCOL_VERSION = 1

    def __init__(self, initial_height_m, initial_nut_angle_rad=0):
        self.initial_height_m = float(initial_height_m)
        self.initial_cw = -math.degrees(initial_nut_angle_rad)
        self.previous = None
        self.current = None
        self.passes = []
        self.violations = []
        self.samples = 0
        self.max_lift_m = 0
        self.precontact_drift_deg = 0
        self.ever_contact = False
        self.pending_baseline = None

    def update(self, sample):
        t, angle = float(sample["time_s"]), float(sample["nut_cw_deg"])
        if not math.isfinite(t) or not math.isfinite(angle) or (self.previous and t <= self.previous["time_s"]):
            raise ValueError("Finite angle and strictly increasing time required")
        gap = self.previous is not None and t-self.previous["time_s"] > .020000001
        if gap and "audit_gap" not in self.violations:
            self.violations.append("audit_gap")
        contacts = set(sample["hand_tool_contacts"])
        held = "thumb" in contacts and bool(contacts & {"index", "middle", "ring", "little"})
        free = not sample["tool_support_contacts"]
        lift = sample["wrench_pos_m"][2]-self.initial_height_m
        self.max_lift_m = max(self.max_lift_m, lift)
        qualified = held and free and sample["jaw_side_force_n"] > .02 and abs(sample["brake_torque_nm"]) > 0
        if (sample.get("xfrc_applied_max", 0) or sample.get("qfrc_applied_max", 0)) and "applied_force" not in self.violations:
            self.violations.append("applied_force")
        if sample["robot_nut_contact"] and "robot_nut_contact" not in self.violations:
            self.violations.append("robot_nut_contact")
        if not self.ever_contact and not sample["tool_nut_contact"]:
            self.precontact_drift_deg = max(self.precontact_drift_deg, abs(angle-self.initial_cw))
        self.ever_contact |= bool(sample["tool_nut_contact"])
        if self.current is None and self.pending_baseline is None and sample["tool_nut_contact"]:
            self.pending_baseline = self.initial_cw if not self.passes else self.previous["nut_cw_deg"]
        if self.current is None and len(self.passes) < 2 and qualified and self.max_lift_m >= .02:
            baseline = self.pending_baseline
            self.current = {"baseline_cw_deg": baseline, "start_s": t, "peak_relative_cw_deg": 0.,
                            "qualified_signed_cw_deg": 0., "retained_relative_cw_deg": None,
                            "retained_s": 0., "passed": False, "_exit_start": None}
        if self.current is not None:
            p = self.current
            relative = angle-p["baseline_cw_deg"]
            if qualified:
                p["peak_relative_cw_deg"] = max(p["peak_relative_cw_deg"], relative)
            if qualified and not gap and self.previous:
                p["qualified_signed_cw_deg"] += angle-self.previous["nut_cw_deg"]
            clear = held and free and not sample["tool_nut_contact"] and sample["head_clearance_m"] >= .024
            eligible = p["peak_relative_cw_deg"] >= 60-1e-8 and p["qualified_signed_cw_deg"] >= 50-1e-8
            if clear and eligible and relative >= 55-1e-8 and not gap:
                if p["_exit_start"] is None:
                    p["_exit_start"] = t
                p["retained_s"] = max(p["retained_s"], t-p["_exit_start"])
                p["retained_relative_cw_deg"] = relative
                if t-p["_exit_start"] >= 1-1e-8:
                    p["passed"] = True
                    p["passed_at_s"] = t
                    self.passes.append(p)
                    self.current = None
                    self.pending_baseline = None
            else:
                p["_exit_start"] = None
        self.previous = sample
        self.samples += 1

    def summary(self):
        violation = list(self.violations)
        if self.precontact_drift_deg > .2:
            violation.append("precontact_drift")
        clean = lambda p: {k: v for k, v in p.items() if not k.startswith("_")}
        return {"task_id": "two_pass_wrench", "protocol_version": self.PROTOCOL_VERSION,
                "success": len(self.passes) == 2 and not violation,
                "passes": [clean(p) for p in self.passes],
                "active_pass": clean(self.current) if self.current else None,
                "violations": violation, "metrics": {"samples": self.samples,
                "max_lift_m": self.max_lift_m, "precontact_drift_deg": self.precontact_drift_deg}}

"""Independent contact-qualified signed-angle and withdrawal gates."""

import math


class ScrewdriverEvaluator:
    def __init__(self, initial_height_m, initial_rotor_angle_rad=0.):
        self.initial_height_m = initial_height_m
        self.initial_angle = initial_rotor_angle_rad
        self.previous = None
        self.grip_start = self.hold_start = None
        self.grip_span = self.hold_span = self.loaded_peak = self.loaded_net = 0.
        self.lift_peak = self.direct_peak = self.idle_drift = self.precontact_drift = 0.
        self.tip_steps = self.loaded_steps = self.samples = 0
        self.saw_contact = False
        self.brake = None
        self.finite = True
        self.last_angle = 0.

    def update(self, sample):
        t = sample['time_s']
        cw = -math.degrees(sample['rotor_angle_rad']-self.initial_angle)
        lift = sample['screwdriver_pos_m'][2]-self.initial_height_m
        grip = (lift > .020 and sample['thumb_force_n'] > .15 and sample['finger_force_n'] > .15
                and sample['support_force_n'] < .03)
        tip = sample['tip_contact_force_n'] > .01
        qualified = grip and tip and sample['tip_axial_force_n'] > .10
        contiguous = (self.previous is not None
                      and 0 < t-self.previous['time_s'] <= .00201)
        if not contiguous:
            self.grip_start = self.hold_start = None
        self.grip_start = (t if self.grip_start is None else self.grip_start) if grip else None
        if self.grip_start is not None:
            self.grip_span = max(self.grip_span, t-self.grip_start)
        if qualified:
            self.loaded_peak = max(self.loaded_peak, cw)
            self.loaded_steps += 1
        if contiguous and qualified and self.previous['qualified']:
            self.loaded_net += cw-self.previous['cw']
        hold = (grip and cw >= 55 and not tip and sample['tool_rotor_force_n'] < .03
                and sample['tip_clearance_m'] > .020)
        self.hold_start = (t if self.hold_start is None else self.hold_start) if hold else None
        if self.hold_start is not None:
            self.hold_span = max(self.hold_span, t-self.hold_start)
        self.tip_steps += int(tip)
        if not self.saw_contact and not tip:
            self.precontact_drift = max(self.precontact_drift, abs(cw))
        self.saw_contact |= tip
        self.idle_drift = max(self.idle_drift, abs(math.degrees(sample['idle_angle_rad'])))
        self.direct_peak = max(self.direct_peak, sample['robot_rotor_force_n'])
        self.lift_peak = max(self.lift_peak, lift)
        self.finite &= all(math.isfinite(v) for v in [t, cw, lift, sample['max_contact_force_n'], sample['max_penetration_m']])
        self.brake = sample['brake_torque_nm']
        self.last_angle = cw
        self.samples += 1
        self.previous = dict(cw=cw, qualified=qualified, time_s=t)

    def summary(self):
        gates = dict(finite=bool(self.finite and self.samples), unsupported_pickup=self.grip_span >= .5,
                     tip_axial_loaded_cw60=self.loaded_peak >= 60 and self.loaded_net >= 60,
                     no_direct_robot_rotor=self.direct_peak < .01, withdrawn_hold55_1s=self.hold_span >= 1.,
                     brake_calibration=self.brake is not None and .0024 < self.brake < .0036,
                     no_contact_control=self.idle_drift < .5, precontact_drift=self.precontact_drift < .5)
        return dict(task_id='screwdriver', protocol_version=1, success=all(gates.values()), gates=gates, samples=self.samples,
                    unsupported_grip_span_s=self.grip_span, lift_peak_m=self.lift_peak,
                    loaded_cw_peak_deg=self.loaded_peak, contact_qualified_net_deg=self.loaded_net,
                    withdrawn_hold_span_s=self.hold_span, final_cw_deg=self.last_angle,
                    tip_contact_steps=self.tip_steps, loaded_tip_steps=self.loaded_steps,
                    direct_robot_contact=self.direct_peak >= .01, direct_robot_rotor_peak_n=self.direct_peak,
                    idle_drift_deg=self.idle_drift, precontact_drift_deg=self.precontact_drift,
                    brake_median_nm=self.brake)

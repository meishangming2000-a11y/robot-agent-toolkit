"""Measured in-hand transform reference; no free-object state writes."""

import math

import mujoco
import numpy as np

from .reference import _action as _base_action
from .runtime import _quaternion


def _action(stage, duration_s, **kwargs):
    action = _base_action(stage, duration_s, **kwargs)
    action['memory'] = 'Engineering reference (original slotted screwdriver): '+stage
    return action


def _transform(position, quaternion):
    result = np.eye(4)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
    result[:3, :3] = matrix.reshape(3, 3)
    result[:3, 3] = position
    return result


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class ScrewdriverReference:
    def __init__(self):
        self.phase = 'approach'
        self.grasp = None
        self.held = None
        self.turn_deg = 0
        self.press_steps = 0
        self.tilt_deg = 0
        self.initial_tool_rotation = None
        self.tilt_center = None
        self.align_steps = 0
        self.withdraw_steps = 0
        self.last_palm_goal = None
        self.press_depth = .0005
        self.grasp_yaw_rad = 0.
        self.withdraw_hold_started_s = None
        self.grip_settle_steps = 0

    @staticmethod
    def _limited_rotation(rotation, maximum):
        error = np.zeros(3)
        quaternion = _quaternion(rotation)
        if quaternion[0] < 0:
            quaternion *= -1
        mujoco.mju_quat2Vel(error, quaternion, 1.)
        norm = np.linalg.norm(error)
        if norm > 1e-8:
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, error/norm, min(norm, maximum))
            correction = np.zeros(9)
            mujoco.mju_quat2Mat(correction, quat)
            return correction.reshape(3, 3)
        return np.eye(3)

    def _pose(self, observation, tip, angle_deg, duration, stage):
        robot, tool = observation['robot'], observation['tool']
        measured_palm = _transform(robot['palm_position_m'], robot['palm_quat_wxyz'])
        measured_tool = _transform(tool['position_m'], tool['quat_wxyz'])
        self.held = np.linalg.inv(measured_palm) @ measured_tool
        actual_tip = np.asarray(tool['tip_position_m'])
        error = np.asarray(tip)-actual_tip
        distance = np.linalg.norm(error)
        maximum = .003 if stage == 'screwdriver_near' else .0005 if stage == 'screwdriver_press' else .001 if 'turn_' in stage else .015
        if distance > maximum:
            error *= maximum/distance
        desired_rotation = _rot_z(math.radians(angle_deg)) @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        target = np.eye(4)
        target[:3, :3] = self._limited_rotation(desired_rotation @ measured_tool[:3, :3].T, math.radians(2)) @ measured_tool[:3, :3]
        target[:3, 3] = actual_tip+error-target[:3, :3] @ [0, .145, 0]
        palm = target @ np.linalg.inv(self.held)
        if self.last_palm_goal is not None:
            palm[:3, 3] += np.clip(self.last_palm_goal[:3, 3]-measured_palm[:3, 3], -.04, .04)
            bias = self.last_palm_goal[:3, :3] @ measured_palm[:3, :3].T
            palm[:3, :3] = self._limited_rotation(bias, math.radians(15)) @ palm[:3, :3]
        self.last_palm_goal = palm.copy()
        return _action(stage, duration, palm_target_m=palm[:3, 3].tolist(),
                       palm_quat_wxyz=_quaternion(palm[:3, :3]).tolist())

    def decide(self, observation):
        tool = observation['tool']
        robot = observation['robot']
        center = np.asarray(observation['rotor']['position_m'])
        if self.phase in ('align', 'align_correct', 'near', 'press', 'turn', 'withdraw', 'withdraw_hold'):
            if observation['contacts']['thumb_force_n'] < .15 or observation['contacts']['finger_force_n'] < .15:
                if self.grip_settle_steps >= 3:
                    raise RuntimeError('Screwdriver free-tool bilateral grip lost')
                self.grip_settle_steps += 1
                self.withdraw_hold_started_s = None
                return _action('screwdriver_grip_settle', .3)
            self.grip_settle_steps = 0
        if self.phase == 'approach':
            rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3]
            self.grasp_yaw_rad = math.atan2(rotation[1, 1], rotation[0, 1])
            yaw = _rot_z(self.grasp_yaw_rad)
            self.grasp = np.asarray(tool['position_m']) + yaw @ [.040, .050, .070]
            self.phase = 'descend'
            return _action('screwdriver_approach', 2.4, palm_target_m=(self.grasp+[0, 0, .09]).tolist(),
                           palm_quat_wxyz=_quaternion(yaw @ np.diag([-1, 1, -1])).tolist())
        if self.phase == 'descend':
            self.phase = 'close'
            return _action('screwdriver_descend', 1.2, palm_target_m=self.grasp.tolist())
        if self.phase == 'close':
            targets = {}
            for finger in ('FF', 'MF', 'RF', 'LF'):
                targets[f'rh_A_{finger}J3'] = .8
                targets[f'rh_A_{finger}J0'] = 1.5
            targets.update(rh_A_THJ5=.9763313232421871, rh_A_THJ4=.9253804236340059,
                           rh_A_THJ3=0., rh_A_THJ2=0., rh_A_THJ1=.45)
            self.phase = 'lift'
            return _action('screwdriver_close', 1.5, targets=targets)
        if self.phase == 'lift':
            self.phase = 'lift_hold'
            return _action('screwdriver_lift', 1.5, palm_target_m=(self.grasp+[0, 0, .10]).tolist())
        if self.phase == 'lift_hold':
            self.phase = 'raise'
            return _action('screwdriver_lift_hold', .8)
        if self.phase == 'raise':
            self.phase = 'upright'
            return _action('screwdriver_raise', 1.5, palm_target_m=(np.asarray(robot['palm_position_m'])+[-.16, 0, .10]).tolist())
        if self.phase == 'upright':
            palm = _transform(robot['palm_position_m'], robot['palm_quat_wxyz'])
            held_tool = _transform(tool['position_m'], tool['quat_wxyz'])
            if self.held is None:
                self.held = np.linalg.inv(palm) @ held_tool
                self.initial_tool_rotation = held_tool[:3, :3].copy()
                self.tilt_center = held_tool[:3, 3].copy()
            self.tilt_deg += 10
            angle = math.radians(self.tilt_deg)
            c, s = math.cos(angle), math.sin(angle)
            target = held_tool.copy()
            yaw = _rot_z(self.grasp_yaw_rad)
            target[:3, :3] = yaw @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ yaw.T @ self.initial_tool_rotation
            target[:3, 3] = self.tilt_center
            goal = target @ np.linalg.inv(self.held)
            if self.tilt_deg >= 90:
                self.phase = 'transit_raise'
            return _action(f'screwdriver_upright_{self.tilt_deg}', .8, palm_target_m=goal[:3, 3].tolist(),
                           palm_quat_wxyz=_quaternion(goal[:3, :3]).tolist())
        if self.phase == 'transit_raise':
            self.phase = 'align'
            self.last_palm_goal = _transform(np.asarray(robot['palm_position_m'])+[0, 0, .07], robot['palm_quat_wxyz'])
            return _action('screwdriver_transit_raise', 1.5,
                           palm_target_m=(np.asarray(robot['palm_position_m'])+[0, 0, .07]).tolist(),
                           palm_quat_wxyz=list(robot['palm_quat_wxyz']))
        if self.phase == 'align':
            self.phase = 'align_correct'
            return self._pose(observation, center+[0, 0, .08], -90, .5, 'screwdriver_align')
        if self.phase == 'align_correct':
            error = center+[0, 0, .08]-np.asarray(tool['tip_position_m'])
            actual = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3]
            desired = _rot_z(-math.pi/2) @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
            rot_error = np.linalg.norm(desired-actual)
            if np.linalg.norm(error) > .001 or rot_error > .05:
                if self.align_steps >= 75:
                    raise RuntimeError('Screwdriver alignment budget exhausted')
                self.align_steps += 1
                return self._pose(observation, center+[0, 0, .08], -90, .5, 'screwdriver_align_correct')
            self.phase = 'near'
        if self.phase == 'near':
            if np.linalg.norm(center+[0, 0, .008]-np.asarray(tool['tip_position_m'])) < .002:
                self.phase = 'press'
            return self._pose(observation, center+[0, 0, .008], -90, .5, 'screwdriver_near')
        if self.phase == 'press':
            contact = observation['contacts']
            if self.press_steps >= 30:
                raise RuntimeError('Screwdriver axial contact did not establish within bounded approach')
            self.press_steps += 1
            if contact['tip_axial_force_n'] > .2 and contact['tip_contact_force_n'] > .01:
                self.phase = 'turn'
            return self._pose(observation, center+[0, 0, -self.press_depth], -90, .4, 'screwdriver_press')
        if self.phase == 'turn':
            measured_cw = -math.degrees(observation['rotor']['angle_rad'])
            if (self.turn_deg >= 100 or
                    (measured_cw >= 64 and observation['contacts']['tip_axial_force_n'] > .15)):
                self.phase = 'withdraw'
            else:
                axial = observation['contacts']['tip_axial_force_n']
                if axial < .35:
                    self.press_depth = min(.005, self.press_depth+.0002)
                elif axial > 1.:
                    self.press_depth = max(.0002, self.press_depth-.0001)
                self.turn_deg += 2
                return self._pose(observation, center+[0, 0, -self.press_depth], -90-self.turn_deg, .3, f'screwdriver_turn_{self.turn_deg}')
        if self.phase == 'withdraw':
            self.phase = 'withdraw_hold'
            self.withdraw_steps += 1
            return _action('screwdriver_withdraw', 1.2,
                           palm_target_m=(np.asarray(robot['palm_position_m'])+[0, 0, .10]).tolist(),
                           palm_quat_wxyz=list(robot['palm_quat_wxyz']))
        if self.phase == 'withdraw_hold':
            if observation['contacts']['tool_rotor_force_n'] >= .03 or observation['contacts']['tip_clearance_m'] <= .025:
                if self.withdraw_steps >= 3:
                    raise RuntimeError('Screwdriver withdrawal did not clear the rotor')
                self.phase = 'withdraw'
                return self.decide(observation)
            if self.withdraw_hold_started_s is None:
                self.withdraw_hold_started_s = float(observation['time_s'])
            if observation['time_s']-self.withdraw_hold_started_s < 2.5-1e-8:
                return _action('screwdriver_withdraw_hold', .5)
            self.phase = 'finish'
        return _action('finish', .02)

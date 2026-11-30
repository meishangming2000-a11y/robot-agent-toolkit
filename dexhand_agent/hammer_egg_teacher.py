"""Privileged hammer–egg teacher; its observations are never student inputs."""

import math

from .reference import ReferencePolicy, _action


class HammerEggTeacher:
    """Grasp with the head on the index side, then align, strike, and withdraw."""

    def __init__(self, parameters=None):
        bounds = {'grasp_y_offset_m': (-.003, .003),
                  'grasp_z_offset_m': (-.003, .003), 'close_duration_s': (1.5, 3.0),
                  'align_offset_x_m': (-.01, .01), 'strike_step_m': (.004, .06),
                  'strike_depth_m': (.015, .03), 'prestrike_clearance_m': (.02, .05)}
        self.parameters = {'grasp_y_offset_m': 0.0, 'grasp_z_offset_m': 0.0,
                           'close_duration_s': 1.5, 'align_offset_x_m': .006,
                           'strike_step_m': .01, 'strike_depth_m': .025,
                           'prestrike_clearance_m': .03}
        supplied = parameters or {}
        if set(supplied)-set(bounds):
            raise ValueError('Unknown bounded teacher parameter')
        for name, value in supplied.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not bounds[name][0] <= value <= bounds[name][1]):
                raise ValueError(f'{name} must be finite within {bounds[name]}')
        self.parameters.update(supplied)
        self.reference = ReferencePolicy()
        self.identity = {'name': 'vla_fixed20hz_hammer_egg_engineering_reference',
                         'version': 2, 'lineage': 'existing_engineering_reference',
                         'source_class': 'ReferencePolicy', 'parameters': dict(self.parameters),
                         'control_hz': 20, 'task': 'hammer_egg',
                         'adaptations': ['right_hand_index_side_hammer_grasp',
                                         'shaft_grasp_clear_of_hammer_head',
                                         'measured_hammer_egg_alignment',
                                         'bounded_short_downward_strikes',
                                         'measured_egg_withdrawal_hold']}
        self.stage = 'not_started'
        self._phase = 'grasp'
        self._initial_top_m = None
        self._palm_from_head_m = None
        self._palm_quat_wxyz = None
        self._strike_steps = 0
        self._withdraw_steps = 0
        self._hold_started_s = None

    @property
    def diagnostics(self):
        return {'stage': self.stage, 'phase': self._phase,
                'strike_steps': self._strike_steps, 'withdraw_steps': self._withdraw_steps,
                'palm_from_head_m': (None if self._palm_from_head_m is None
                                     else list(self._palm_from_head_m))}

    def _issue(self, stage, duration_s, **kwargs):
        self.stage = stage
        return _action(stage, duration_s, **kwargs)

    def _head_target(self, observation, target, stage, duration_s):
        palm = [target[i]+self._palm_from_head_m[i] for i in range(3)]
        return self._issue(stage, duration_s, palm_target_m=palm,
                           palm_quat_wxyz=list(self._palm_quat_wxyz))

    def _withdraw(self, observation):
        if self._withdraw_steps >= 3:
            raise RuntimeError('Hammer egg withdrawal budget exhausted without clearance')
        self._withdraw_steps += 1
        self._phase = 'withdraw'
        target = list(observation['robot']['palm_position_m'])
        target[2] += max(.1, self._initial_top_m+.07-observation['tool']['head_bottom_m'])
        return self._issue('egg_withdraw', 1.2, palm_target_m=target,
                           palm_quat_wxyz=list(self._palm_quat_wxyz))

    def decide(self, observation):
        if self._initial_top_m is None:
            self._initial_top_m = float(observation['egg']['top_m'])
        if self._phase == 'grasp' and self.reference._phase != 'align':
            phase = self.reference._phase
            action = self.reference.decide(observation)
            if phase == 'approach':
                # Right-hand +X points toward the index finger. X-pi keeps
                # fingers downward and turns the palm toward the unchanged tool.
                self.reference._grasp[0] = observation['tool']['position_m'][0]-.050
                self.reference._grasp[1] = observation['tool']['position_m'][1]-.025
                action['palm_target_m'][0] = self.reference._grasp[0]
                action['palm_target_m'][1] = self.reference._grasp[1]
                action['palm_quat_wxyz'] = [0, 1, 0, 0]
                for axis, name in ((1, 'grasp_y_offset_m'), (2, 'grasp_z_offset_m')):
                    self.reference._grasp[axis] += self.parameters[name]
                    action['palm_target_m'][axis] += self.parameters[name]
            if phase == 'close':
                action['duration_s'] = self.parameters['close_duration_s']
            if phase == 'lift':
                action['duration_s'] = 2.5
                action['palm_target_m'][2] += .07
            self.stage = 'hold' if phase == 'lift_hold' else phase
            return action

        contacts = observation['contacts']
        if self._phase == 'strike' and observation['egg']['broken']:
            if not self._strike_steps:
                raise RuntimeError('Hammer egg was already broken before the strike')
            if contacts['robot_egg_contact'] or contacts['handle_egg_contact']:
                raise RuntimeError('Hammer egg task observed forbidden egg contact')
            # Keep control active through the collision's transient unloaded
            # contacts; the independent evaluator still rejects sustained loss.
            return self._withdraw(observation)
        if len(set(contacts['hand_tool_contacts'])) < 2 or contacts['tool_support_contacts']:
            raise RuntimeError('Hammer egg task lost free-tool retention')
        if contacts['robot_egg_contact'] or contacts['handle_egg_contact']:
            raise RuntimeError('Hammer egg task observed forbidden egg contact')
        tool, egg = observation['tool'], observation['egg']
        head = tool['head_center_m']
        bottom = float(tool['head_bottom_m'])

        if self._phase == 'grasp':
            if egg['broken']:
                raise RuntimeError('Hammer egg was already broken before the strike')
            palm = observation['robot']['palm_position_m']
            self._palm_from_head_m = [palm[i]-head[i] for i in range(3)]
            self._palm_quat_wxyz = list(observation['robot']['palm_quat_wxyz'])
            self._phase = 'align'
            target = list(head)
            target[2] += max(0.0, self._initial_top_m+self.parameters['prestrike_clearance_m']-bottom)
            return self._head_target(observation, target, 'egg_raise', .8)

        if self._phase == 'align':
            target = [egg['position_m'][0]+self.parameters['align_offset_x_m'],
                      egg['position_m'][1],
                      head[2]+self._initial_top_m+self.parameters['prestrike_clearance_m']-bottom]
            self._phase = 'strike'
            return self._head_target(observation, target, 'egg_align', 2.6)

        if self._phase == 'strike':
            remaining = bottom-(self._initial_top_m-self.parameters['strike_depth_m'])
            if self._strike_steps >= 8 or remaining <= 1e-9:
                raise RuntimeError('Hammer egg strike budget exhausted without break')
            self._strike_steps += 1
            target = list(observation['robot']['palm_position_m'])
            target[2] -= min(self.parameters['strike_step_m'], remaining)
            return self._issue(f'egg_strike_{self._strike_steps}', .05,
                               palm_target_m=target,
                               palm_quat_wxyz=list(self._palm_quat_wxyz))

        if self._phase in ('withdraw', 'withdraw_hold'):
            if bottom-self._initial_top_m < .06-1e-9 or contacts['head_egg_contact']:
                self._hold_started_s = None
                return self._withdraw(observation)
            if not egg['broken'] or egg['separation_increase_m'] < .008-1e-9:
                raise RuntimeError('Hammer egg fragments did not remain separated after withdrawal')
            time_s = float(observation['time_s'])
            if self._hold_started_s is None:
                self._hold_started_s = time_s
            remaining = 1.2-(time_s-self._hold_started_s)
            if remaining > 1e-9:
                self._phase = 'withdraw_hold'
                return self._issue('egg_withdraw_hold', min(1.2, max(.05, remaining)))
            self._phase = 'finish'
        return self._issue('finish', .02)

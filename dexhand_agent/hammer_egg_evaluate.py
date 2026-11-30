"""Ordered, physics-only held-hammer egg criteria; no teacher stage inputs."""
import math


def egg_retained(sample):
    force = sample['hand_contact_forces_n']
    return (force.get('thumb', 0) > .15
            and any(force.get(name, 0) > .15 for name in ('index', 'middle', 'ring', 'little'))
            and not sample['tool_support_contacts'])


class EggEvaluator:
    def __init__(self, initial_height_m):
        self.initial_height_m = initial_height_m
        self.last_time = None
        self.samples = 0
        self.violations = []
        self.starts = {}
        self.best = {}
        self.passed = {}
        self.hit_at = None
        self.break_at = None
        self.split_started_at = None
        self.impact_speed = None
        self.max_separation = 0.
        self.max_lift = 0.
        self.withdraw_s = 0.
        self.min_grasp_direction = None

    def _violation(self, name):
        if name not in self.violations:
            self.violations.append(name)

    def _hold(self, name, good, t, required):
        if not good:
            self.starts.pop(name, None)
            return 0.
        self.starts.setdefault(name, t)
        duration = t - self.starts[name]
        self.best[name] = max(duration, self.best.get(name, 0.))
        if duration >= required - 1e-9:
            self.passed.setdefault(name, t)
        return duration

    def update(self, sample):
        t = float(sample['time_s'])
        if not math.isfinite(t) or self.last_time is not None and t <= self.last_time:
            raise ValueError('Physical samples require increasing finite times')
        if self.last_time is not None and t - self.last_time > .002 + 1e-9:
            self.starts.clear()
            self._violation('missing_physics_samples')
        self.last_time = t
        self.samples += 1
        retained = egg_retained(sample)
        head = sample['head_egg_contact']
        if sample['robot_egg_contact']:
            self._violation('robot_egg_contact')
        if sample['handle_egg_contact']:
            self._violation('handle_egg_contact')
        if sample.get('hand_head_contact', False):
            self._violation('hand_gripping_hammer_head')
        lift = float(sample['hammer_pos_m'][2]) - self.initial_height_m
        separation = float(sample['egg_separation_increase_m'])
        self.max_lift = max(self.max_lift, lift)
        self.max_separation = max(self.max_separation, separation)
        direction = float(sample['grasp_direction_cosine'])
        direction_good = math.isfinite(direction) and direction >= .5
        if retained and lift >= .02-1e-9 or 'lift_hold' in self.passed:
            self.min_grasp_direction = min(direction, self.min_grasp_direction if self.min_grasp_direction is not None else 1.)
            if not direction_good:
                self._violation('reversed_hammer_grasp')
            else:
                self.passed.setdefault('grasp_direction', t)
        self._hold('lift_hold', retained and lift >= .02 - 1e-9
                   and direction_good and not head and not sample['egg_broken'], t, 2.)
        if 'lift_hold' in self.passed:
            self.passed.setdefault('handle_grasp', t)
            loss = self._hold('grasp_loss', not retained, t, .1)
            if loss >= .1 - 1e-9:
                self._violation('lost_grasp_after_lift')
        if head and self.hit_at is None:
            self.hit_at = t
            self.impact_speed = max(0., -float(sample['head_pre_step_velocity_z_m_s']))
            if 'lift_hold' not in self.passed:
                self._violation('strike_before_lift_hold')
            if not retained:
                self._violation('strike_without_retained_grasp')
            if self.impact_speed < .1 - 1e-9:
                self._violation('impact_too_slow')
            if not self.violations:
                self.passed['strike'] = t
        if sample['egg_broken'] and self.break_at is None:
            self.break_at = t
            if 'strike' not in self.passed:
                self._violation('fracture_without_valid_strike')
        separated = sample['egg_broken'] and separation >= .008 - 1e-9
        if separated and 'split' not in self.starts:
            if self.split_started_at is None:
                self.split_started_at = t
            if self.hit_at is None or t - self.hit_at > .35 + 1e-9:
                self._violation('late_or_unordered_separation')
        self._hold('split', separated and 'strike' in self.passed, t, .2)
        good_withdraw = (retained and 'split' in self.passed and separated
                         and sample['head_clearance_m'] >= .06 - 1e-9 and not head)
        self.withdraw_s = self._hold('withdraw', good_withdraw, t, 1.)

    def summary(self):
        requirements = {'grasp_direction': 0., 'handle_grasp': 0., 'lift_hold': 2., 'strike': 0., 'split': .2, 'withdraw': 1.}
        return {'task_id': 'hammer_egg', 'protocol_version': 2,
            'success': all(name in self.passed for name in requirements)
                       and self.withdraw_s >= 1. - 1e-9 and not self.violations,
            'gates': {name: {'passed': name in self.passed, 'passed_at_s': self.passed.get(name),
                'required_continuous_s': duration, 'best_continuous_s': self.best.get(name, 0.)}
                for name, duration in requirements.items()},
            'violations': list(self.violations),
            'metrics': {'samples': self.samples, 'impact_at_s': self.hit_at,
                'fracture_at_s': self.break_at, 'separation_started_at_s': self.split_started_at,
                'impact_speed_m_s': self.impact_speed, 'max_lift_m': self.max_lift,
                'max_separation_increase_m': self.max_separation,
                'min_grasp_direction_cosine': self.min_grasp_direction,
                'withdraw_continuous_s': self.withdraw_s}}

"""Experimental v2 judges: ordered loaded motion and a qualified terminal hold.

Historical judges/records remain untouched. These are used before registering
new follow-up trials, with the same physical thresholds and a 500 Hz stream.
"""
import math
import hashlib
from pathlib import Path

from dexhand_agent.screwdriver_evaluate import ScrewdriverEvaluator
from dexhand_agent.two_pass_wrench_evaluate import TwoPassWrenchEvaluator


class StrictScrewdriverEvaluator(ScrewdriverEvaluator):
    def __init__(self, initial_height_m, initial_rotor_angle_rad=0.):
        super().__init__(initial_height_m, initial_rotor_angle_rad)
        self.pickup_start = self.terminal_start = None
        self.pickup_ready = self.loaded_ready = False
        self.strict_previous = None
        self.strict_peak = self.strict_net = self.terminal_span = 0.
        self.audit_gap = False

    def update(self, sample):
        super().update(sample)
        t = float(sample['time_s'])
        cw = -math.degrees(sample['rotor_angle_rad']-self.initial_angle)
        previous = self.strict_previous
        continuous = previous is not None and 0 < t-previous['time_s'] <= .00201
        self.audit_gap |= previous is not None and not continuous
        held = (sample['screwdriver_pos_m'][2]-self.initial_height_m > .020
                and sample['thumb_force_n'] > .15 and sample['finger_force_n'] > .15
                and sample['support_force_n'] < .03)
        unloaded = sample['tool_rotor_force_n'] < .03
        if held and unloaded:
            if self.pickup_start is None or not continuous:
                self.pickup_start = t
            self.pickup_ready |= t-self.pickup_start >= .5-1e-9
        else:
            self.pickup_start = None
        qualified = (self.pickup_ready and held and sample['tip_contact_force_n'] > .01
                     and sample['tip_axial_force_n'] > .10)
        if qualified:
            self.strict_peak = max(self.strict_peak, cw)
        if continuous and qualified and previous['qualified']:
            self.strict_net += cw-previous['cw']
        self.loaded_ready |= self.strict_peak >= 60 and self.strict_net >= 60
        withdrawn = (self.loaded_ready and self.strict_net >= 60 and held and unloaded and cw >= 55
                     and sample['tip_contact_force_n'] <= .01 and sample['tip_clearance_m'] > .020)
        if withdrawn:
            if self.terminal_start is None or not continuous:
                self.terminal_start = t
            self.terminal_span = t-self.terminal_start
        else:
            self.terminal_start, self.terminal_span = None, 0.
        self.strict_previous = dict(time_s=t, cw=cw, qualified=qualified)

    def summary(self):
        result = super().summary()
        gates = dict(pickup_before_loaded_turn=self.pickup_ready,
                     both_endpoint_loaded_cw60=self.loaded_ready and self.strict_net >= 60,
                     ordered_terminal_withdrawn_hold=self.terminal_span >= 1.-1e-9,
                     complete_500hz_stream=not self.audit_gap)
        result.update(protocol_version=2, strict_gates=gates,
            strict_metrics=dict(loaded_peak_deg=self.strict_peak, loaded_signed_net_deg=self.strict_net,
                                terminal_hold_span_s=self.terminal_span),
            success=bool(result['success'] and all(gates.values())))
        return result


class StrictWrenchEvaluator(TwoPassWrenchEvaluator):
    PROTOCOL_VERSION = 2

    def __init__(self, initial_height_m, initial_nut_angle_rad=0.):
        super().__init__(initial_height_m, initial_nut_angle_rad)
        self.pickup_start = self.terminal_start = None
        self.pickup_ready = False
        self.terminal_span = 0.

    def update(self, sample):
        t, angle = float(sample['time_s']), float(sample['nut_cw_deg'])
        if not math.isfinite(t) or not math.isfinite(angle) or (self.previous and t <= self.previous['time_s']):
            raise ValueError('Finite angle and strictly increasing time required')
        continuous = self.previous is not None and 0 < t-self.previous['time_s'] <= .00201
        if self.previous is not None and not continuous and 'audit_gap' not in self.violations:
            self.violations.append('audit_gap')
        contacts = set(sample['hand_tool_contacts'])
        held = 'thumb' in contacts and bool(contacts & {'index', 'middle', 'ring', 'little'})
        free = not sample['tool_support_contacts']
        lift = sample['wrench_pos_m'][2]-self.initial_height_m
        self.max_lift_m = max(self.max_lift_m, lift)
        if held and free and lift >= .020 and not sample['tool_nut_contact']:
            if self.pickup_start is None or not continuous:
                self.pickup_start = t
            self.pickup_ready |= t-self.pickup_start >= .5-1e-9
        else:
            self.pickup_start = None
        qualified = (self.pickup_ready and held and free and sample['jaw_side_force_n'] > .02
                     and abs(sample['brake_torque_nm']) > 0)
        if (sample.get('xfrc_applied_max', 0) or sample.get('qfrc_applied_max', 0)) and 'applied_force' not in self.violations:
            self.violations.append('applied_force')
        if sample['robot_nut_contact'] and 'robot_nut_contact' not in self.violations:
            self.violations.append('robot_nut_contact')
        if not self.ever_contact and not sample['tool_nut_contact']:
            self.precontact_drift_deg = max(self.precontact_drift_deg, abs(angle-self.initial_cw))
        self.ever_contact |= bool(sample['tool_nut_contact'])
        if self.current is None and self.pending_baseline is None and sample['tool_nut_contact']:
            self.pending_baseline = self.initial_cw if not self.passes else self.previous['nut_cw_deg']
        if self.current is None and len(self.passes) < 2 and qualified:
            self.current = dict(baseline_cw_deg=self.pending_baseline, start_s=t,
                peak_relative_cw_deg=0., qualified_signed_cw_deg=0., retained_relative_cw_deg=None,
                retained_s=0., passed=False, _exit_start=None)
        if self.current is not None:
            p = self.current
            relative = angle-p['baseline_cw_deg']
            if qualified:
                p['peak_relative_cw_deg'] = max(p['peak_relative_cw_deg'], relative)
            if continuous and qualified and self.previous['qualified']:
                p['qualified_signed_cw_deg'] += angle-self.previous['nut_cw_deg']
            clear = held and free and not sample['tool_nut_contact'] and sample['head_clearance_m'] >= .024
            eligible = p['peak_relative_cw_deg'] >= 60-1e-8 and p['qualified_signed_cw_deg'] >= 50-1e-8
            if continuous and clear and eligible and relative >= 55-1e-8:
                if p['_exit_start'] is None:
                    p['_exit_start'] = t
                p['retained_s'] = max(p['retained_s'], t-p['_exit_start'])
                p['retained_relative_cw_deg'] = relative
                if t-p['_exit_start'] >= 1.-1e-8:
                    p.update(passed=True, passed_at_s=t)
                    self.passes.append(p)
                    if len(self.passes) == 2:
                        self.terminal_start = p['_exit_start']
                    self.current, self.pending_baseline = None, None
            else:
                p['_exit_start'] = None
        if len(self.passes) == 2:
            relative = angle-self.passes[1]['baseline_cw_deg']
            terminal = (held and free and not sample['tool_nut_contact']
                        and sample['head_clearance_m'] >= .024 and relative >= 55-1e-8)
            if terminal:
                if self.terminal_start is None or not continuous:
                    self.terminal_start = t
                self.terminal_span = t-self.terminal_start
            else:
                self.terminal_start, self.terminal_span = None, 0.
        self.previous = {**sample, 'qualified': qualified}
        self.samples += 1

    def summary(self):
        result = super().summary()
        gates = dict(pickup_before_loaded_turn=self.pickup_ready,
                     ordered_two_passes=len(self.passes) == 2,
                     terminal_retained_tool=self.terminal_span >= 1.-1e-8)
        result.update(strict_gates=gates, terminal_hold_span_s=self.terminal_span,
                      success=bool(result['success'] and all(gates.values())))
        return result


# Promoted unchanged from frozen strict v2, SHA256 7dea193b4b0e2664bf2baf1bafcfd265703ac7541674f7e47591c244b860c1b7.

METHOD = 'one_reset_fresh_500hz_v2'
ATOL = 1e-8
TASK_PROTOCOLS = {'legacy_hammer_egg': 1, 'long_tweezers_transfer': 1,
                  'screwdriver': 2, 'two_pass_wrench': 2,
                  'scanned_screwdriver_v1': 1, 'scanned_tweezers_v1': 1}


def make_evaluator(task, runtime):
    if task == 'scanned_screwdriver_v1':
        from .scanned_screwdriver import make_evaluator as scanned_evaluator
        return scanned_evaluator(runtime)
    if task == 'scanned_tweezers_v1':
        from .scanned_tweezers import make_evaluator as scanned_evaluator
        return scanned_evaluator(runtime)
    if task == 'screwdriver':
        return StrictScrewdriverEvaluator(runtime.initial_height_m, runtime.initial_rotor_angle_rad)
    if task == 'two_pass_wrench':
        return StrictWrenchEvaluator(runtime.initial_height_m, runtime.initial_nut_angle_rad)
    if task == 'legacy_hammer_egg':
        from .legacy_hammer_egg import LegacyHammerEggEvaluator
        return LegacyHammerEggEvaluator(runtime.initial_height_m)
    if task == 'long_tweezers_transfer':
        from .long_tweezers_evaluate import LongTweezersEvaluator
        return LongTweezersEvaluator(runtime.initial_height_m, runtime.initial_object_height_m,
                                    runtime.initial_object_position_m, runtime.initial_sample)
    raise ValueError('Unknown qualification task: '+str(task))


def initial_conditions(task, runtime):
    result = {'initial_height_m': float(runtime.initial_height_m)}
    if task in ('screwdriver', 'scanned_screwdriver_v1'):
        result['initial_rotor_angle_rad'] = float(runtime.initial_rotor_angle_rad)
    elif task == 'two_pass_wrench':
        result['initial_nut_angle_rad'] = float(runtime.initial_nut_angle_rad)
    elif task in ('long_tweezers_transfer', 'scanned_tweezers_v1'):
        result.update(initial_object_height_m=float(runtime.initial_object_height_m),
                      initial_object_position_m=list(runtime.initial_object_position_m),
                      initial_sample=runtime.initial_sample)
    elif task != 'legacy_hammer_egg':
        raise ValueError('Unknown qualification task: '+str(task))
    return result


def qualification_version(provenance):
    """Missing marker is historical v1; ambiguous/mixed markers never select v2."""
    if 'qualification' not in provenance:
        if provenance.get('task') in TASK_PROTOCOLS:
            sources = provenance.get('source_sha256', {})
            if {'qualification_v2.py', 'migration_audit_v2.py'} & sources.keys():
                raise ValueError('Mixed v2 sources without qualification version marker')
            for name in ('migration_collection.py', 'migration.py', 'vla_data.py'):
                current = Path(__file__).with_name(name)
                if sources.get(name) == hashlib.sha256(current.read_bytes()).hexdigest():
                    raise ValueError('Current v2 source '+name+' requires qualification marker; use recorded frozen source/environment for v1')
        return 1
    value = provenance['qualification']
    if not isinstance(value, dict) or type(value.get('version')) is not int:
        raise ValueError('Invalid qualification version')
    if value['version'] != 2:
        raise ValueError('Unsupported qualification version; use recorded frozen source/environment for v1')
    task = provenance.get('task')
    if task in ('scanned_screwdriver_v1', 'scanned_tweezers_v1'):
        assets = provenance.get('asset_provenance')
        digest = assets.get('profile_sha256') if isinstance(assets, dict) else None
        if (not isinstance(assets, dict) or assets.get('task_id') != task
                or assets.get('physically_calibrated') is not False
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('Missing or invalid scanned asset provenance')
    if (task not in TASK_PROTOCOLS or value.get('task_protocol_version') != TASK_PROTOCOLS[task]
            or type(value.get('task_protocol_version')) is not int
            or value.get('replay_method') != METHOD or value.get('numeric_atol') != ATOL
            or value.get('numeric_rtol') != 0):
        raise ValueError('Mixed or invalid qualification v2 protocol')
    for field in ('initial_conditions', 'initial_state'):
        if not isinstance(value.get(field), dict) or not value[field]:
            raise ValueError('Missing qualification v2 '+field)
    if not {'time_s', 'qpos', 'qvel', 'ctrl', 'eq_active'} <= value['initial_state'].keys():
        raise ValueError('Incomplete qualification v2 initial_state')
    required = {'initial_height_m'}
    if task in ('screwdriver', 'scanned_screwdriver_v1'): required.add('initial_rotor_angle_rad')
    if task == 'two_pass_wrench': required.add('initial_nut_angle_rad')
    if task in ('long_tweezers_transfer', 'scanned_tweezers_v1'):
        required.update(('initial_object_height_m', 'initial_object_position_m', 'initial_sample'))
    if not required <= value['initial_conditions'].keys():
        raise ValueError('Incomplete qualification v2 initial_conditions')
    return 2

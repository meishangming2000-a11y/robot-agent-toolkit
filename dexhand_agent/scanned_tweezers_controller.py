"""Normal collection lifecycle for the physically successful stroke24 prototype.
No source trace, recorded vector, remote job, or controlled stepping is used here.
"""
from copy import deepcopy
import math
import numpy as np
from . import scanned_tweezers_config as config
from . import scanned_tweezers_clearance as clearance
from .scanned_tweezers_reference import PortableScannedTweezersReference, middle_target
from .scanned_tweezers import _action, _quaternion
from .scanned_tweezers_feedback import read_native_feedback


class NormalScannedTweezersReference(PortableScannedTweezersReference):
    """Warmup, fresh certification, preparation and full task in one lifecycle."""
    preserve_factory_evaluator = True
    collection_decision_limit = 1024  # Separate guards below remain 512 + 512.
    collection_control_limit = 3000

    def __init__(self, runtime):
        self.runtime = runtime
        grasp = config.make_grasp(runtime.data.body('tweezers').xmat.reshape(3,3).copy(), _quaternion)
        verify_grasp(runtime, grasp)
        profile = deepcopy(runtime.profile); profile['reference_grasp'] = grasp
        super().__init__(profile, runtime.actuator_ids, runtime.preparation_gate)
        self.warmup_actions = 0; self.warmup_active = True; self.prepared = False
        self.control_rows = 0; self.native_ticks = 0; self.row_any_toolobject = False
        self.frozen_arm_commands = runtime.data.ctrl[runtime.arm_aids].copy()
        self.away_certificate = clearance.CompiledZeroCertificate()
        self.away_checks = [away_check(runtime, clearance, np, self.away_certificate)]
        self.measurement = None; self.work_queue = []; self.work_segment_trace = []
        self.preparation_gate_checks = []
        self.ff_feedback_state = {'anchor_command_rad': None}
        self.preparation_macros = 0; self.preparation_reference_decisions = 0
        self.continuation_started = False; self.continuation_decisions = 0
        self.continuation_rows = 0; self.phase_before_decide = None
        self.stall_rows = 0; self.maximum_stall_rows = 0

    def _finish_warmup(self):
        runtime = self.runtime
        if self.control_rows != 68 or self.native_ticks != 1700:
            raise RuntimeError('Recorded warmup must contain 68 controls and 1700 native ticks')
        fresh24 = measure_all24(runtime)
        self.measurement = dict(source='current episode post-warmup actual24 hand/wrist scalars',
            time_s=float(runtime.data.time), hand_joints_rad=fresh24,
            commanded27=runtime.data.ctrl.tolist(), control_rows=[0,68], native_ticks=1700,
            arm_commands_held=self.frozen_arm_commands.tolist(), claimed_static_equilibrium=False)
        grasp = config.make_grasp(runtime.data.body('tweezers').xmat.reshape(3,3).copy(), _quaternion)
        verify_grasp(runtime, grasp)
        curves = {f:(np.asarray(config.TENDON_PRIOR['curves'][f]['measured_sum']),
            np.asarray(config.TENDON_PRIOR['curves'][f]['q2'])) for f in ('FF','MF')}
        nominal = clearance.finger_pose(grasp['pregrasp_actuators'], curves)
        nominal.update(rh_WRJ1=0.,rh_WRJ2=0.)
        if len(fresh24)!=24 or set(nominal)!=set(fresh24):
            raise ValueError('Nominal and fresh24 joint sets differ')
        certificates = {}; before = native_signature(runtime)
        preflight = clearance.static_preflight(runtime, grasp, nominal, fresh24, certificates)
        if native_signature(runtime)!=before:
            raise RuntimeError('Preflight changed actual native state')
        preflight['raw_implementation_assumption'] = preflight.get('assumption')
        preflight['assumption'] = 'Original nominal and current episode fresh24 scratch branches'
        for branch in preflight['assumptions']:
            if branch['name']=='measured10':
                branch.update(raw_implementation_label='measured10',name='fresh_warmup_measured24',
                    measurement_provenance=self.measurement)
        runtime.static_preflight = preflight; runtime.clearance_certificates = certificates
        if not preflight['passed']:
            raise RuntimeError('Original nominal/fresh-measured OPEN preflight rejected')
        certificate = clearance.CompiledZeroCertificate()
        runtime.open_certificate = certificate; runtime.approach_checks = []
        def guard(current, reference, action):
            if current is not runtime: raise ValueError('OPEN guard runtime binding changed')
            checked = clearance.check_open_action(current, reference, action, zero_certificate=certificate)
            runtime.approach_checks.append(checked)
            if checked['checked'] and not checked['passed']:
                raise RuntimeError('Original actual-measured OPEN approach rejected')
        self.profile['reference_grasp'] = grasp; self.action_guard = guard
        self.warmup_active = False; self.prepared = True

    def _require_gate(self, opening):
        gate = self.preparation_gate(opening=opening)
        self.preparation_gate_checks.append(dict(time_s=float(self.runtime.data.time),opening=opening,result=gate))
        if not gate['passed']:
            raise RuntimeError('Native preparation window rejected: '+repr(gate))

    def decide(self, obs):
        if self.warmup_actions < 2:
            self.warmup_actions += 1
            return (_action('away_full_preshape_rf_repark',1.2,
                targets=self.profile['reference_grasp']['pregrasp_actuators']) if self.warmup_actions==1
                else _action('away_full_preshape_hold',2.2))
        if not self.prepared: self._finish_warmup()
        if self.work_queue: return self.work_queue.pop(0)
        boundary = self.phase==8 and self._preparation_stage=='operating_gate' and not self._operating_ready
        self.phase_before_decide = self.phase
        if boundary or self.continuation_started:
            if self.continuation_decisions>=512:
                raise RuntimeError('Declared continuation512 decision budget exhausted')
            self.continuation_decisions += 1
        else: self.preparation_reference_decisions += 1
        action = super().decide(obs)
        if boundary:
            closure = self.profile['reference_grasp']['closure_control']
            actual = float(obs['robot']['actuators']['rh_A_THJ2']['commanded'])
            if closure['open_value']!=actual or closure['closed_value']!=actual+.24:
                raise ValueError('Normal operating closure differs from bound stroke24')
            self.continuation_started = True
        if action['operation']=='finish' and not self.continuation_started:
            raise RuntimeError('Original reference finished before operating preparation')
        if self._working_macro:
            segments, geometry = segment_work_action(self.runtime, action, 3)
            geometry.update(reference_work_goal=self._work_moves,original_proposal_status='WITHHELD_REPLACED_BY_SEGMENTS')
            self.work_segment_trace.append(geometry); self.work_queue = segments[1:]
            return segments[0]
        return action  # Includes the SAME first phase8 action returned above, exactly once.

    def validate_action(self, runtime, action):
        if runtime is not self.runtime: raise ValueError('Reference runtime binding changed')
        if not self.continuation_started and action['operation']!='finish':
            if self.preparation_macros>=512:
                raise RuntimeError('Declared preparation512 macro budget exhausted')
            self.preparation_macros += 1
        super().validate_action(runtime, action)

    def refine_control(self, obs, proposed, action):
        self.row_any_toolobject = False
        if self.warmup_active: return proposed.copy(), {}
        after_middle, middle = super().refine_control(obs, proposed, action)
        applied, index = refine_index_work(obs, after_middle, self.actuator_ids['rh_A_FFJ3'],
            self.ff_feedback_state, .02, self._working_macro, middle_target)
        return applied, dict(middle=middle,index=index)

    def on_native_sample(self, adapter, sample):
        self.native_ticks += 1
        self.row_any_toolobject |= bool(sample['tool_object_contact'])
        native = read_native_feedback(self.runtime)
        check_tick(sample, native, self.warmup_active)
        if self.warmup_active and self.runtime.data.ctrl[self.runtime.arm_aids].tobytes()!=self.frozen_arm_commands.tobytes():
            raise RuntimeError('Original arm commands changed during away warmup')

    def check_after_control(self, adapter, action):
        self.control_rows += 1
        if self.warmup_active:
            self.away_checks.append(away_check(self.runtime, clearance, np, self.away_certificate))
            return
        super().check_after_control(adapter, action)
        if self.continuation_started:
            full_retention_quality(adapter); self.continuation_rows += 1
            closed = self.profile['reference_grasp']['closure_control']['closed_value']
            current = float(adapter.data.ctrl[self.actuator_ids['rh_A_THJ2']])
            self.stall_rows = next_stall_rows(self.stall_rows,self.phase_before_decide,current,closed,self.row_any_toolobject)
            self.maximum_stall_rows = max(self.maximum_stall_rows,self.stall_rows)
            if self.stall_rows>=40:
                raise RuntimeError('Original40-row phase11 postcap stall without ANY native tool/object contact')

    def audit_summary(self):
        return dict(controller='normal_twz95_stroke24',normal_qualification='pending_actual_normal_validation',
            measurement=self.measurement,static_preflight=getattr(self.runtime,'static_preflight',None),
            grasp=self.profile['reference_grasp'],warmup_away_checks=self.away_checks,
            preparation_gate_checks=self.preparation_gate_checks,
            preparation_macros=self.preparation_macros,preparation_reference_decisions=self.preparation_reference_decisions,
            continuation_decisions=self.continuation_decisions,continuation_rows=self.continuation_rows,
            continuation_started=self.continuation_started,control_rows=self.control_rows,native_ticks=self.native_ticks,
            maximum_stall_rows=self.maximum_stall_rows,FF_feedback_state=self.ff_feedback_state,
            work_segment_trace=self.work_segment_trace,preload_trace=self.preload_trace,control_trace=self.control_trace)

def native_signature(runtime):
    return tuple(getattr(runtime.data,n).tobytes() for n in ('qpos','qvel','ctrl'))+(float(runtime.data.time),)

def segment_work_action(runtime,action,count):
    """Validate one original goal, then use legal2.5s joint-line segments; no native writes."""
    if type(count) is not int or count not in (2,3) or action['duration_s']!=2.5 or action['targets']:
        raise ValueError('Expected original2.5s palm work goal and2or3 segments')
    names=['actuator'+str(i) for i in range(1,8)];aids=[runtime.actuator_ids[name] for name in names]
    if list(runtime.arm_aids)!=aids:raise ValueError('Original seven arm actuator order differs')
    before=native_signature(runtime);start=[float(runtime.data.ctrl[aid]) for aid in aids]
    operation,duration,target=runtime._validate(action)
    if native_signature(runtime)!=before:raise RuntimeError('Original work validation changed native state')
    if operation!='move' or duration!=2.5:raise ValueError('Expected unchanged original work validation')
    goal=[float(target[aid]) for aid in aids];segments=[]
    for index in range(1,count+1):
        endpoint=goal.copy() if index==count else [x+(y-x)*(index/count) for x,y in zip(start,goal)]
        segments.append(dict(operation='move',targets=[dict(actuator=name,value=value) for name,value in zip(names,endpoint)],
            palm_target_m=None,palm_quat_wxyz=None,duration_s=2.5,
            memory=action['memory']+' timing_segment_'+str(index)+'_of_'+str(count)))
    return segments,dict(original_proposal=deepcopy(action),start_arm_controls=start,original_validated_final_arm_controls=goal,
        segment_arm_endpoints=[[t['value'] for t in a['targets']] for a in segments],native_validation_unchanged=True,
        native_time_s=float(runtime.data.time),segments=count,actual_planned_total_s=2.5*count,
        path='same_joint_servo_line_and_final_target;piecewise_original_smoothstep_restarts;not_global5or7.5smoothstep')

def refine_index_work(obs,after_middle,ff_id,state,additional_cap,working,law):
    """One shared first-work FF anchor; only FF may differ from original MF output."""
    if state.get('latched_error'):raise RuntimeError('INDEX feedback latched: '+state['latched_error'])
    try:
        now=float(obs['time_s']);sample=obs['native_feedback'];sample_time=float(sample['time_s'])
        actuator=obs['robot']['actuators']['rh_A_FFJ3'];current=float(actuator['commanded']);bounds=list(map(float,actuator['range']))
        if (not all(math.isfinite(x) for x in (now,sample_time,current,*bounds)) or abs(now-sample_time)>1e-9
                or len(bounds)!=2 or not bounds[0]<=current<=bounds[1]):raise ValueError('INDEX feedback needs fresh finite current command/hard range')
        applied=after_middle.copy()
        if state.get('anchor_command_rad') is not None and (bounds!=state['hard_range'] or current>state['shared_cap_rad']):
            raise ValueError('INDEX current command/range exceeds frozen shared bound')
        if not working:
            if state.get('anchor_command_rad') is not None:applied[ff_id]=current
            return applied,dict(active=False,observed_actual_FF_command_rad=current,
                held_last_work_FF=state.get('anchor_command_rad') is not None,returned_FF_command_rad=float(applied[ff_id]))
        force=float(sample['normal_force_n_by_digit']['index'])
        if not math.isfinite(force) or force<0 or additional_cap not in (.02,.04):raise ValueError('Invalid INDEX force/additional cap')
        if state.get('anchor_command_rad') is None:
            state.update(anchor_command_rad=current,shared_cap_rad=min(bounds[1],current+additional_cap),hard_range=bounds,
                additional_cap_rad=additional_cap,work_updates=0,last_work_time_s=None)
        if (bounds!=state['hard_range'] or additional_cap!=state['additional_cap_rad'] or current>state['shared_cap_rad']
                or (state['last_work_time_s'] is not None and abs(now-state['last_work_time_s']-.05)>1e-8)):
            raise ValueError('INDEX shared anchor/cap/range or50ms fresh cadence changed')
        target,original=law(current,force,state['shared_cap_rad']);applied[ff_id]=target
        metadata=dict(active=True,native_time_s=sample_time,observation_time_s=now,native_index_force_n=force,
            current_actual_FF_command_rad=current,requested_delta_rad=original['requested_delta_rad'],applied_delta_rad=target-current,
            shared_anchor_rad=state['anchor_command_rad'],additional_cap_rad=additional_cap,shared_cap_rad=state['shared_cap_rad'],
            compiled_hard_range=bounds,goal_force_n=.12,gain=.05,maximum_delta_rad=.0005,update_interval_s=.05,
            applied_FF_command_rad=target,control_before_index=after_middle.tolist(),control_after_index=applied.tolist())
        state.update(work_updates=state['work_updates']+1,last_work_time_s=now,last_observed_command_rad=current,last_generated_command_rad=target)
        return applied,metadata
    except Exception as exc:
        state['latched_error']=type(exc).__name__+': '+str(exc)
        raise

def measure_all24(runtime):
    before=native_signature(runtime)
    values={name:float(value) for name,value in runtime.robot_observation()['joints_rad'].items() if name.startswith('rh_')}
    if len(values)!=24 or not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Fresh measurement must contain all24 finite hand/wrist joint values')
    if native_signature(runtime)!=before:raise RuntimeError('Measurement advanced or altered native state')
    return values

def check_tick(sample,native,warmup):
    for key,limit in (('max_contact_force_n',25.),('max_penetration_m',.002),
                      ('max_tip_penetration_m',.00015),('max_hand_tool_penetration_m',.002)):
        value=float(sample[key])
        if not math.isfinite(value) or value>limit:raise RuntimeError('Original per-tick quality limit: '+key)
    if sample['robot_object_contact'] or sample['robot_fixture_contact']:
        raise RuntimeError('Original per-tick forbidden robot contact')
    if warmup and (native['positive_hand_tool_contact_count'] or sample['hand_tool_contacts']
            or sample['hand_rack_contact'] or sample['robot_rack_contacts'] or sample['tool_object_contact']):
        raise RuntimeError('Away warmup contacted tool/rack/object')

def verify_grasp(runtime,grasp):
    for pad in grasp['alignment_feedback']['pads']:
        if runtime.model.body(pad['body']).id!=pad['body_id']:raise ValueError('Original pad body layout changed')
    for mapping in ('pregrasp_actuators','actuators'):
        for name,value in grasp[mapping].items():
            low,high=runtime.model.actuator_ctrlrange[runtime.actuator_ids[name]]
            if not low<=value<=high:raise ValueError('Planned grasp target outside original actuator range: '+name)

def away_check(runtime,clearance,np,certificate):
    before=native_signature(runtime)
    value=clearance.path_clearances(runtime,np.asarray([runtime.data.qpos[runtime.arm_qadr].copy()]),
        hand_qpos=None,cap=.03,zero_certificate=certificate)
    if native_signature(runtime)!=before:raise RuntimeError('Away geometric query changed native state')
    for group in ('hand_tool','hand_rack'):
        if value['minimum'][group] is None or value['minimum'][group]['distance_m']<.03:
            raise RuntimeError('Warmup requires actual hand/tool and hand/rack separation at least30mm')
    return {group:value['minimum'][group] for group in ('hand_tool','hand_rack')}

def next_stall_rows(previous,phase_before_decide,actual_TH_command,closed,row_any_contact):
    return previous+1 if phase_before_decide==11 and actual_TH_command>=closed-1e-12 and not row_any_contact else 0

def full_retention_quality(adapter):
    if not adapter.quality_complete or adapter.peak_force_n>25 or adapter.max_penetration_m>.002 or adapter.evaluator.violations:
        raise RuntimeError('Original full quality/forbidden guard after recorded row')
    contacts=adapter.runtime.observe()['contacts'];hand=set(contacts['hand_tool_contacts'])
    if ('thumb' not in hand or len(hand&{'index','middle','ring','little'})<2
            or contacts['tool_support_contacts'] or contacts['hand_rack_contact']):
        raise RuntimeError('Original full63 retention lost after recorded continuation row')

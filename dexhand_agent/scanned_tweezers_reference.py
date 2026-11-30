"""Prepared engineering acquisition/preparation; original full continuation unvalidated."""
from copy import deepcopy
from math import isfinite
import numpy as np
from .scanned_tweezers import ScannedTweezersReference
from .long_tweezers import _action

ABSOLUTE_TH_CAP = .15789594266218582

def pose_record(pose):
    return None if pose is None else [part.tolist() if hasattr(part,'tolist') else deepcopy(part) for part in pose]

def middle_target(current, normal_force, shared_cap):
    if not all(isfinite(x) for x in (current,normal_force,shared_cap)) or normal_force<0 or current>shared_cap:
        raise ValueError('Expected finite native middle force and command within original sharedcap')
    requested=.05*(.12-normal_force)
    delta=max(0.,min(.0005,requested,shared_cap-current))
    return current+delta,dict(native_middle_force_n=normal_force,current_command_rad=current,
        requested_delta_rad=requested,applied_delta_rad=delta,shared_cap_rad=shared_cap,
        goal_force_n=.12,update_interval_s=.05,maximum_delta_per_200ms_rad=.002)


class PortableScannedTweezersReference(ScannedTweezersReference):
    candidate_full_validated = False

    def __init__(self, profile, actuator_ids, preparation_gate, action_guard=None):
        super().__init__(deepcopy(profile))
        self.actuator_ids = dict(actuator_ids)
        self.preparation_gate = preparation_gate
        self.action_guard = action_guard
        self.closed_anchor_registered = False
        self.reregistration_record = None
        self.preload_trace = []; self.preload_updates = 0; self.preload_status = 'not_started'
        self.preload_ready = False; self.preload_anchor_command = None; self.preload_range = None
        self.lift_step = 0; self.hold_step = 0
        self.prelift_start_time_s = None; self.ramp_end_time_s = None
        self.frozen_command_anchors = None; self.frozen_control_ranges = None
        self.frozen_c0_m = None; self.frozen_c0_quat_wxyz = None; self.frozen_tip_gap_m = None
        self.frozen_thumb_force_goal_n = None; self.frozen_thumb_force_goal_source = None
        self.frozen_mf_preload_anchor = None; self.frozen_mf_shared_cap = None
        self.control_trace = []
        self._preparation_stage = 'pickup_open'
        self._prepared_thumb = None; self._operating_thumb = None
        self._work_moves = 0; self._working_macro = False; self._operating_ready = False
        self.acquisition_decisions = 0

    def _supported_preload(self,obs):
        if (self.phase!=3 or self.alignment_steps[3]<6 or self.prelift_start_time_s is not None or self.preload_ready):
            return None
        goals={'rh_A_FFJ3':.12,'rh_A_MFJ3':.12};digits={'rh_A_FFJ3':'index','rh_A_MFJ3':'middle'}
        sample=deepcopy(obs['native_feedback']);now=float(obs['time_s']);sample_time=float(sample['time_s'])
        if not all(isfinite(x) for x in (now,sample_time)) or abs(now-sample_time)>1e-9:
            raise ValueError('Supported preload requires current finite native sample')
        before={};ranges={};forces={}
        for channel in goals:
            actuator=obs['robot']['actuators'][channel]
            before[channel]=float(actuator['commanded']);ranges[channel]=list(map(float,actuator['range']))
            forces[channel]=float(sample['normal_force_n_by_digit'][digits[channel]])
            low,high=ranges[channel]
            if not all(isfinite(x) for x in (before[channel],low,high,forces[channel])) or not low<=before[channel]<=high or forces[channel]<0:
                raise ValueError('Supported preload requires finite force/command/hard range')
        if self.preload_anchor_command is None:
            self.preload_anchor_command=before.copy();self.preload_range=deepcopy(ranges)
        caps={name:min(self.preload_range[name][1],self.preload_anchor_command[name]+(.06 if name=='rh_A_MFJ3' else .06)) for name in goals}
        handoff_min={'rh_A_FFJ3':.108,'rh_A_MFJ3':.108}
        if ranges!=self.preload_range or any(before[n]>caps[n] for n in goals):raise ValueError('Preload hard range or cap changed')
        contacts=set(obs['contacts']['hand_tool_contacts']);all_three={'thumb','index','middle'}<=contacts
        supports=obs['contacts']['tool_support_contacts'];hand_rack=bool(obs['contacts']['hand_rack_contact'])
        supported=bool(supports) and all(n.startswith('rack_cup26_') for n in supports) and not hand_rack
        row=dict(time_s=now,native_sample=sample,updates_before=self.preload_updates,commanded_before=before,
            anchor_command=self.preload_anchor_command.copy(),command_caps=caps,goals_n=goals,handoff_fraction=.9,handoff_min_forces_n=handoff_min,hand_contacts=sorted(contacts),
            tool_support_contacts=list(supports),hand_rack_contact=hand_rack)
        if not supports and not hand_rack and all_three:
            self.preload_ready=True;self.preload_status='retained_free_handoff'
        elif not supported or 'thumb' not in contacts:
            self.preload_status='stopped_support_or_thumb_lost'
        elif all(forces[n]>=handoff_min[n] for n in goals) and all_three:
            self.preload_ready=True;self.preload_status='dual_force_band_handoff'
        elif self.preload_updates>=30:
            self.preload_status='stopped_thirty_updates_goals_unmet'
        elif any(forces[n]<goals[n] and before[n]>=caps[n] for n in goals):
            self.preload_status='stopped_required_channel_command_cap'
        else:
            deltas={n:max(0.,min(.002,.2*(goals[n]-forces[n]),caps[n]-before[n])) for n in goals}
            if any(deltas.values()):
                after={n:min(caps[n],before[n]+deltas[n]) for n in goals}
                self.preload_updates+=1;self.preload_status='supported_dual_preload'
                row.update(commanded_after=after,deltas_rad={n:after[n]-before[n] for n in goals},
                    status=self.preload_status,updates_after=self.preload_updates)
                self.preload_trace.append(row)
                return _action('supported_ff_mf_preload30',.2,targets=after)
            self.preload_status='stopped_force_goals_without_three_digits'
        row.update(status=self.preload_status,updates_after=self.preload_updates)
        self.preload_trace.append(row)
        return None if self.preload_ready else _action('finish',.02)

    def _slow_lift(self,obs):
        if self.prelift_start_time_s is None:
            if self.phase!=3 or self.alignment_steps[3]<6:
                return super().decide(obs)
        elif self.phase!=4 or self.hold_step>=11:
            return super().decide(obs)
        contacts=set(obs['contacts']['hand_tool_contacts'])
        if 'thumb' not in contacts or len(contacts&{'index','middle','ring','little'})<2:
            return super().decide(obs)
        ff,th,mf='rh_A_FFJ3','rh_A_THJ2','rh_A_MFJ3'
        before={};ranges={}
        for channel in (ff,th,mf):
            actuator=obs['robot']['actuators'][channel]
            command=float(actuator['commanded']);low,high=map(float,actuator['range'])
            if not all(isfinite(x) for x in (command,low,high)) or not low<=command<=high:
                raise ValueError('Feedback command or hard range is invalid')
            before[channel]=command;ranges[channel]=[low,high]
        sample=deepcopy(obs['native_feedback']);now=float(obs['time_s'])
        force=float(sample['normal_force_n_by_digit']['index']);middle_force=float(sample['normal_force_n_by_digit']['middle']);thumb_force=float(sample['normal_force_n_by_digit']['thumb']);gap=float(sample['tip_center_opening_m'])
        sample_time=float(sample['time_s'])
        if not all(isfinite(x) for x in (now,sample_time,force,middle_force,thumb_force,gap)) or force<0 or middle_force<0 or thumb_force<0 or gap<0 or abs(sample_time-now)>1e-9:
            raise ValueError('Feedback requires finite current native force and gap')
        preload=getattr(self,'preload_anchor_command',None)
        if not isinstance(preload,dict) or mf not in preload:raise ValueError('MF feedback requires its static preload anchor')
        mf_static=float(preload[mf])
        if not isfinite(mf_static) or not ranges[mf][0]<=mf_static<=before[mf]:raise ValueError('MF static preload anchor inconsistent')
        if self.frozen_mf_preload_anchor is not None and mf_static!=self.frozen_mf_preload_anchor:
            raise ValueError('MF static preload anchor changed after first lift')
        if self.prelift_start_time_s is None:
            if self.last_closed_alignment_pose is None:
                raise RuntimeError('Slow lift requires the retained closed C0 command')
            position,quaternion=self.last_closed_alignment_pose
            self.frozen_c0_m=[float(x) for x in position]
            self.frozen_c0_quat_wxyz=[float(x) for x in quaternion]
            self.frozen_command_anchors=before.copy();self.frozen_control_ranges=deepcopy(ranges)
            self.frozen_tip_gap_m=gap
            self.frozen_thumb_force_goal_n=thumb_force
            self.frozen_thumb_force_goal_source=dict(time_s=sample_time,source="first-lift native thumb normal; cached once")
            self.frozen_mf_preload_anchor=mf_static
            self.frozen_mf_shared_cap=min(ranges[mf][1],mf_static+.06)
            if before[mf]>self.frozen_mf_shared_cap:raise ValueError('MF command exceeds shared static+dynamic cap')
            self.prelift_start_time_s=now
        gap_request=.5*(gap-self.frozen_tip_gap_m)/.043599
        thumb_force_request=.2*(self.frozen_thumb_force_goal_n-thumb_force)
        requested={ff:.2*(.18-force),th:max(gap_request,thumb_force_request),mf:.2*(.08-middle_force)}
        caps={ff:.06,th:.04,mf:self.frozen_mf_shared_cap-self.frozen_command_anchors[mf]};steps={ff:.002,th:.004,mf:.002};after={};deltas={}
        for channel in (ff,th,mf):
            cap=self.frozen_mf_shared_cap if channel==mf else min(self.frozen_control_ranges[channel][1],self.frozen_command_anchors[channel]+caps[channel])
            if ranges[channel]!=self.frozen_control_ranges[channel] or before[channel]>cap:
                raise ValueError('Feedback command exceeds its frozen cap or hard range changed')
            delta=max(0.,min(steps[channel],requested[channel],cap-before[channel]))
            after[channel]=min(cap,before[channel]+delta)
            deltas[channel]=after[channel]-before[channel]
        self.phase=4
        if self.lift_step<60:
            self.lift_step+=1;height=self.lift_step*.0005;stage='lift'
            position=[self.frozen_c0_m[0],self.frozen_c0_m[1],self.frozen_c0_m[2]+height]
            action=_action('lift' if self.lift_step==1 else 'slow_load_lift',.2,position,
                           list(self.frozen_c0_quat_wxyz),after)
            if self.lift_step==60:self.ramp_end_time_s=now+.2
        else:
            self.hold_step+=1;height=.030;stage='hold'
            action=_action('slow_load_hold',.2,targets=after)
            if self.hold_step==11:self.phase=5
        self.control_trace.append(dict(native_sample=sample,time_s=now,phase_stage=stage,
            lift_step=self.lift_step,hold_step=self.hold_step,height_m=height,
            commanded_before=before,commanded_after=after,deltas_rad=deltas,
            requested_deltas_rad=requested,caps_rad=caps,frozen_tip_gap_m=self.frozen_tip_gap_m,
            frozen_thumb_force_goal_n=self.frozen_thumb_force_goal_n,thumb_gap_request_rad=gap_request,thumb_force_request_rad=thumb_force_request))
        return action

    def _acquire(self, obs):
        event = None
        if self.phase == 3 and self.alignment_steps[3] == 0 and not self.closed_anchor_registered:
            event = dict(time_s=float(obs['time_s']),closed_alignment_steps_before=0,
                previous_anchor=pose_record(self.alignment_registered_pose),tool_observation=deepcopy(obs['tool']),
                operation='clearoneanchorbeforefirstclosedalignment;retainallbiasesandfreezeagain')
            self.reregistration_record = event
            self.alignment_registered_pose = None
            self.closed_anchor_registered = True
        if self.phase == 3 and self.alignment_steps[3] >= 6:
            action = self._supported_preload(obs)
            if action is None:
                action = self._slow_lift(obs)
        elif self.prelift_start_time_s is not None and self.phase == 4 and self.hold_step < 11:
            action = self._slow_lift(obs)
        else:
            action = super().decide(obs)
        if event is not None:
            event.update(registered_anchor=pose_record(self.alignment_registered_pose), issued_action=deepcopy(action))
        return action

    def _require_gate(self, opening):
        gate = self.preparation_gate(opening=opening)
        if not gate['passed']:
            raise RuntimeError('Native preparation window rejected: ' + repr(gate))

    def _thumb_action(self, obs, stage, duration, target):
        low, high = obs['robot']['actuators']['rh_A_THJ2']['range']
        if not low <= target <= min(high, ABSOLUTE_TH_CAP):
            raise ValueError('Preparation target exceeds original thumb hardware/absolute cap')
        return _action(stage,duration,targets={'rh_A_THJ2':target})

    def decide(self, obs):
        self._working_macro = False
        if self.phase <= 4:
            if self.acquisition_decisions >= 132:
                raise RuntimeError('Original acquisition decision budget exhausted; incomplete')
            self.acquisition_decisions += 1
            return self._acquire(obs)
        if self._operating_ready:
            return super().decide(obs)  # Original phase8+, never qualified by this prepared candidate.
        th = float(obs['robot']['actuators']['rh_A_THJ2']['commanded'])
        if self._preparation_stage == 'pickup_open':
            self._require_gate(False)
            self._prepared_thumb = th - float(self.profile.get('reference_grasp',{}).get('pickup_open_backoff_rad',.01))
            self._preparation_stage = 'pickup_hold'
            return self._thumb_action(obs,'opening',1.2,self._prepared_thumb)
        if self._preparation_stage == 'pickup_hold':
            self._preparation_stage = 'work'
            return self._thumb_action(obs,'opening_hold',2.2,self._prepared_thumb)
        if self._preparation_stage == 'work' and self._work_moves < 3:
            if self._work_moves == 0:
                self._require_gate(True)
                self.profile.setdefault('reference_grasp',{})['working_pitch_rad'] = -np.pi/2
            self._working_macro = True
            self._work_moves += 1
            self.phase = 5 + self._work_moves
            return self._tip_pose(obs,[.35,.02,.35],'rear_grip_level',duration=2.5)
        if self._preparation_stage == 'work':
            self._operating_thumb = th + float(self.profile.get('reference_grasp',{}).get('operating_open_increment_rad',.09))
            self._preparation_stage = 'operating_hold'
            return self._thumb_action(obs,'operating_ramp',1.2,self._operating_thumb)
        if self._preparation_stage == 'operating_hold':
            self._preparation_stage = 'operating_gate'
            return self._thumb_action(obs,'operating_hold',2.2,self._operating_thumb)
        self._require_gate(True)
        closed = th + float(self.profile.get('reference_grasp',{}).get('closure_stroke_rad',.15))
        low, high = obs['robot']['actuators']['rh_A_THJ2']['range']
        if not low <= th < closed <= min(high,ABSOLUTE_TH_CAP):
            raise ValueError('Derived operating closure exceeds original cap')
        self.profile.setdefault('reference_grasp',{})['closure_control'] = dict(
            actuator='rh_A_THJ2',open_value=th,closed_value=closed)
        self._operating_ready = True
        return super().decide(obs)

    def validate_action(self, runtime, action):
        if float(runtime.data.ctrl[runtime.actuator_ids['rh_A_THJ2']]) > ABSOLUTE_TH_CAP or any(
                t['actuator'] == 'rh_A_THJ2' and t['value'] > ABSOLUTE_TH_CAP for t in action.get('targets',[])):
            raise RuntimeError('Original absolute thumb cap exceeded')
        if self.action_guard is not None:
            self.action_guard(runtime,self,action)

    def refine_control(self, obs, proposed, action):
        applied = proposed.copy()
        if not self._working_macro:
            return applied, {}
        sample = obs['native_feedback']
        if (not isfinite(float(obs['time_s'])) or not isfinite(float(sample['time_s']))
                or abs(float(obs['time_s'])-float(sample['time_s'])) > 1e-9):
            raise ValueError('Moving feedback requires current native sample')
        mf = 'rh_A_MFJ3'; actuator = obs['robot']['actuators'][mf]
        if self.frozen_mf_shared_cap is None or actuator['range'] != self.frozen_control_ranges[mf]:
            raise ValueError('Moving feedback lost original shared cap/range')
        applied[self.actuator_ids[mf]], metadata = middle_target(float(actuator['commanded']),
            float(sample['normal_force_n_by_digit']['middle']),self.frozen_mf_shared_cap)
        metadata.update(native_time_s=float(sample['time_s']),proposed_middle_rad=float(proposed[self.actuator_ids[mf]]),
            original_static_anchor_rad=self.frozen_mf_preload_anchor)
        return applied, metadata

    def check_after_control(self, adapter, action):
        if adapter.peak_force_n > 25 or adapter.max_penetration_m > .002 or adapter.evaluator.violations:
            raise RuntimeError('Original physical quality/forbidden-contact guard reached')
        if not self._operating_ready and self.phase >= 5:
            contacts = adapter.runtime.observe()['contacts']
            hand = set(contacts['hand_tool_contacts'])
            if ('thumb' not in hand or len(hand & {'index','middle','ring','little'}) < 2
                    or contacts['tool_support_contacts'] or contacts['hand_rack_contact']):
                raise RuntimeError('Preparation retention lost after recorded control')

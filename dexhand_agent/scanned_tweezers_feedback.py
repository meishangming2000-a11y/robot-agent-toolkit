"""Read-only native forces/gap; no observe or physics recursion."""
import numpy as np
import mujoco

def unsupported_duration(samples,start_time_s,initial_tool_z_m):
    """Consecutive recorded 500Hz rows, after the final commanded30mm ramp; actual20mm original height gate retained."""
    begin=previous=None;best_start=best_end=None;maximum=0.;count=eligible_count=gaps=0
    for sample in samples:
        time=float(sample['time_s'])
        if not 0<=time<float('inf'):raise ValueError('Invalid audit time')
        if time<start_time_s-1e-9:continue
        if previous is not None:
            if time<=previous:raise ValueError('Nonmonotonic audit time')
            if abs(time-previous-.002)>1e-8:begin=None;gaps+=1
        previous=time;count+=1
        contacts=set(sample['hand_tool_contacts'])
        eligible=('thumb' in contacts and len(contacts&{'index','middle','ring','little'})>=2
            and not sample['tool_support_contacts'] and not sample['hand_rack_contact']
            and not sample['tool_object_contact'] and sample['tool_pos_m'][2]-initial_tool_z_m>=.02)
        if not eligible:begin=None;continue
        eligible_count+=1
        if begin is None:begin=time
        duration=time-begin
        if duration>maximum:maximum=duration;best_start=begin;best_end=time
    return dict(passed=maximum+1e-9>=2.,max_run_s=maximum,start_s=best_start,end_s=best_end,
        threshold_s=2.,time_tolerance_s=1e-9,window_start_s=start_time_s,rows=count,eligible_rows=eligible_count,
        cadence_gaps=gaps,diagnostic_only=True,qualified=False,
        condition='originalthree-digitclasses,noANYtool_support_contacts,nohand_rack;500Hzobservedrows,nointerpolation',
        support_labels_use_existing_thresholds=True,
        height_scope='post30mmrampANDactual>=20mmfromTHISreset;originalpickupcriterionalsoreported')

def native_tip_gap(runtime):
    data=runtime.data;rotation=data.body('tweezers').xmat.reshape(3,3)
    return float((data.site('tweezer_tip_moving_center').xpos-data.site('tweezer_tip_reference_center').xpos)@rotation[:,2])

def native_contact_margin(runtime):
    model,data=runtime.model,runtime.data;toolids={model.body(n).id for n in ('tweezers','tweezer_leaf')}
    tip=data.site('tweezer_tip_reference_center').xpos;axis=data.body('tweezers').xmat.reshape(3,3)[:,1];margins=[]
    for i,contact in enumerate(data.contact):
        bids=[int(model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)]
        if not any(bids[a] in toolids and model.body(bids[b]).name.startswith('rh_') for a,b in ((0,1),(1,0))):continue
        force=np.zeros(6);mujoco.mj_contactForce(model,data,i,force)
        if force[0]>.01:margins.append(float((tip-contact.pos)@axis))
    return min(margins,default=None)

def reopen_window(rows,initial_height_m,before_gap_m):
    if not rows:return dict(passed=False,rows=0,error='No native reopen hold samples')
    audit=unsupported_duration(rows,float(rows[0]['time_s']),initial_height_m)
    threshold=before_gap_m-.0015
    gap_rows=sum(bool(np.isfinite(r['tip_center_opening_m']) and r['tip_center_opening_m']>=threshold) for r in rows)
    quality_rows=sum(bool(np.isfinite(r['max_contact_force_n']) and np.isfinite(r['max_penetration_m'])
        and r['max_contact_force_n']<=25 and r['max_penetration_m']<=.002) for r in rows)
    margins=[r.get('minimum_contact_behind_tip_m') for r in rows]
    margin_rows=sum(bool(v is not None and np.isfinite(v) and v>=.025) for v in margins)
    audit.update(expected_rows=1101,expected_duration_s=2.2,gap_threshold_m=threshold,gap_passing_rows=gap_rows,
        quality_passing_rows=quality_rows,first_gap_m=rows[0]['tip_center_opening_m'],last_gap_m=rows[-1]['tip_center_opening_m'],
        min_gap_m=min(r['tip_center_opening_m'] for r in rows),max_gap_m=max(r['tip_center_opening_m'] for r in rows),
        original_before_gap_m=before_gap_m,partial_reopen_is_not_original_open=True,
        contact_margin_threshold_m=.025,contact_margin_passing_rows=margin_rows,
        min_contact_margin_m=min((v for v in margins if v is not None and np.isfinite(v)),default=None))
    audit['passed']=bool(audit['passed'] and audit['rows']==audit['eligible_rows']==gap_rows==quality_rows==1101
        and margin_rows==1101 and audit['cadence_gaps']==0 and audit['max_run_s']+1e-9>=2.2)
    return audit

def operating_open_gate(rows,initial_height_m):
    audit=reopen_window(rows,initial_height_m,.0075) # All1101 gaps >=6mm, without an earlier-before reference.
    audit.pop('original_before_gap_m',None)
    margins=[r.get('minimum_contact_behind_tip_m') for r in rows]
    margin_rows=sum(bool(v is not None and np.isfinite(v) and v>=.025) for v in margins)
    span=audit['max_gap_m']-audit['min_gap_m'] if rows else None
    audit.update(actual_gap_span_m=span,claimed_static_equilibrium=False,extra_stability_gate_applied=False,contact_margin_threshold_m=.025,
        contact_margin_passing_rows=margin_rows,purpose='entire2.2s retained operating aperture; dynamic before not yet frozen')
    audit['passed']=bool(audit['passed'] and margin_rows==1101 and span is not None)
    return audit

def read_native_feedback(runtime):
    model, data = runtime.model, runtime.data
    toolids = {model.body(name).id for name in ('tweezers','tweezer_leaf')}
    labels = ('thumb','index','middle','ring','little','palm','other_hand')
    normal = dict.fromkeys(labels,0.); world_z = dict.fromkeys(labels,0.); count = 0
    for index, contact in enumerate(data.contact):
        if contact.exclude != 0: continue
        bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)]
        for own, other in ((0,1),(1,0)):
            body = model.body(bodies[other]).name
            if bodies[own] not in toolids or not body.startswith('rh_'): continue
            force = np.zeros(6); mujoco.mj_contactForce(model,data,index,force)
            if not force[0] > 0: continue
            digit = next((label for prefix,label in (('rh_th','thumb'),('rh_ff','index'),('rh_mf','middle'),
                ('rh_rf','ring'),('rh_lf','little'),('rh_palm','palm')) if body.startswith(prefix)),'other_hand')
            on_tool = contact.frame.reshape(3,3).T @ force[:3] * (1 if own == 1 else -1)
            normal[digit] += float(force[0]); world_z[digit] += float(on_tool[2]); count += 1
    return dict(time_s=float(data.time), normal_force_n_by_digit=normal,
        force_on_tool_world_z_n_by_digit=world_z, positive_hand_tool_contact_count=count,
        tip_center_opening_m=native_tip_gap(runtime), minimum_contact_behind_tip_m=native_contact_margin(runtime))

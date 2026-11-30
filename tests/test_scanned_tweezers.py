"""Lightweight provenance/XML and false-positive controls; no simulator launch."""

import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import numpy as np

from dexhand_agent.scanned_tweezers import (CONDITIONED_SHA256, RAW_SHA256, TASK_ID,
    ScannedTweezersEvaluator, ScannedTweezersReference, end_rack_supports, load_profile, profile_path, scanned_tweezers_scene_xml)


def profile(tmp_path):
    files = {}
    for name in ("r.stl", "m.stl", "rc.stl", "mc.stl"):
        dtype=np.dtype([('normal','<f4',3),('points','<f4',(3,3)),('attr','<u2')])
        data=np.zeros(2,dtype=dtype)
        data['points']=[[[ -.004,-.03,-.005],[.004,-.03,-.005],[0,-.03,.005]],
                        [[-.004,-.015,-.005],[.004,.05,-.005],[0,.08,.005]]]
        payload=b'unit-test synthetic STL'.ljust(80,b' ')+(2).to_bytes(4,'little')+data.tobytes()
        (tmp_path/name).write_bytes(payload)
        files[name] = hashlib.sha256(payload).hexdigest()
    inertial = dict(mass_kg=.01, center_m=[0,0,0], diaginertia_kg_m2=[1e-5,1e-5,1e-5])
    value = dict(task_id=TASK_ID, profile_version=1, raw_sha256=RAW_SHA256,
        conditioned_sha256=CONDITIONED_SHA256, private_only=True, physical_calibrated=False,
        files=files, visual_meshes=dict(reference="r.stl",moving="m.stl"),
        collision_meshes=dict(reference=["rc.stl"],moving=["mc.stl"]),
        hinge_pivot_m=[0,-.03,0], tip_centers_m=dict(reference=[0,.08,-.001],moving=[0,.11,.001]),
        rack_supports=[dict(center_m=[-.05,-.0096,0],halfsize_m=[.05,.004,.012]),
                       dict(center_m=[-.05,.0504,0],halfsize_m=[.05,.004,.012])],
        scan_bounds_tool_m=[[-.004,-.036,-.007],[.004,.084,.007]],
        fidelity={label:dict(collision_segments=[dict(local_bounds_m=[[-.004,-.05,-.007],[.004,.12,.007]])])
                  for label in ('reference','moving')},
        physics_assumptions=dict(reference=inertial,moving=inertial,hinge_range_rad=[-.2,.05],
                                 stiffness_nm_rad=.05,damping_nms_rad=.0001))
    path=tmp_path/"profile.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def sample(t, **changes):
    result=dict(time_s=t,tool_pos_m=[0,0,.3],object_pos_m=[0,0,.25],
        hand_tool_contacts=["thumb","index","middle"],tool_support_contacts=[],
        object_tip_contacts=[],object_other_tool_contact=False,tool_object_contact=False,
        object_fixture_contacts=["source_top"],object_goal_support=False,robot_object_contact=False,
        robot_fixture_contact=False,max_tip_penetration_m=0.,max_hand_tool_penetration_m=0.,
        object_speed_m_s=0.,tip_object_clearance_m=.06,object_to_goal_xy_m=.1,
        tool_palm_relative_pos_m=[0,0,.08],tool_palm_relative_quat_wxyz=[1,0,0,0])
    result.update(changes)
    return result


def test_profile_resolves_outside_cwd_and_rejects_altered_scan(tmp_path):
    path=profile(tmp_path)
    assert load_profile(path)["resolved_files"]["r.stl"] == str((tmp_path/"r.stl").resolve())
    (tmp_path/"r.stl").write_bytes(b"unrelated shape")
    # The unchanged profile must not cache verification of altered asset bytes.
    with pytest.raises(ValueError,match="hash mismatch"):
        load_profile(path)


def test_profile_default_is_explicit_private_cache(tmp_path,monkeypatch):
    monkeypatch.setenv("ROBOT_AGENT_SCAN_ASSET_ROOT",str(tmp_path))
    assert profile_path() == (tmp_path/"tweezers/profile.json").resolve()


def test_xml_replaces_old_procedural_tool_with_pinned_leaf_meshes(tmp_path):
    root=ET.fromstring(scanned_tweezers_scene_xml(profile=load_profile(profile(tmp_path))))
    tool=root.find(".//body[@name='tweezers']")
    assert tool.find("freejoint") is not None
    assert tool.find(".//joint[@name='tweezer_leaf_hinge']").get("stiffness") == "0.05"
    assert tool.find(".//geom[@name='reference_handle']") is None
    assert tool.find(".//geom[@name='moving_handle']") is None
    assert all(g.get("type")=="mesh" for g in tool.findall(".//geom"))
    assert root.find("equality") is None
    for label in ("reference","moving"):
        assert tool.find(f".//geom[@name='tweezer_tip_{label}']") is not None
        assert tool.find(f".//geom[@name='scan_{label}_appearance']").get("contype")=="0"


def test_thumb_and_multiple_fingers_are_required_continuously():
    evaluator=ScannedTweezersEvaluator(.2,.25,[0,0,.25])
    for i in range(1101):
        evaluator.update(sample(i*.002,hand_tool_contacts=["index","middle","ring","palm"]))
    assert not evaluator.summary()["criteria"]["tool_lift_hold_2s"]
    assert evaluator.summary()["task_id"]==TASK_ID
    for i in range(1101,2202):
        evaluator.update(sample(i*.002))
    assert evaluator.summary()["criteria"]["tool_lift_hold_2s"]


def test_contact_shortcut_and_penetration_cannot_qualify_scanned_task():
    evaluator=ScannedTweezersEvaluator(.2,.25,[0,0,.25])
    evaluator.update(sample(0,max_tip_penetration_m=.0002,robot_object_contact=True))
    evaluator.update(sample(.002))
    summary=evaluator.summary()
    assert not summary["success"]
    assert set(summary["violations"])=={"tip_penetration","robot_object_contact"}


def preparation_tool():
    path=Path(__file__).resolve().parents[1]/"tools/prepare_scanned_tweezers.py"
    spec=importlib.util.spec_from_file_location("prepare_scanned_tweezers",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_product_preparation_rejects_unpinned_input_before_processing(tmp_path):
    tool=preparation_tool()
    bad=tmp_path/"unrelated.stl";bad.write_bytes(b"different scan")
    with pytest.raises(ValueError,match="Conditioned source SHA-256"):
        tool.load_oriented_triangles(bad)
    with pytest.raises(ValueError,match="Raw source SHA-256"):
        tool.run(bad,bad,tmp_path/"output",.120)
    assert not (tmp_path/"output").exists()


def test_product_preparation_never_overwrites_a_prepared_directory(tmp_path):
    tool=preparation_tool()
    existing=tmp_path/"private_cache";existing.mkdir()
    sentinel=existing/"profile.json";sentinel.write_text("keep")
    with pytest.raises(FileExistsError,match="fresh private directory"):
        tool.run(tmp_path/"raw",tmp_path/"conditioned",existing,.120)
    assert sentinel.read_text()=="keep"


def test_reference_stops_before_lift_when_full_grasp_is_absent():
    reference=ScannedTweezersReference(profile={"reference_grasp":{}})
    reference.phase=3
    action=reference.decide({"contacts":{"hand_tool_contacts":["middle","ring"]}})
    assert action["operation"]=="finish"
    assert action["palm_target_m"] is None


def test_unused_fingers_are_parked_during_elevated_approach_before_descent():
    parking={"rh_A_RFJ3": .4, "rh_A_RFJ0": 1.1, "rh_A_LFJ3": .5, "rh_A_LFJ0": .9}
    reference=ScannedTweezersReference(profile={"reference_grasp":{"pregrasp_actuators":parking}})
    obs=dict(tool=dict(position_m=[.53,-.13,.242]))
    approach=reference.decide(obs)
    assert {target['actuator']:target['value'] for target in approach['targets']}==parking
    assert approach['palm_target_m'][2]>.32
    descent=reference.decide(obs)
    assert descent['targets']==[]  # Hold the already established parked controls.


def feedback_pregrasp():
    configuration=dict(palm_tool_translation_m=[0,0,.05],palm_tool_rotation=np.eye(3).tolist(),
        control_targets={},freeze_rack_frame=True)
    reference=ScannedTweezersReference(profile={"reference_grasp":dict(
        palm_offset_world_m=[0,0,.05],palm_quat_wxyz=[1,0,0,0],
        pregrasp_actuators={"rh_A_RFJ3":1.2},alignment_feedback=configuration)})
    observation=dict(tool=dict(position_m=[0,0,.2],quat_wxyz=[1,0,0,0]),
        robot=dict(palm_position_m=[0,0,.33],palm_axes_world=np.eye(3).tolist()))
    return reference,observation


def test_pregrasp_tracking_corrects_sag_above_tool_before_descent():
    reference,obs=feedback_pregrasp()
    reference.decide(obs)
    obs['robot']['palm_position_m'][2]=.318
    correction=reference.decide(obs)
    assert 'scan_pregrasp_correct' in correction['memory']
    assert correction['palm_target_m'][2]>.33
    assert reference.phase==1


def test_feedback_descent_uses_short_steps_and_keeps_registered_rack_frame():
    reference,obs=feedback_pregrasp()
    reference.decide(obs)
    obs['tool']['position_m']=[.04,-.03,.18]
    descent=reference.decide(obs)
    assert 'scan_descend_feedback' in descent['memory']
    assert descent['palm_target_m'][:2]==pytest.approx([0,0])
    assert .325-1e-12<=descent['palm_target_m'][2]<.33
    assert reference.phase==1


def test_pregrasp_tracking_has_a_bounded_failure_instead_of_blind_descent():
    reference,obs=feedback_pregrasp()
    reference.decide(obs)
    obs['robot']['palm_position_m'][2]=.318
    for _ in range(6):
        correction=reference.decide(obs)
        assert correction['palm_target_m'][2]>=.33
    with pytest.raises(RuntimeError,match='pregrasp.*tracking.*budget'):
        reference.decide(obs)


@pytest.mark.parametrize('position_error_m,rotation_error_deg',[(.002,0.),(0.,1.)])
def test_pregrasp_must_meet_one_mm_and_half_degree_before_descent(position_error_m,rotation_error_deg):
    reference,obs=feedback_pregrasp()
    reference.decide(obs)
    obs['robot']['palm_position_m'][2]-=position_error_m
    angle=np.deg2rad(rotation_error_deg);c,s=np.cos(angle),np.sin(angle)
    obs['robot']['palm_axes_world']=[[c,-s,0],[s,c,0],[0,0,1]]
    action=reference.decide(obs)
    assert 'scan_pregrasp_correct' in action['memory']
    assert reference.pregrasp_height_m==pytest.approx(.08)


def test_working_pitch_raises_rear_hand_while_pivoting_at_measured_tip():
    from dexhand_agent.runtime import _quaternion
    upright=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
    obs=dict(tool=dict(quat_wxyz=_quaternion(upright).tolist(),reference_tip_m=[0,0,0]),
        robot=dict(palm_position_m=[.08,0,0],palm_axes_world=np.eye(3).tolist()))
    flat=ScannedTweezersReference(profile={"reference_grasp":{}})._tip_pose(obs,[0,0,0],"test")
    pitched=ScannedTweezersReference(profile={"reference_grasp":{"working_pitch_rad":-.5}})._tip_pose(obs,[0,0,0],"test")
    assert flat["palm_target_m"][2]==pytest.approx(0,abs=1e-12)
    assert pitched["palm_target_m"][2]>.038
    assert np.linalg.norm(pitched["palm_target_m"])==pytest.approx(.08)


def test_measured_closure_channel_replaces_legacy_thumb_feedback():
    reference=ScannedTweezersReference(profile={"reference_grasp":{"closure_control":
        dict(actuator="rh_A_FFJ3",open_value=1.2,closed_value=.9)}})
    obs=dict(contacts=dict(max_contact_normal_n_by_tip=dict(reference=0.,moving=0.)),
        robot=dict(actuators={"rh_A_FFJ3":dict(commanded=1.1)}))
    action=reference._grip_feedback(obs)
    assert set(action)=={"rh_A_FFJ3"}
    assert .9<=action["rh_A_FFJ3"]<1.1


def test_phase_seven_preserves_calibrated_opposition_instead_of_old_thumb_pose():
    from dexhand_agent.runtime import _quaternion
    reference=ScannedTweezersReference(profile={"reference_grasp":{
        "actuators":{"rh_A_FFJ3":1.2,"rh_A_THJ5":-.1},
        "closure_control":dict(actuator="rh_A_FFJ3",open_value=1.2,closed_value=.9)}})
    reference.phase=7
    upright=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
    obs=dict(tool=dict(quat_wxyz=_quaternion(upright).tolist(),reference_tip_m=[.35,.02,.35]),
        robot=dict(palm_position_m=[.43,.02,.38],palm_axes_world=np.eye(3).tolist()))
    action=reference.decide(obs)
    assert {t['actuator']:t['value'] for t in action['targets']}=={"rh_A_FFJ3":1.2,"rh_A_THJ5":-.1}
    assert reference.phase==8


def test_release_uses_current_measured_closure_command_without_over_squeezing():
    reference=ScannedTweezersReference(profile={"reference_grasp":{"closure_control":
        dict(actuator="rh_A_FFJ3",open_value=1.2,closed_value=.9)}})
    reference.phase=27
    obs=dict(goal=dict(position_m=[.45,.02,.16]),tool=dict(reference_tip_m=[.471,.0216,.164]),
        robot=dict(palm_position_m=[.55,.02,.2],palm_quat_wxyz=[1,0,0,0],
                   actuators={"rh_A_FFJ3":dict(commanded=1.)}))
    action=reference.decide(obs)
    assert action['targets']==[dict(actuator="rh_A_FFJ3",value=pytest.approx(1.+.2/6))]


def test_measured_grasp_alignment_compensates_sag_and_clips_actuator_bias():
    configuration=dict(palm_tool_translation_m=[0,0,.05],palm_tool_rotation=np.eye(3).tolist(),
        control_targets={"rh_A_FFJ3":1.2})
    reference=ScannedTweezersReference(profile={"reference_grasp":{"alignment_feedback":configuration}})
    obs=dict(tool=dict(position_m=[0,0,.2],quat_wxyz=[1,0,0,0]),
        robot=dict(palm_position_m=[0,0,.24],palm_axes_world=np.eye(3).tolist(),
            actuators={"rh_A_FFJ3":dict(measured=1.,range=[0,1.3])}))
    action=reference._align_grasp(obs,configuration,True)
    assert action['palm_target_m'][2]==pytest.approx(.257)
    assert action['targets']==[dict(actuator="rh_A_FFJ3",value=1.3)]
    for _ in range(20):
        action=reference._align_grasp(obs,configuration,True)
    assert reference.alignment_position_bias[2]==pytest.approx(.025)
    assert action['targets'][0]['value']<=1.3


def lift_alignment_case():
    actual=np.array([.6106318747194295,-.16725966785582608,.28133180250615336])
    config=dict(palm_tool_translation_m=actual.tolist(),palm_tool_rotation=np.eye(3).tolist(),
        control_targets={'rh_A_FFJ3':.906417051638533},freeze_rack_frame=True)
    reference=ScannedTweezersReference(profile={'reference_grasp':{'alignment_feedback':config}})
    reference.alignment_position_bias=np.array([-.000730063909162415,-.00015097769857006,.013956030682151066])
    angle=np.deg2rad(3.243895895537011);c,s=np.cos(angle),np.sin(angle)
    reference.alignment_rotation_bias=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    obs=dict(tool=dict(position_m=[0,0,0],quat_wxyz=[1,0,0,0]),goal=dict(position_m=[.45,.02,.16]),
        robot=dict(palm_position_m=actual.tolist(),palm_axes_world=np.eye(3).tolist(),palm_quat_wxyz=[1,0,0,0],
            actuators={'rh_A_FFJ3':dict(measured=.906417051638533,range=[-.261799,1.5708])}),
        contacts=dict(hand_tool_contacts=['thumb','index','middle']))
    command=reference._align_grasp(obs,config,True)
    reference.phase=3;reference.alignment_steps[3]=6
    return reference,obs,command


def test_first_lift_preserves_last_closed_alignment_position_and_rotation_command():
    reference,obs,closed=lift_alignment_case()
    lift=reference.decide(obs)
    assert lift['palm_target_m']==pytest.approx(np.asarray(closed['palm_target_m'])+[0,0,.14])
    assert lift['palm_quat_wxyz']==pytest.approx(closed['palm_quat_wxyz'])
    assert lift['duration_s']==1.8
    assert lift['targets']==[]  # Keep the established closing controls.
    assert reference.phase==4


def test_first_lift_stored_pose_is_isolated_from_returned_command_and_later_measurement():
    reference,obs,closed=lift_alignment_case()
    position=list(closed['palm_target_m']);quaternion=list(closed['palm_quat_wxyz'])
    closed['palm_target_m'][2]-=.05;closed['palm_quat_wxyz'][0]=0.
    obs['robot']['palm_position_m'][2]-=.002
    lift=reference.decide(obs)
    assert lift['palm_target_m']==pytest.approx(np.asarray(position)+[0,0,.14])
    assert lift['palm_quat_wxyz']==pytest.approx(quaternion)


@pytest.mark.parametrize('contacts',[['index','middle'],['thumb','index']])
def test_compensated_first_lift_still_requires_thumb_and_two_fingers(contacts):
    reference,obs,_=lift_alignment_case();obs['contacts']['hand_tool_contacts']=contacts
    action=reference.decide(obs)
    assert action['operation']=='finish'
    assert action['palm_target_m'] is None
    assert reference.phase==3


def test_first_lift_without_alignment_keeps_legacy_measured_palm_behavior():
    _,obs,_=lift_alignment_case()
    reference=ScannedTweezersReference(profile={'reference_grasp':{}});reference.phase=3
    lift=reference.decide(obs)
    assert lift['palm_target_m']==pytest.approx(np.asarray(obs['robot']['palm_position_m'])+[0,0,.14])
    assert lift['palm_quat_wxyz'] is None
    assert lift['duration_s']==1.8
    assert lift['targets']==[]
    assert reference.phase==4


def test_registered_rack_alignment_does_not_chase_a_moving_tool():
    configuration=dict(palm_tool_translation_m=[0,0,.05],palm_tool_rotation=np.eye(3).tolist(),
        control_targets={},freeze_rack_frame=True)
    reference=ScannedTweezersReference(profile={"reference_grasp":{"alignment_feedback":configuration}})
    obs=dict(tool=dict(position_m=[0,0,.2],quat_wxyz=[1,0,0,0]),
        robot=dict(palm_position_m=[0,0,.25],palm_axes_world=np.eye(3).tolist()))
    first=reference._align_grasp(obs,configuration,False)
    obs['tool']['position_m']=[.04,-.03,.18]
    second=reference._align_grasp(obs,configuration,False)
    assert second['palm_target_m']==pytest.approx(first['palm_target_m'])


def test_end_rack_supports_leave_the_scanned_rear_grip_workspace_open(tmp_path):
    loaded=load_profile(profile(tmp_path));supports=end_rack_supports(loaded)
    assert supports[0]['center_m'][1]<-.025
    assert supports[1]==loaded['rack_supports'][1]
    assert supports[0]['center_m'][0]-supports[0]['halfsize_m'][0]==pytest.approx(.14-.242)

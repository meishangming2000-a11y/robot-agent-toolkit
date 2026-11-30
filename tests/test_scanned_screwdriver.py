"""Lightweight contracts only: no local model compilation or physics stepping."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import dexhand_agent.scanned_screwdriver as scanned

from dexhand_agent.scanned_screwdriver import (
    PICKUP, PICKUP_ROTATION, ROTOR, SLOT_GAP_M, SOURCE_URL, PROFILE_SCHEMA, TASK_ID,
    ScannedScrewdriverEvaluator, ScannedScrewdriverReference, _quaternion,
    blade_contact, load_profile, scan_scene_xml,
)

def synthetic_profile():
    asset = dict(path='placeholder.obj', sha256='0'*64)
    return dict(schema=PROFILE_SCHEMA,
                source=dict(asset_id='044_flat_screwdriver', url=SOURCE_URL, archive_sha256='0'*64),
                mass_kg=.0984, physically_calibrated=False,
                assumptions=dict(com_inertia_basis='Synthetic unit-test tensor', friction_basis='Synthetic unit-test friction'),
                native_to_tool=dict(rotation=np.eye(3).tolist(), origin_m=[0, 0, 0]),
                tip_local_m=[0, .158, 0], com_local_m=[0, 0, 0], pickup_position_m=[.53, -.13, .245],
                pickup_yaw_deg=-90, friction=[.5, .005, .0001], fullinertia_kg_m2=[.0001, .00001, .0001, 0, 0, 0],
                blade_bounds_local_m=dict(min=[-.004, .146, -.0016], max=[.004, .158, .0016]),
                handle_bounds_local_m=dict(min=[-.017, -.058, -.017], max=[.017, .058, .017]),
                visual_obj=asset.copy(), texture=asset.copy(), native_ply=asset.copy(),
                parts=[dict(**asset, role='blade'), dict(**asset, role='handle')],
                rack_geoms=[dict(pos_m=[0, .1, -.01], half_size_m=[.01, .01, .01])])


def sample(t, angle=0., **changes):
    row = dict(time_s=t, screwdriver_pos_m=[0., 0., .48], thumb_force_n=.5,
               finger_force_n=.5, support_force_n=0., tool_rotor_force_n=1.,
               tip_contact_force_n=.3, tip_axial_force_n=.3, robot_rotor_force_n=0.,
               rotor_angle_rad=-math.radians(angle), tip_clearance_m=0.,
               idle_angle_rad=0., brake_torque_nm=.003, max_contact_force_n=1.,
               max_penetration_m=.0001)
    row.update(changes)
    return row


def pickup(evaluator):
    for i in range(301):
        evaluator.update(sample(i*.002, tool_rotor_force_n=0., tip_contact_force_n=0.))


class ScannedScrewdriverTests(unittest.TestCase):
    def test_defaults_match_complete_physical_probe13(self):
        np.testing.assert_allclose(scanned.ROTOR, [.35,-.28,.36], rtol=0., atol=0.)
        self.assertEqual(scanned.FIXTURE_VERSION,'upright_open_cradle_matched_slot_v3_axial_side_extract_reclose01_rank1')
        expected = dict(WRIST2_AFTER_PICKUP=0., MAX_TURN_COMMAND_DEG=90., CW_TARGET_DEG=65.,
                        GRASP_AXIAL_OFFSET_M=.015, FINGER_J0_TARGET=1.8,
                        WITHDRAW_FINGER_J0_TARGET=2.1, EXTRACTED_FINGER_J0_TARGET=2.2,
                        THUMB_J4_TARGET=.9253804236340059)
        for name,value in expected.items():
            self.assertEqual(getattr(scanned,name),value,name)

    def test_extracted_reclosure_waits_for_clear_blade_and_keeps_arm_command(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'withdraw', 0
        reference.withdraw_j0_target, reference.extracted_j0_target = 2.1, 2.2
        reference.extracted_grip_done = False
        reference.turn_deg = 85.5
        reference.profile = {'tip_local_m':[0.,.158,0.]}
        reference.command = np.eye(4)
        reference.command[:3,3] = [0.,0.,.412]
        reference.withdraw_rotation = PICKUP_ROTATION.copy()
        before = reference.command.copy()
        position = np.array([0.,0.,.45])
        observation = dict(time_s=67., robot=dict(palm_position_m=[0.,0.,.4],palm_quat_wxyz=[1.,0.,0.,0.]),
                           tool=dict(position_m=position.tolist(),quat_wxyz=_quaternion(PICKUP_ROTATION).tolist(),
                                     tip_position_m=(position+PICKUP_ROTATION @ reference.profile['tip_local_m']).tolist()),
                           rotor=dict(position_m=ROTOR.tolist(),angle_rad=-math.radians(77.)),
                           contacts=dict(thumb_force_n=1.,finger_force_n=1.,tool_rotor_force_n=0.,tip_clearance_m=.011))
        action = reference.decide(observation)
        self.assertEqual(reference.phase,'withdraw_extract_settle')
        self.assertTrue(reference.extracted_grip_done)
        self.assertIsNone(action['palm_target_m'])
        self.assertEqual({t['value'] for t in action['targets']},{2.2})
        np.testing.assert_allclose(reference.command,before)
        angle=.025
        rotation=np.array([[math.cos(angle),-math.sin(angle),0.],[math.sin(angle),math.cos(angle),0.],[0.,0.,1.]]) @ PICKUP_ROTATION
        observation['tool']['quat_wxyz']=_quaternion(rotation).tolist()
        reference.decide(observation)
        self.assertEqual(reference.phase,'withdraw')
        np.testing.assert_allclose(reference.withdraw_rotation,rotation,atol=1e-12)

    def test_withdraw_grip_boost_keeps_arm_command_and_freezes_after_boost(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'turn', 0
        reference.cw_target_deg, reference.turn_deg = 65., 85.5
        reference.finger_j0_target, reference.withdraw_j0_target = 1.8, 2.
        reference.profile = {'tip_local_m':[0.,.158,0.]}
        reference.command = np.eye(4)
        reference.command[:3,3] = [0.,0.,.412]
        before = reference.command.copy()
        position = np.array([0.,0.,.45])
        observation = dict(time_s=64.9, robot=dict(palm_position_m=[0.,0.,.4],palm_quat_wxyz=[1.,0.,0.,0.]),
                           tool=dict(position_m=position.tolist(),quat_wxyz=_quaternion(PICKUP_ROTATION).tolist(),
                                     tip_position_m=(position+PICKUP_ROTATION @ reference.profile['tip_local_m']).tolist()),
                           rotor=dict(position_m=ROTOR.tolist(),angle_rad=-math.radians(65.08)),
                           contacts=dict(thumb_force_n=1.,finger_force_n=1.,tool_rotor_force_n=1.,tip_clearance_m=0.))
        action = reference.decide(observation)
        self.assertEqual(reference.phase,'withdraw_grip_settle')
        self.assertIsNone(action['palm_target_m'])
        self.assertEqual({t['value'] for t in action['targets']},{2.})
        np.testing.assert_allclose(reference.command,before)
        angle=.025
        rotation=np.array([[math.cos(angle),-math.sin(angle),0.],[math.sin(angle),math.cos(angle),0.],[0.,0.,1.]]) @ PICKUP_ROTATION
        observation['tool']['quat_wxyz']=_quaternion(rotation).tolist()
        observation['tool']['tip_position_m']=(position+rotation @ reference.profile['tip_local_m']).tolist()
        reference.decide(observation)
        self.assertEqual(reference.phase,'withdraw')
        np.testing.assert_allclose(reference.withdraw_rotation,rotation,atol=1e-12)
        self.assertGreater(reference.command[2,3],.412)

    def test_turn_to_withdraw_preserves_gravity_bias_and_actual_tool_rotation(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'turn', 0
        reference.cw_target_deg = 65.
        reference.turn_deg = 85.5
        reference.finger_j0_target = reference.withdraw_j0_target = 1.8
        reference.profile = {'tip_local_m': [0., .158, 0.]}
        reference.command = np.eye(4)
        reference.command[:3,3] = [0., 0., .412]
        tool_position = np.array([0., 0., .45])
        tip = tool_position+PICKUP_ROTATION @ reference.profile['tip_local_m']
        observation = dict(time_s=64.9,
                           robot=dict(palm_position_m=[0., 0., .4], palm_quat_wxyz=[1.,0.,0.,0.]),
                           tool=dict(position_m=tool_position.tolist(), quat_wxyz=_quaternion(PICKUP_ROTATION).tolist(),
                                     tip_position_m=tip.tolist()),
                           rotor=dict(position_m=[0.,0.,float(ROTOR[2])], angle_rad=-math.radians(65.08)),
                           contacts=dict(thumb_force_n=1.,finger_force_n=1.,tool_rotor_force_n=1.,tip_clearance_m=0.))
        action = reference.decide(observation)
        self.assertEqual(reference.phase, 'withdraw')
        self.assertAlmostEqual(action['palm_target_m'][2], .415)
        np.testing.assert_allclose(action['palm_quat_wxyz'], [1.,0.,0.,0.], atol=1e-12)
        np.testing.assert_allclose(reference.withdraw_rotation, PICKUP_ROTATION, atol=1e-12)

    def test_thumb_flexion_variant_changes_only_legal_original_targets(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'close', 0
        reference.finger_j0_target = 1.8
        reference.thumb_j4_target = 1.10
        action = reference.decide(dict(time_s=1., robot={}, tool={}, contacts={}, rotor=dict(position_m=ROTOR.tolist())))
        targets = {v['actuator']:v['value'] for v in action['targets']}
        self.assertEqual(targets['rh_A_THJ4'], 1.10)
        self.assertTrue(0. <= targets['rh_A_THJ4'] <= 1.22173)
        self.assertEqual(targets['rh_A_THJ5'], .9763313232421871)
        for finger in ('FF','MF','RF','LF'):
            self.assertEqual(targets[f'rh_A_{finger}J0'], 1.8)
            self.assertEqual(targets[f'rh_A_{finger}J3'], .8)
        self.assertIsNone(action['palm_target_m'])

    def test_center_handle_grasp_raises_palm_forty_mm_without_reorienting(self):
        observation = dict(time_s=1., robot={}, contacts={}, rotor=dict(position_m=ROTOR.tolist()),
                           tool=dict(position_m=PICKUP.tolist(), quat_wxyz=_quaternion(PICKUP_ROTATION).tolist()))
        actions = []
        for offset in (.04, 0.):
            reference = object.__new__(ScannedScrewdriverReference)
            reference.phase, reference.steps = 'approach', 0
            reference.grasp_axial_rotation_deg = -90.
            reference.grasp_axial_offset_m = offset
            reference.pregrasp_distance_m = .03
            actions.append(reference.decide(observation))
        np.testing.assert_allclose(np.asarray(actions[1]['palm_target_m'])-actions[0]['palm_target_m'], [0., 0., .04], atol=1e-12)
        np.testing.assert_allclose(actions[0]['palm_quat_wxyz'], actions[1]['palm_quat_wxyz'])

    def test_capped_turn_has_ten_bounded_settling_updates_without_extra_rotation(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'turn', 0
        reference.turn_deg = reference.max_turn_command_deg = 90.
        reference.cw_target_deg = 80.
        reference.turn_settle_steps = 0
        reference.goal_tip = ROTOR+np.array([0., 0., -.0004])
        reference._pose = lambda obs, tip, angle, duration, stage: dict(angle=angle, duration_s=duration)
        observation = dict(time_s=12., robot={}, tool=dict(tip_position_m=reference.goal_tip.tolist()),
                           rotor=dict(position_m=ROTOR.tolist(), angle_rad=-math.radians(75.)),
                           contacts=dict(thumb_force_n=1., finger_force_n=1., tip_axial_force_n=.4))
        for i in range(10):
            action = reference.decide(observation)
            self.assertEqual(action, {'angle': -180., 'duration_s': .3})
            self.assertEqual(reference.turn_deg, 90.)
            self.assertEqual(reference.turn_settle_steps, i+1)
        with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
            reference.decide(observation)

    def test_postpickup_wrist_transition_uses_current_hold_and_small_steps(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.phase, reference.steps = 'wrist_reconfigure', 0
        reference.wrist2_target = -.25
        reference.reconfigure_initialized = False
        reference.reconfigure_updates = reference.palm_iterations = 0
        reference.palm_target = np.eye(4)
        reference.palm_target[:3, 3] = [.5, -.13, .36]  # stale rack grasp
        reference.palm_command = np.eye(4)
        reference.palm_command[:3, 3] = [.4, -.1, .462]
        observation = dict(time_s=12., tool={}, rotor=dict(position_m=ROTOR.tolist()),
                           contacts=dict(thumb_force_n=1., finger_force_n=1.),
                           robot=dict(palm_position_m=[.4, -.1, .45], palm_quat_wxyz=[1., 0., 0., 0.],
                                      actuators={'rh_A_WRJ2': {'commanded': 0.}}))
        action = reference.decide(observation)
        np.testing.assert_allclose(reference.palm_target[:3, 3], [.4, -.1, .45])
        np.testing.assert_allclose(action['palm_target_m'], [.4, -.1, .462])
        self.assertEqual(action['targets'], [{'actuator': 'rh_A_WRJ2', 'value': -.025}])
        observation['robot']['actuators']['rh_A_WRJ2']['commanded'] = -.025
        action = reference.decide(observation)
        self.assertEqual(action['targets'], [{'actuator': 'rh_A_WRJ2', 'value': -.05}])

    def test_transit_retains_measured_twelve_mm_gravity_compensation(self):
        reference = object.__new__(ScannedScrewdriverReference)
        reference.profile = {'tip_local_m': [0., .158, 0.]}
        reference.command = np.eye(4)
        reference.command[:3, 3] = [0., 0., .412]
        tool_position = np.array([0., 0., .45])
        tip = tool_position+PICKUP_ROTATION @ reference.profile['tip_local_m']
        observation = dict(robot=dict(palm_position_m=[0., 0., .4], palm_quat_wxyz=[1., 0., 0., 0.]),
                           tool=dict(position_m=tool_position.tolist(), quat_wxyz=_quaternion(PICKUP_ROTATION).tolist(),
                                     tip_position_m=tip.tolist()))
        action = reference._pose(observation, tip, -90, .3, 'scan_transit')
        self.assertAlmostEqual(action['palm_target_m'][2], .412)
        self.assertIn('native YCB044', action['memory'])

    def test_ordered_loaded_motion_and_terminal_hold(self):
        evaluator = ScannedScrewdriverEvaluator(.4)
        pickup(evaluator)
        for i in range(1, 602):
            evaluator.update(sample(.6+i*.002, i*.11))
        for i in range(1, 602):
            evaluator.update(sample(1.802+i*.002, 66.11, tool_rotor_force_n=0.,
                                    tip_contact_force_n=0., tip_clearance_m=.03))
        result = evaluator.summary()
        self.assertEqual(result['task_id'], TASK_ID)
        self.assertEqual(result['protocol_version'], 1)
        self.assertFalse(result['physically_calibrated'])
        self.assertTrue(result['success'], result)

    def test_pre_pickup_turn_does_not_get_late_pickup_credit(self):
        evaluator = ScannedScrewdriverEvaluator(.4)
        for i in range(601):
            evaluator.update(sample(i*.002, i*.11))
        for i in range(1, 901):
            evaluator.update(sample(1.2+i*.002, 66., tool_rotor_force_n=0.,
                                    tip_contact_force_n=0., tip_clearance_m=.03))
        result = evaluator.summary()
        self.assertTrue(result['strict_gates']['pickup_before_loaded_turn'])
        self.assertFalse(result['success'])
        self.assertEqual(result['strict_metrics']['loaded_signed_net_deg'], 0.)

    def test_air_angle_and_missing_samples_are_rejected(self):
        evaluator = ScannedScrewdriverEvaluator(.4)
        pickup(evaluator)
        evaluator.update(sample(.602, 0.))
        evaluator.update(sample(.604, 65., tip_contact_force_n=0.))
        evaluator.update(sample(.608, 65.))
        self.assertFalse(evaluator.summary()['success'])
        self.assertFalse(evaluator.summary()['strict_gates']['complete_500hz_stream'])
        self.assertEqual(evaluator.strict_net, 0.)

    def test_blade_requires_both_mesh_role_and_native_region(self):
        profile = synthetic_profile()
        tip = np.asarray(profile['tip_local_m'])
        blade_index = next(i for i, p in enumerate(profile['parts']) if p['role'] == 'blade')
        handle_index = next(i for i, p in enumerate(profile['parts']) if p['role'] == 'handle')
        blade = f'scan_part_{blade_index:03d}'
        self.assertTrue(blade_contact(profile, blade, tip, [0, 0, 0], np.eye(3)))
        self.assertFalse(blade_contact(profile, f'scan_part_{handle_index:03d}', tip, [0, 0, 0], np.eye(3)))
        self.assertFalse(blade_contact(profile, blade, [0, .1, 0], [0, 0, 0], np.eye(3)))

    def test_versioned_fixture_perturbs_scan_and_rack_without_rescaling(self):
        profile = synthetic_profile()
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp)/'placeholder.obj'
            asset.write_bytes(b'unit-test-asset-bytes')
            for item in [profile['visual_obj'], profile['texture'], profile['native_ply'], *profile['parts']]:
                item['path'] = asset.name
                item['sha256'] = hashlib.sha256(asset.read_bytes()).hexdigest()
            path = Path(tmp)/'profile.json'
            path.write_text(json.dumps(profile))
            verified = load_profile(path)
            nominal, _ = scan_scene_xml(verified)
            shifted, _ = scan_scene_xml(verified, {'dx_m': .004, 'dy_m': -.003, 'yaw_deg': 3.})
        a, b = ET.fromstring(nominal), ET.fromstring(shifted)
        self.assertEqual(a.get('model'), TASK_ID)
        for name in ('screwdriver', 'screwdriver_rack'):
            first = np.fromstring(a.find(f"./worldbody/body[@name='{name}']").get('pos'), sep=' ')
            second = np.fromstring(b.find(f"./worldbody/body[@name='{name}']").get('pos'), sep=' ')
            np.testing.assert_allclose(first, PICKUP)
            np.testing.assert_allclose(second-first, [.004, -.003, 0.])
        np.testing.assert_allclose(np.fromstring(a.find("./worldbody/body[@name='rotor']").get('pos'), sep=' '), ROTOR)
        self.assertFalse(a.findall(".//mesh[@name='ycb044_visual'][@scale]"))
        self.assertGreater(SLOT_GAP_M, .00327)
        self.assertEqual(a.find("./worldbody/body[@name='screwdriver']/freejoint").get('name'), 'screwdriver_free')
        self.assertFalse(a.findall('.//weld'))
        cradles = a.findall("./worldbody/body[@name='screwdriver_rack']/geom")
        self.assertEqual(sum(g.get('name').startswith('scan_rack_collar_') for g in cradles), 6)
        self.assertFalse(any(g.get('name').endswith('_0_-1') for g in cradles))


if __name__ == '__main__':
    unittest.main()


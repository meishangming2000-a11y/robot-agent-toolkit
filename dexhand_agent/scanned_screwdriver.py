"""Native YCB044 scan, new upright rack and matched passive slotted fixture.

Engineering feedback demonstration, not a learned or online agent policy.
The scanned tool is never attached, rescaled, teleported or externally forced.
The old horizontal-rack failures and their frozen evaluator remain unchanged.
"""

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from dexhand_agent import scene
from dexhand_agent.runtime import HandRuntime, _quaternion
from dexhand_agent.screwdriver import ROTOR, ScrewdriverRuntime, screwdriver_scene_xml, _numbers
from dexhand_agent.screwdriver_reference import ScrewdriverReference, _action as _legacy_action, _rot_z, _transform
from .screwdriver_evaluate import ScrewdriverEvaluator
import os
from functools import lru_cache


TASK_ID = 'scanned_screwdriver_v1'
FIXTURE_VERSION = 'upright_open_cradle_matched_slot_v3_axial_side_extract_reclose01_rank1'
ROTOR = np.array([.35, -.28, .36])
PICKUP = np.array([.50, -.13, .400])
SLOT_GAP_M = .0038
SLOT_DEPTH_M = .009
WRIST2_AFTER_PICKUP = 0.
MAX_TURN_COMMAND_DEG = 90.
CW_TARGET_DEG = 65.
GRASP_AXIAL_OFFSET_M = .015
FINGER_J0_TARGET = 1.8
WITHDRAW_FINGER_J0_TARGET = 2.1
EXTRACTED_FINGER_J0_TARGET = 2.2
THUMB_J4_TARGET = .9253804236340059
PICKUP_ROTATION = _rot_z(-math.pi/2) @ np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
PROFILE_SCHEMA = 'YCB044_SCREWDRIVER_PROFILE_V1'
SOURCE_URL = 'https://ycb-benchmarks.s3.amazonaws.com/data/google/044_flat_screwdriver_google_16k.tgz'
CLOSURE_ACTUATORS = {f'rh_A_{finger}J{joint}' for finger in ('FF', 'MF', 'RF', 'LF') for joint in (0, 3)} | {
    f'rh_A_THJ{joint}' for joint in range(1, 6)}


def _action(stage, duration_s, **kwargs):
    action = _legacy_action(stage, duration_s, **kwargs)
    action['memory'] = f'Engineering feedback (native YCB044, {FIXTURE_VERSION}): {stage}'
    return action


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain {size} finite numbers')
    return result


@lru_cache(maxsize=512)
def _asset_bytes(path, modified_ns, size, sha256):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f'Asset hash mismatch: {path}')
    return content


def _read_asset(item):
    path = Path(item['path'])
    stat = path.stat()
    return _asset_bytes(str(path.resolve()), stat.st_mtime_ns, stat.st_size, item['sha256'])


def default_profile_path():
    root = os.environ.get('ROBOT_AGENT_SCAN_ASSET_ROOT')
    if not root:
        raise ValueError('Set ROBOT_AGENT_SCAN_ASSET_ROOT or supply profile_path')
    return Path(root)/'screwdriver'/'profile.json'


def load_profile(path):
    """Read explicit measured geometry/assumptions and verify every asset hash."""
    path = Path(path).resolve()
    profile = json.loads(path.read_text(encoding='utf8'))
    if profile['schema'] != PROFILE_SCHEMA or profile['source']['asset_id'] != '044_flat_screwdriver':
        raise ValueError('A YCB044 profile is required')
    source = profile['source']
    if source['url'] != SOURCE_URL or len(source['archive_sha256']) != 64:
        raise ValueError('Pin the official archive URL and SHA256')
    int(source['archive_sha256'], 16)
    if profile['mass_kg'] != .0984 or profile['physically_calibrated'] is not False:
        raise ValueError('Use published 0.0984 kg with physically_calibrated=false')
    for key in ('com_inertia_basis', 'friction_basis'):
        if not isinstance(profile['assumptions'][key], str) or not profile['assumptions'][key].strip():
            raise ValueError(f'Declare {key}')
    frame = profile['native_to_tool']
    rotation = np.asarray(frame['rotation'], dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-9, rtol=0)):
        raise ValueError('native_to_tool.rotation must be a proper rigid rotation, without scale')
    _vector(frame['origin_m'], 3, 'native origin')
    for key in ('tip_local_m', 'com_local_m', 'pickup_position_m', 'friction'):
        value = _vector(profile[key], 3, key)
        if key == 'friction' and np.any(value < 0):
            raise ValueError('Friction coefficients must be nonnegative')
    if not math.isfinite(profile['pickup_yaw_deg']):
        raise ValueError('Declare finite pickup_yaw_deg')
    for role in ('blade', 'handle'):
        bounds = profile[role+'_bounds_local_m']
        low, high = (_vector(bounds[k], 3, role+' bounds') for k in ('min', 'max'))
        if np.any(high <= low):
            raise ValueError(f'{role} bounds must have positive extents')
    xx, yy, zz, xy, xz, yz = _vector(profile['fullinertia_kg_m2'], 6, 'fullinertia')
    moments = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if moments[0] <= 0 or moments[2] > moments[0]+moments[1]+1e-12:
        raise ValueError('Estimated inertia must be a physically valid positive tensor')
    if not profile['parts'] or not any(p['role'] == 'blade' for p in profile['parts']):
        raise ValueError('Declare collision parts and specific blade parts')
    for part in profile['parts']:
        if part['role'] not in ('blade', 'shaft', 'handle'):
            raise ValueError('Collision part role must be blade, shaft or handle')
    for item in [profile['visual_obj'], profile['texture'], profile['native_ply'], *profile['parts']]:
        asset_path = (path.parent / item['path']).resolve()
        item['path'] = str(asset_path)
        _read_asset(item)
    if not profile['rack_geoms']:
        raise ValueError('Explicit passive rack support geometry is required')
    for rack in profile['rack_geoms']:
        _vector(rack['pos_m'], 3, 'rack position')
        if np.any(_vector(rack['half_size_m'], 3, 'rack half size') <= 0):
            raise ValueError('Rack half sizes must be positive')
    calibration = profile.get('reference', {})
    if set(calibration) - {'grasp_offset_m', 'closure_targets'}:
        raise ValueError('Only grasp offset and hand closure overrides are supported')
    if 'grasp_offset_m' in calibration:
        _vector(calibration['grasp_offset_m'], 3, 'reference grasp offset')
    for name, value in calibration.get('closure_targets', {}).items():
        if name not in CLOSURE_ACTUATORS or not math.isfinite(value):
            raise ValueError('Closure overrides must be finite targets used by the inherited close action')
    profile['_profile_path'] = str(path)
    profile['_profile_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return profile


def blade_contact(profile, geom_name, point_world_m, tool_position_m, tool_rotation):
    """Actual blade-part contact AND finite blade region; no shaft credit."""
    blade_geoms = {f'scan_part_{i:03d}' for i, part in enumerate(profile['parts']) if part['role'] == 'blade'}
    point = _vector(point_world_m, 3, 'contact point')
    position = _vector(tool_position_m, 3, 'tool position')
    rotation = np.asarray(tool_rotation, dtype=float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError('Contact transform must be finite 3x3')
    local = rotation.T @ (point-position)
    bounds = profile['blade_bounds_local_m']
    return bool(geom_name in blade_geoms and np.all(local >= bounds['min']) and np.all(local <= bounds['max']))


def scan_scene_xml(profile, perturbation=None):
    """Return scene XML and VFS bytes, without compiling or advancing physics.

    p_tool = R @ (p_native-origin); no vertex edits, mesh scale or shape repair.
    Seed alone does not perturb a scene. Callers preregister explicit transforms.
    """
    delta = dict(perturbation or {})
    if set(delta) - {'dx_m', 'dy_m', 'yaw_deg'} or not all(math.isfinite(v) for v in delta.values()):
        raise ValueError('Unknown or nonfinite tool/rack perturbation')
    root = ET.fromstring(screwdriver_scene_xml())
    root.set('model', TASK_ID)
    world, asset = root.find('worldbody'), root.find('asset')
    camera = world.find("camera[@name='front']")
    camera.attrib.pop('xyaxes')
    camera.attrib.update(pos='.85 -.85 .88',
        quat='0.8266739847213278 0.486383035511359 0.14346712613823762 0.24384185339960207',
        fovy='35', mode='fixed')
    position = PICKUP + [delta.get('dx_m', 0), delta.get('dy_m', 0), 0]
    rotation = _rot_z(math.radians(delta.get('yaw_deg', 0))) @ PICKUP_ROTATION
    quat = _quaternion(rotation)
    tool, rack = (world.find(f"body[@name='{name}']") for name in ('screwdriver', 'screwdriver_rack'))
    for body in (tool, rack):
        body.set('pos', _numbers(position))
        body.set('quat', _numbers(quat))
        for child in list(body):
            body.remove(child)
    ET.SubElement(tool, 'freejoint', name='screwdriver_free')
    ET.SubElement(tool, 'inertial', mass='.0984', pos=_numbers(profile['com_local_m']),
                  fullinertia=_numbers(profile['fullinertia_kg_m2']))
    rotation = np.asarray(profile['native_to_tool']['rotation'])
    mesh_pose = dict(pos=_numbers(-rotation @ profile['native_to_tool']['origin_m']),
                     quat=_numbers(_quaternion(rotation)))
    common = dict(friction=_numbers(profile['friction']), solref='.005 1', solimp='.95 .99 .0001')
    vfs = {}
    for i, part in enumerate(profile['parts']):
        name = f'scan_part_{i:03d}'
        filename = name + Path(part['path']).suffix
        vfs[filename] = _read_asset(part)
        ET.SubElement(asset, 'mesh', name=name, file=filename)
        ET.SubElement(tool, 'geom', name=name, type='mesh', mesh=name, group='3', **mesh_pose, **common)
    visual_name = 'ycb044_visual'+Path(profile['visual_obj']['path']).suffix
    texture_name = 'ycb044_texture'+Path(profile['texture']['path']).suffix
    vfs[visual_name] = _read_asset(profile['visual_obj'])
    vfs[texture_name] = _read_asset(profile['texture'])
    ET.SubElement(asset, 'texture', name='ycb044_texture', type='2d', file=texture_name)
    ET.SubElement(asset, 'material', name='ycb044_material', texture='ycb044_texture')
    ET.SubElement(asset, 'mesh', name='ycb044_visual', file=visual_name)
    ET.SubElement(tool, 'geom', name='scan_visual', type='mesh', mesh='ycb044_visual', material='ycb044_material',
                  mass='0', contype='0', conaffinity='0', group='1', **mesh_pose)
    ET.SubElement(tool, 'site', name='screwdriver_tip', pos=_numbers(profile['tip_local_m']), size='.002')
    # New explicitly versioned passive rack. Tip rests on a pad; two shaft
    # cradles have 10 mm channels open toward world +Y. There is no latch or equality.
    ET.SubElement(rack, 'geom', name='scan_rack_tip_pad', type='box',
                  pos='0 .161 0', size='.009 .002 .006', rgba='.22 .60 .60 1', **common)
    for y in (.105, .125):
        for axis in (0, 2):
            for sign in (-1, 1):
                if axis == 0 and sign == -1:
                    continue  # Open toward nominal world +Y; the blade never passes through a shaft ring.
                p, half = [0., y, 0.], [.009, .002, .009]
                p[axis] = sign*.007
                half[axis] = .002
                ET.SubElement(rack, 'geom', name=f'scan_rack_collar_{y}_{axis}_{sign}',
                              type='box', pos=_numbers(p), size=_numbers(half), rgba='.22 .60 .60 1', **common)
    # The scan stays native scale. Only the new fixture is matched to its blade.
    for prefix, center in [('rotor', ROTOR), ('idle', [.8, .28, .40]), ('calibration', [.8, -.28, .40])]:
        rotor = world.find(f"body[@name='{prefix}']")
        rotor.set('pos', _numbers(center))
        for sign in (-1, 1):
            wall = rotor.find(f"geom[@name='{prefix}_wall_{sign}']")
            wall.set('pos', _numbers([0, sign*(SLOT_GAP_M/2+.0039), SLOT_DEPTH_M/2]))
            wall.set('size', _numbers([.010, .0039, SLOT_DEPTH_M/2]))
    fixture = world.find("geom[@name='rotor_fixture']")
    fixture.set('pos', _numbers([ROTOR[0], ROTOR[1], (.14+ROTOR[2]-.004)/2]))
    fixture.set('size', _numbers([.024, (ROTOR[2]-.004-.14)/2]))
    for folder in ('franka_emika_panda', 'shadow_hand'):
        for path in (scene.ROOT/'assets'/'vendor'/folder/'assets').iterdir():
            vfs[f'{folder}_{path.name}'] = path.read_bytes()
    return ET.tostring(root, encoding='unicode'), vfs


def make_scan_model(profile, perturbation=None):
    xml, vfs = scan_scene_xml(profile, perturbation)
    model = mujoco.MjModel.from_xml_string(xml, assets=vfs)
    data = mujoco.MjData(model)
    for i, value in enumerate(scene.PANDA_HOME, 1):
        data.qpos[model.joint(f'joint{i}').qposadr[0]] = value
    data.qvel[model.joint('calibration_hinge').dofadr[0]] = 5.
    mujoco.mj_forward(model, data)
    data.ctrl[:] = data.actuator_length
    return model, data


class ScannedScrewdriverRuntime(ScrewdriverRuntime):
    def __init__(self, seed=0, perturbation=None, profile_path=None):
        self.profile = load_profile(profile_path or default_profile_path())
        self.perturbation = dict(perturbation or {})
        self.brake_measurements = []
        HandRuntime.__init__(self, seed, model_factory=lambda _: make_scan_model(self.profile, self.perturbation),
                             tool_body='screwdriver')
        self.initial_rotor_angle_rad = float(self.data.joint('rotor_hinge').qpos[0])
        self.actual_initial_tool_pose = dict(position_m=self.data.body('screwdriver').xpos.tolist(),
                                             quat_wxyz=self.data.body('screwdriver').xquat.tolist())
        self.asset_provenance = dict(
            task_id=TASK_ID, fixture_version=FIXTURE_VERSION, physically_calibrated=False,
            simulator_mujoco_version=mujoco.__version__, simulator_option_disableflags=int(self.model.opt.disableflags),
            source=self.profile['source'].copy(), profile_sha256=self.profile['_profile_sha256'],
            shape='Native rigid-scale YCB044 visual and 130 original convex decomposition parts; no vertex edits',
            mass_kg=self.profile['mass_kg'], com_local_m=self.profile['com_local_m'],
            fullinertia_kg_m2=self.profile['fullinertia_kg_m2'], friction=self.profile['friction'],
            assumptions=self.profile['assumptions'].copy(),
            fixture=dict(start='upright tip-down passive rack', pickup_origin_m=PICKUP.tolist(),
                         slot_gap_m=SLOT_GAP_M, slot_wall_height_m=SLOT_DEPTH_M, rotor_floor_m=ROTOR.tolist(),
                         shaft_cradle_channel_m=.010, cradle_exit='nominal world +Y', rotor_mass_kg=.075, brake_torque_nm=.003,
                         basis='Explicit engineered fixture assumptions, not measured hardware'),
            requested_perturbation=self.perturbation.copy(), actual_initial_tool_pose=self.actual_initial_tool_pose)


    def physical_sample(self):
        model, data = self.model, self.data
        tool, rotor = model.body('screwdriver').id, model.body('rotor').id
        position = data.body('screwdriver').xpos
        rotation = data.body('screwdriver').xmat.reshape(3, 3)
        thumb = fingers = support = tool_rotor = tip_contact = axial = robot_rotor = maximum = penetration = 0.
        tip_contacts, maximum_pair = [], []
        for cid, contact in enumerate(data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, cid, force)
            normal, magnitude = float(force[0]), float(np.linalg.norm(force[:3]))
            penetration = max(penetration, -float(contact.dist))
            if normal > maximum:
                maximum = normal
                maximum_pair = [model.body(model.geom_bodyid[int(g)]).name for g in (contact.geom1, contact.geom2)]
            if normal <= .0001:
                continue
            geoms = [int(contact.geom1), int(contact.geom2)]
            bodies = [int(model.geom_bodyid[g]) for g in geoms]
            names = [model.body(b).name for b in bodies]
            if tool in bodies:
                other = 1-bodies.index(tool)
                if names[other].startswith('rh_th'):
                    thumb += magnitude
                elif names[other].startswith(('rh_ff', 'rh_mf', 'rh_rf', 'rh_lf')):
                    fingers += magnitude
                elif bodies[other] == 0 or names[other] == 'screwdriver_rack':
                    support += magnitude
                if bodies[other] == rotor:
                    tool_rotor += magnitude
                    geom_name = model.geom(geoms[1-other]).name
                    if blade_contact(self.profile, geom_name, contact.pos, position, rotation):
                        world_force = contact.frame.reshape(3, 3).T @ force[:3]
                        if other == 0:
                            world_force *= -1
                        axial += float(world_force[2])
                        tip_contact += normal
                        tip_contacts.append({'tool_geom': geom_name, 'tool_local_m': (rotation.T @ (contact.pos-position)).tolist(),
                                             'normal_n': normal})
            if rotor in bodies and any(n.startswith(('rh_', 'link')) for n in names):
                robot_rotor += magnitude
        tip = data.site('screwdriver_tip').xpos
        return dict(time_s=float(data.time), screwdriver_pos_m=position.tolist(),
                    screwdriver_quat_wxyz=data.body('screwdriver').xquat.tolist(), tip_world_m=tip.tolist(),
                    thumb_force_n=thumb, finger_force_n=fingers, support_force_n=support,
                    tool_rotor_force_n=tool_rotor, tip_contact_force_n=tip_contact,
                    tip_axial_force_n=-axial, tip_contacts=tip_contacts, robot_rotor_force_n=robot_rotor,
                    rotor_angle_rad=float(data.joint('rotor_hinge').qpos[0]),
                    rotor_velocity_rad_s=float(data.joint('rotor_hinge').qvel[0]),
                    tip_clearance_m=float(tip[2]-ROTOR[2]), idle_angle_rad=float(data.joint('idle_hinge').qpos[0]),
                    brake_torque_nm=float(np.median(self.brake_measurements)) if self.brake_measurements else None,
                    max_contact_force_n=maximum, max_contact_force_bodies=maximum_pair, max_penetration_m=penetration,
                    xfrc_applied_max=float(np.max(np.abs(data.xfrc_applied))),
                    qfrc_applied_max=float(np.max(np.abs(data.qfrc_applied))))

    def observe(self):
        observation = super().observe()
        observation['tool']['name'] = TASK_ID
        observation['task_id'] = TASK_ID
        observation['physically_calibrated'] = False
        observation['profile_sha256'] = self.profile['_profile_sha256']
        observation['rotor']['position_m'] = ROTOR.tolist()
        observation['fixture_version'] = FIXTURE_VERSION
        observation['perturbation'] = self.perturbation.copy()
        observation['actual_initial_tool_pose'] = self.actual_initial_tool_pose
        return observation




class ScannedScrewdriverEvaluator(ScrewdriverEvaluator):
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
        result.update(task_id=TASK_ID, protocol_version=1, fixture_version=FIXTURE_VERSION,
            physically_calibrated=False, strict_gates=gates,
            strict_metrics=dict(loaded_peak_deg=self.strict_peak, loaded_signed_net_deg=self.strict_net,
                                terminal_hold_span_s=self.terminal_span),
            success=bool(result['success'] and all(gates.values())))
        return result


class ScannedScrewdriverReference(ScrewdriverReference):
    """Geometry-aware upright pickup and force-limited loaded turning."""
    def __init__(self, profile_path=None):
        super().__init__()
        self.profile = load_profile(profile_path or default_profile_path())
        self.phase = 'approach'
        self.steps = 0
        self.turn_deg = 0.
        self.turn_settle_steps = 0
        self.withdraw_rotation = None
        self.goal_tip = None
        self.command = None
        self.grasp_axial_rotation_deg = -90.
        self.grasp_axial_offset_m = GRASP_AXIAL_OFFSET_M
        self.finger_j0_target = FINGER_J0_TARGET
        self.withdraw_j0_target = WITHDRAW_FINGER_J0_TARGET
        self.extracted_j0_target = EXTRACTED_FINGER_J0_TARGET
        self.extracted_grip_done = False
        self.thumb_j4_target = THUMB_J4_TARGET
        self.pregrasp_distance_m = .030
        self.palm_target = self.palm_command = None
        self.palm_iterations = 0
        self.wrist2_target = WRIST2_AFTER_PICKUP
        self.max_turn_command_deg = MAX_TURN_COMMAND_DEG
        self.cw_target_deg = CW_TARGET_DEG
        self.reconfigure_updates = 0
        self.reconfigure_initialized = False
        self.hold_start = None
        self.identity = dict(name='native_scan_upright_engineering_feedback_v1', task_id=TASK_ID,
                             controller_origin='engineering_reference', fixture_version=FIXTURE_VERSION,
                             profile_sha256=self.profile['_profile_sha256'], physically_calibrated=False,
                             grasp_axial_rotation_deg=self.grasp_axial_rotation_deg, pregrasp_distance_m=self.pregrasp_distance_m,
                             wrist2_after_pickup_rad=self.wrist2_target, max_turn_command_deg=self.max_turn_command_deg,
                             grasp_axial_offset_m=self.grasp_axial_offset_m, finger_j0_target=self.finger_j0_target,
                             thumb_j4_target=self.thumb_j4_target, actual_cw_target_deg=self.cw_target_deg,
                             withdraw_finger_j0_target=self.withdraw_j0_target,
                             extracted_finger_j0_target=self.extracted_j0_target)

    def _pose(self, observation, tip, angle_deg, duration, stage):
        robot, tool = observation['robot'], observation['tool']
        palm = _transform(robot['palm_position_m'], robot['palm_quat_wxyz'])
        measured = _transform(tool['position_m'], tool['quat_wxyz'])
        held = np.linalg.inv(palm) @ measured
        error = np.asarray(tip)-np.asarray(tool['tip_position_m'])
        maximum = .00025 if stage == 'scan_press' else .0007 if stage.startswith('scan_turn') else .003
        norm = np.linalg.norm(error)
        if norm > maximum:
            error *= maximum/norm
        desired = (self.withdraw_rotation if stage == 'scan_withdraw' else
                   _rot_z(math.radians(angle_deg+90.)) @ PICKUP_ROTATION)
        target = measured.copy()
        target[:3, :3] = self._limited_rotation(desired @ measured[:3, :3].T, math.radians(1.5)) @ measured[:3, :3]
        target[:3, 3] = np.asarray(tool['tip_position_m'])+error-target[:3, :3] @ self.profile['tip_local_m']
        goal = target @ np.linalg.inv(held)
        if self.command is not None:
            bias = self.command[:3, 3]-palm[:3, 3]
            if np.linalg.norm(bias) > .025:
                bias *= .025/np.linalg.norm(bias)
            goal[:3, 3] += bias
            correction = self._limited_rotation(self.command[:3, :3] @ palm[:3, :3].T, math.radians(12))
            goal[:3, :3] = correction @ goal[:3, :3]
        self.command = goal.copy()
        return _action(stage, duration, palm_target_m=goal[:3, 3].tolist(),
                       palm_quat_wxyz=_quaternion(goal[:3, :3]).tolist())

    def _grasp_feedback(self, observation, stage):
        measured = _transform(observation['robot']['palm_position_m'], observation['robot']['palm_quat_wxyz'])
        error = self.palm_target[:3, 3]-measured[:3, 3]
        rotation_error = self.palm_target[:3, :3] @ measured[:3, :3].T
        quat = _quaternion(rotation_error)
        if quat[0] < 0:
            quat *= -1
        velocity = np.zeros(3)
        mujoco.mju_quat2Vel(velocity, quat, 1.)
        if np.linalg.norm(error) < .001 and np.linalg.norm(velocity) < math.radians(1):
            return None
        if self.palm_iterations >= 12:
            raise RuntimeError('Actual palm grasp alignment did not converge')
        self.palm_iterations += 1
        norm = np.linalg.norm(error)
        self.palm_command[:3, 3] += error*min(1., .012/max(norm, 1e-12))
        self.palm_command[:3, :3] = self._limited_rotation(rotation_error, math.radians(3)) @ self.palm_command[:3, :3]
        return _action(stage, .4, palm_target_m=self.palm_command[:3, 3].tolist(),
                       palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist())

    def decide(self, observation):
        robot, tool, contact = observation['robot'], observation['tool'], observation['contacts']
        center = np.asarray(observation['rotor']['position_m'])
        self.steps += 1
        if observation['time_s'] > 120 or self.steps > 360:
            raise RuntimeError('Scanned screwdriver bounded demonstration budget exhausted')
        if self.phase == 'approach':
            rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3]
            angle = math.radians(self.grasp_axial_rotation_deg)
            c, s = math.cos(angle), math.sin(angle)
            rotation = rotation @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            # Same documented grasp frame as the historical cylinder grasp,
            # rigidly transformed into the new upright fixture orientation.
            self.grasp = np.asarray(tool['position_m']) + rotation @ [-.050, self.grasp_axial_offset_m, .070]
            relative = np.diag([-1., 1., -1.]) @ _rot_z(-math.pi/2)
            self.grasp_rotation = rotation @ relative.T
            yaw = math.radians(observation.get('perturbation', {}).get('yaw_deg', 0.))
            self.exit_direction = np.array([-math.sin(yaw), math.cos(yaw), 0.])
            self.pregrasp = self.grasp+rotation @ [0, 0, self.pregrasp_distance_m]
            self.palm_target = np.eye(4)
            self.palm_target[:3, :3] = self.grasp_rotation
            self.palm_target[:3, 3] = self.pregrasp
            self.palm_command = self.palm_target.copy()
            self.phase = 'approach_correct'
            return _action('scan_side_approach', 2.5, palm_target_m=self.pregrasp.tolist(),
                           palm_quat_wxyz=_quaternion(self.grasp_rotation).tolist(), targets={'rh_A_WRJ1': .2})
        if self.phase == 'approach_correct':
            correction = self._grasp_feedback(observation, 'scan_pregrasp_correct')
            if correction is not None:
                return correction
            self.phase = 'descend'
        if self.phase == 'descend':
            self.phase = 'grasp_correct'
            self.palm_target[:3, 3] = self.grasp
            self.palm_command[:3, 3] += self.grasp-self.pregrasp
            self.palm_iterations = 0
            return _action('scan_side_grasp', 1.2, palm_target_m=self.palm_command[:3, 3].tolist(),
                           palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist())
        if self.phase == 'grasp_correct':
            correction = self._grasp_feedback(observation, 'scan_grasp_correct')
            if correction is not None:
                return correction
            self.phase = 'close'
        if self.phase == 'close':
            targets = {}
            for finger in ('FF', 'MF', 'RF', 'LF'):
                targets[f'rh_A_{finger}J3'] = .8
                targets[f'rh_A_{finger}J0'] = self.finger_j0_target
            targets.update(rh_A_THJ5=.9763313232421871, rh_A_THJ4=self.thumb_j4_target,
                           rh_A_THJ3=0., rh_A_THJ2=0., rh_A_THJ1=.45)
            self.phase = 'clear_pad'
            return _action('scan_close', 1.5, targets=targets)
        if self.phase == 'clear_pad':
            self.phase = 'exit_rack'
            self.palm_command[:3, 3] += [0, 0, .004]
            return _action('scan_clear_pad', .8, palm_target_m=self.palm_command[:3, 3].tolist(),
                           palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist())
        if self.phase == 'exit_rack':
            self.phase = 'lift'
            self.palm_command[:3, 3] += self.exit_direction*.040
            return _action('scan_exit_open_cradle', 1.2, palm_target_m=self.palm_command[:3, 3].tolist(),
                           palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist())
        if self.phase == 'lift':
            self.phase = 'pickup_hold'
            self.palm_command[:3, 3] += [0, 0, .090]
            return _action('scan_lift', 1.8, palm_target_m=self.palm_command[:3, 3].tolist(),
                           palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist())
        if self.phase == 'pickup_hold':
            self.phase = 'wrist_reconfigure' if abs(self.wrist2_target) > 1e-8 else 'transit'
            self.command = self.palm_command.copy()
            return _action('scan_pickup_hold', .8)
        if self.phase in ('wrist_reconfigure', 'transit', 'near', 'press', 'turn', 'withdraw_grip_boost', 'withdraw_grip_settle', 'withdraw_extract_settle', 'withdraw', 'terminal'):
            if contact['thumb_force_n'] < .15 or contact['finger_force_n'] < .15:
                raise RuntimeError('Scanned screwdriver bilateral grip lost')
        if self.phase == 'wrist_reconfigure':
            if not self.reconfigure_initialized:
                # Freeze the established actual hold pose, not the stale rack
                # grasp target. Keep the measured gravity-compensated command.
                self.palm_target = _transform(robot['palm_position_m'], robot['palm_quat_wxyz'])
                self.palm_iterations = 0
                self.reconfigure_initialized = True
            correction = self._grasp_feedback(observation, 'scan_wrist_pose_settle')
            if correction is not None:
                return correction
            current = float(robot['actuators']['rh_A_WRJ2']['commanded'])
            if abs(self.wrist2_target-current) > 1e-7:
                if self.reconfigure_updates >= 16:
                    raise RuntimeError('Post-pickup wrist reconfiguration budget exhausted')
                self.reconfigure_updates += 1
                self.palm_iterations = 0
                target = current+float(np.clip(self.wrist2_target-current, -.025, .025))
                return _action('scan_wrist_reconfigure_'+str(self.reconfigure_updates), .4,
                               palm_target_m=self.palm_command[:3, 3].tolist(),
                               palm_quat_wxyz=_quaternion(self.palm_command[:3, :3]).tolist(),
                               targets={'rh_A_WRJ2': target})
            self.command = self.palm_command.copy()
            self.phase = 'transit'
        if self.phase == 'transit':
            target = center+[0, 0, .045]
            rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3]
            if (np.linalg.norm(target-np.asarray(tool['tip_position_m'])) < .0015
                    and np.linalg.norm(rotation-PICKUP_ROTATION) < .03):
                self.phase = 'near'
            return self._pose(observation, target, -90, .3, 'scan_transit')
        if self.phase == 'near':
            target = center+[0, 0, .003]
            if np.linalg.norm(target-np.asarray(tool['tip_position_m'])) < .001:
                self.phase = 'press'
                self.press_steps = 0
                self.goal_tip = target.copy()
            return self._pose(observation, target, -90, .2, 'scan_near')
        if self.phase == 'press':
            self.press_steps += 1
            if self.press_steps > 45:
                raise RuntimeError('Native blade axial load budget exhausted')
            if (contact['tip_axial_force_n'] > .2 and contact['tip_contact_force_n'] > .01
                    and np.linalg.norm(np.asarray(tool['tip_position_m'])[:2]-center[:2]) < .0008):
                self.phase = 'turn'
            actual_z = float(tool['tip_position_m'][2])
            self.goal_tip[2] = max(center[2]-.0012, actual_z-(.00002 if self.phase == 'turn' else .00015))
            return self._pose(observation, self.goal_tip, -90, .2, 'scan_press')
        if self.phase == 'turn':
            if -math.degrees(observation['rotor']['angle_rad']) >= self.cw_target_deg:
                if self.withdraw_j0_target > self.finger_j0_target+1e-8:
                    self.phase = 'withdraw_grip_boost'
                else:
                    self.phase = 'withdraw'
                    self.withdraw_rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3].copy()
            else:
                if self.turn_deg >= self.max_turn_command_deg:
                    if self.turn_settle_steps >= 10:
                        raise RuntimeError('Loaded clockwise motion budget exhausted')
                    self.turn_settle_steps += 1
                axial = contact['tip_axial_force_n']
                self.goal_tip[2] = float(np.clip(tool['tip_position_m'][2]+(.00012 if axial > .8 else -.00008 if axial < .3 else 0),
                                                center[2]-.0012, center[2]+.0005))
                if self.turn_deg < self.max_turn_command_deg:
                    self.turn_deg += 1.5
                return self._pose(observation, self.goal_tip, -90-self.turn_deg, .3, 'scan_turn_'+str(self.turn_deg))
        if self.phase == 'withdraw_grip_boost':
            self.phase = 'withdraw_grip_settle'
            return _action('scan_withdraw_grip_boost', .4,
                           targets={f'rh_A_{finger}J0': self.withdraw_j0_target for finger in ('FF','MF','RF','LF')})
        if self.phase == 'withdraw_grip_settle':
            self.withdraw_rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3].copy()
            self.phase = 'withdraw'
        if self.phase == 'withdraw_extract_settle':
            self.withdraw_rotation = _transform(tool['position_m'], tool['quat_wxyz'])[:3, :3].copy()
            self.phase = 'withdraw'
        if self.phase == 'withdraw':
            target = center+[0, 0, .050]
            if (contact['tool_rotor_force_n'] < .03 and contact['tip_clearance_m'] > .010
                    and self.extracted_j0_target > self.withdraw_j0_target+1e-8 and not self.extracted_grip_done):
                self.extracted_grip_done = True
                self.phase = 'withdraw_extract_settle'
                return _action('scan_extracted_grip_boost', .4,
                               targets={f'rh_A_{finger}J0': self.extracted_j0_target for finger in ('FF','MF','RF','LF')})
            if contact['tool_rotor_force_n'] < .03 and contact['tip_clearance_m'] > .03:
                self.phase = 'terminal'
                self.hold_start = observation['time_s']
                self.command = None
                return _action('scan_terminal', .5)
            return self._pose(observation, target, -90-self.turn_deg, .3, 'scan_withdraw')
        if self.phase == 'terminal':
            if observation['time_s']-self.hold_start < 1.5:
                return _action('scan_terminal', .5)
            self.phase = 'finish'
        return _action('finish', .02)


def make_evaluator(runtime):
    return ScannedScrewdriverEvaluator(runtime.initial_height_m, runtime.initial_rotor_angle_rad)


def make_components(seed=0, perturbation=None, profile_path=None):
    runtime = ScannedScrewdriverRuntime(seed, perturbation, profile_path)
    return runtime, make_evaluator(runtime), ScannedScrewdriverReference(profile_path)

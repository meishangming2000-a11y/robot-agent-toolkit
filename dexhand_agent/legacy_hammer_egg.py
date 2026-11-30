"""Original 510 g research hammer and 60 g breakable egg on Panda/Shadow.

Only the initial tool and passive rack are perturbed. The old task's explicit
mass tensor is rotated from handle +Y to +X; no grasp constraint is introduced.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np

from . import scene
from .hammer_egg import EGG_CENTER_M, _append_egg, _numbers, _source_egg_meshes
from .hammer_egg_evaluate import EggEvaluator
from .hammer_egg_runtime import HammerEggRuntime
from .hammer_egg_teacher import HammerEggTeacher


TASK_ID = 'legacy_hammer_egg'
HAMMER_SPEC = {'mass_kg': .510, 'handle_mass_kg': .060, 'head_mass_kg': .450,
    'handle_radius_m': .011, 'handle_length_m': .180,
    'head_half_size_m': [.015, .040, .012], 'head_center_m': [.080, 0, 0],
    'com_m': [.07058823529411766, 0, 0],
    'inertia_kg_m2': [.00026523, .0005579885294117647, .0007763885294117647]}
SOURCE_MATERIAL = {'static_friction': .7, 'dynamic_friction': .5, 'restitution': .02,
    'mujoco_coulomb': .5,
    'mapping': 'dynamic Coulomb on task geoms; vendor robot defaults and standard pair mixing; separate static friction/restitution are not equivalent across backends'}


def legacy_egg_scene_xml(seed=0, perturbation=None):
    root = ET.fromstring(scene.scene_xml(0))
    root.set('model', 'panda_shadow_legacy_510g_hammer_egg')
    ET.SubElement(root.find('option'), 'flag', multiccd='enable')
    world = root.find('worldbody')
    world.remove(world.find("body[@name='button']"))
    world.remove(world.find("geom[@name='button_base']"))
    world.remove(world.find("geom[@name='rack_left']"))
    _append_egg(root, meshes=_source_egg_meshes())
    # Original pointed egg rests in its original passive cup. Translate only
    # the source fixture's table/target coordinates into this public workspace.
    table = world.find("geom[@name='table']")
    table_top = np.fromstring(table.get('pos'), sep=' ')[2]+np.fromstring(table.get('size'), sep=' ')[2]
    cup_top = EGG_CENTER_M[2]-.029-.0005
    world.find("geom[@name='egg_stand']").attrib.update(
        pos=_numbers([*EGG_CENTER_M[:2], (cup_top+table_top)/2]),
        size=_numbers([.043, (cup_top-table_top)/2]))
    for i in range(16):
        angle = i*math.tau/16
        yaw = angle-math.pi/2
        ET.SubElement(world, 'geom', name=f'egg_stand_rim_{i}', type='box',
            pos=_numbers([EGG_CENTER_M[0]+.018*math.cos(angle), EGG_CENTER_M[1]+.018*math.sin(angle), cup_top+.003]),
            size='.0035 .0015 .003', quat=_numbers([math.cos(yaw/2), 0, 0, math.sin(yaw/2)]),
            rgba='.19 .42 .63 1', friction='.65 .003 .0002', solref='.004 1', solimp='.95 .99 .001')
    hammer = world.find("body[@name='hammer']")
    ET.SubElement(hammer, 'inertial', pos=_numbers(HAMMER_SPEC['com_m']), mass='.51',
                  diaginertia=_numbers(HAMMER_SPEC['inertia_kg_m2']))
    handle = hammer.find("geom[@name='hammer_handle']")
    handle.attrib.pop('fromto')
    handle.attrib.update(type='cylinder', quat='.7071067812 0 .7071067812 0',
                         size='.011 .09', mass='.06')
    hammer.find("geom[@name='hammer_head']").attrib.update(
        pos='.08 0 0', size='.015 .04 .012', mass='.45')
    hammer.find("site[@name='hammer_work']").set('pos', '.08 0 -.012')
    # Both supports are below the original surfaces (top .230 m).
    world.find("geom[@name='rack_head']").attrib.update(
        pos='.61 -.13 .185', size='.012 .035 .045')
    p = {'dx_m': 0., 'dy_m': 0., 'yaw_deg': 0.}
    if perturbation:
        if set(perturbation) - set(p):
            raise ValueError('Unknown tool/rack perturbation')
        p.update(perturbation)
    if not all(math.isfinite(v) for v in p.values()):
        raise ValueError('Perturbation must be finite')
    yaw = math.radians(p['yaw_deg'])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    origin = np.array([.53, -.13])
    for item in (hammer, world.find("geom[@name='rack_right']"),
                 world.find("geom[@name='rack_head']")):
        pos = np.fromstring(item.get('pos'), sep=' ')
        pos[:2] = origin + rotation @ (pos[:2]-origin) + [p['dx_m'], p['dy_m']]
        item.set('pos', _numbers(pos))
        item.set('quat', _numbers([math.cos(yaw/2), 0, 0, math.sin(yaw/2)]))
    for geom in root.iter('geom'):
        name = geom.get('name', '')
        if name in ('hammer_handle', 'hammer_head') or name.startswith(('rack_', 'egg_half_', 'egg_stand')):
            geom.set('friction', '.5 .005 .0001')
    eye, target = np.array([.95, -.62, .70]), np.array([.50, .02, .38])
    direction = target-eye
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    world.find("camera[@name='overview']").attrib.update(
        pos=_numbers(eye), xyaxes=_numbers(np.r_[right, up]), fovy='42')
    return ET.tostring(root, encoding='unicode')


def make_legacy_egg_model(seed=0, perturbation=None):
    return scene.make_model(seed, scene_factory=lambda _: legacy_egg_scene_xml(seed, perturbation))


class LegacyHammerEggRuntime(HammerEggRuntime):
    def __init__(self, seed=0, perturbation=None):
        super().__init__(seed, model_factory=lambda _: make_legacy_egg_model(seed, perturbation))
        self.fracture.config.update(base_flat_radius_m=0., profile_normalized=False,
            profile_taper=.16, profile_angular_segments=64, stand_base_radius_m=.043,
            stand_top_m=float(EGG_CENTER_M[2]-.029-.0005), stand_rim_count=16,
            source_material=dict(SOURCE_MATERIAL))


class LegacyHammerEggEvaluator(EggEvaluator):
    def summary(self):
        result = super().summary()
        result.update(task_id=TASK_ID, protocol_version=1, tool_mass_kg=.510)
        return result


class LegacyHammerEggTeacher(HammerEggTeacher):
    def __init__(self, parameters=None):
        supplied = dict(parameters or {})
        defaults = {'grasp_x_offset_m': -.025, 'finger_curl_rad': .8,
                    'distal_curl_rad': 2.1, 'thumb_opposition_rad': .9763313232421871,
                    'thumb_flex_rad': .9253804236340059, 'grip_depth_offset_m': 0.,
                    'grip_y_offset_m': 0.}
        bounds = {'grasp_x_offset_m': (-.05, .025), 'finger_curl_rad': (.4, 1.5),
                  'distal_curl_rad': (.8, 2.8), 'thumb_opposition_rad': (.3, 1.05),
                  'thumb_flex_rad': (.3, 1.22), 'grip_depth_offset_m': (-.025, .01),
                  'grip_y_offset_m': (-.02, .02)}
        for name, default in defaults.items():
            value = supplied.pop(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not bounds[name][0] <= value <= bounds[name][1]:
                raise ValueError(f'{name} must be finite within {bounds[name]}')
            defaults[name] = value
        supplied.setdefault('strike_step_m', .0115)
        supplied.setdefault('align_offset_x_m', .010)
        super().__init__(supplied)
        self.grip_parameters = defaults
        self.parameters.update(defaults)
        self._alignment_steps = 0
        self._alignment_command = None
        self.identity.update(name='legacy_510g_hammer_engineering_reference', task=TASK_ID,
                             version=1, control_hz=None, parameters=dict(self.parameters))
        self.identity['adaptations'] += ['source_510g_mass_tensor', 'measured_initial_tool_yaw',
            'bounded_measured_head_alignment', 'measured_strike_xy_correction']

    def decide(self, observation):
        if self._phase == 'strike' and not self._strike_steps and not observation['egg']['broken']:
            head = np.asarray(observation['tool']['head_center_m'])
            target = np.asarray(observation['egg']['position_m']).copy()
            target[0] += self.parameters['align_offset_x_m']
            target[2] = head[2]+self._initial_top_m+self.parameters['prestrike_clearance_m']-observation['tool']['head_bottom_m']
            if np.linalg.norm(target-head) > .0015:
                if self._alignment_steps >= 8:
                    raise RuntimeError('Measured pre-strike alignment did not converge')
                self._alignment_steps += 1
                action = self._head_target(observation, target, 'egg_alignment_feedback', .6)
                if self._alignment_command is not None:
                    action['palm_target_m'] = (self._alignment_command+np.clip(target-head, -.01, .01)).tolist()
                self._alignment_command = np.asarray(action['palm_target_m'])
                return action
        phase = self.reference._phase
        action = super().decide(observation)
        if phase == 'approach':
            w, x, y, z = observation['tool']['quat_wxyz']
            yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            local = np.array([self.grip_parameters['grasp_x_offset_m'],
                -.025+self.parameters['grasp_y_offset_m']+self.grip_parameters['grip_y_offset_m'],
                .082+self.parameters['grasp_z_offset_m']+self.grip_parameters['grip_depth_offset_m']])
            local[:2] = np.array([[math.cos(yaw), -math.sin(yaw)],
                                 [math.sin(yaw), math.cos(yaw)]]) @ local[:2]
            grasp = np.asarray(observation['tool']['position_m'])+local
            action['palm_target_m'] = (np.asarray(action['palm_target_m'])+grasp-self.reference._grasp).tolist()
            self.reference._grasp = grasp.tolist()
            action['palm_quat_wxyz'] = [0, math.cos(yaw/2), math.sin(yaw/2), 0]
        elif phase == 'close':
            for target in action['targets']:
                name = target['actuator']
                if name in (f'rh_A_{finger}J3' for finger in ('FF', 'MF', 'RF', 'LF')):
                    target['value'] = self.grip_parameters['finger_curl_rad']
                elif name in (f'rh_A_{finger}J0' for finger in ('FF', 'MF', 'RF', 'LF')):
                    target['value'] = self.grip_parameters['distal_curl_rad']
                elif name == 'rh_A_THJ5':
                    target['value'] = self.grip_parameters['thumb_opposition_rad']
                elif name == 'rh_A_THJ4':
                    target['value'] = self.grip_parameters['thumb_flex_rad']
        elif action['memory'].split(': ')[-1].startswith('egg_strike'):
            head = observation['tool']['head_center_m']
            egg = observation['egg']['position_m']
            for axis in (0, 1):
                desired = egg[axis]+(self.parameters['align_offset_x_m'] if axis == 0 else 0.)
                action['palm_target_m'][axis] += float(np.clip(desired-head[axis], -.003, .003))
        return action

    def _head_target(self, observation, target, stage, duration_s):
        self._palm_from_head_m = (np.asarray(observation['robot']['palm_position_m'])
                                  - observation['tool']['head_center_m']).tolist()
        return super()._head_target(observation, target, stage, duration_s)

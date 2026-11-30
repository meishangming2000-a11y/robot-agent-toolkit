"""Original 97 g slotted driver and passive braked rotor on Panda + Shadow."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .runtime import HandRuntime
from .scene import scene_xml as base_scene_xml, make_model


SCREWDRIVER_SPEC = {
    'mass_kg': .097, 'handle_radius_m': .011, 'handle_length_m': .09,
    'shaft_radius_m': .003, 'shaft_length_m': .09,
    'blade_size_m': [.006, .010, .0015], 'tip_local_m': [0., .145, 0.],
    'brake_torque_nm': .003, 'rotor_mass_kg': .075,
    'rotor_inertia_kg_m2': [.00004, .00004, .00008],
    'model': 'slotted passive rotor, no threads or axial travel',
}
PICK = np.array([.53, -.13, .242])
ROTOR = np.array([.35, -.03, .24])
TIP = np.array(SCREWDRIVER_SPEC['tip_local_m'])


def tool_inertia():
    masses = [.065, .029, .003]
    positions = [np.zeros(3), np.array([0., .090, 0.]), np.array([0., .140, 0.])]
    com = sum(m*p for m, p in zip(masses, positions)) / sum(masses)
    inertia = np.zeros((3, 3))
    for m, p, length, radius in zip(masses, positions, [.09, .09, .01], [.011, .003, .003]):
        inertia += np.diag([m*(3*radius**2+length**2)/12, m*radius**2/2,
                            m*(3*radius**2+length**2)/12])
        d = p-com
        inertia += m*(np.dot(d, d)*np.eye(3)-np.outer(d, d))
    return com, np.diag(inertia)


def _numbers(values):
    return ' '.join(f'{v:.12g}' for v in values)


def screwdriver_scene_xml(seed=0, perturbation=None):
    document = ET.fromstring(base_scene_xml(0))
    document.set('model', 'panda_shadow_original_slotted_screwdriver')
    world = document.find('worldbody')
    for element in list(world):
        if element.get('name', '').startswith(('rack_', 'hammer', 'button')):
            world.remove(element)
    delta = perturbation or {}
    if set(delta)-{'dx_m', 'dy_m', 'yaw_deg'}:
        raise ValueError('Unknown screwdriver perturbation')
    position = PICK + [float(delta.get('dx_m', 0)), float(delta.get('dy_m', 0)), 0]
    yaw = math.radians(-90 + float(delta.get('yaw_deg', 0)))
    quat = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
    rack = ET.SubElement(world, 'body', name='screwdriver_rack', pos=_numbers(position), quat=_numbers(quat))
    for name, y, radius in [('butt', -.043, .011), ('shaft', .115, .003)]:
        top = -radius-.0005
        low = .14-position[2]
        ET.SubElement(rack, 'geom', name='rack_'+name+'_post', type='box',
                      pos=_numbers([0, y, (top-.006+low)/2]),
                      size=_numbers([.008, .004, (top-.006-low)/2]), rgba='.18 .48 .49 1')
        ET.SubElement(rack, 'geom', name='rack_'+name+'_pad', type='box',
                      pos=_numbers([0, y, top-.003]),
                      size=_numbers([.0135, .0015 if name == 'butt' else .004, .003]), rgba='.22 .60 .60 1')
        if name == 'shaft':
            for sign in (-1, 1):
                ET.SubElement(rack, 'geom', name=f'rack_shaft_wall_{sign}', type='box',
                              pos=_numbers([sign*(radius+.003), y, top+.003]),
                              size='.0015 .004 .003', rgba='.22 .60 .60 1')
    tool = ET.SubElement(world, 'body', name='screwdriver', pos=_numbers(position), quat=_numbers(quat))
    ET.SubElement(tool, 'freejoint', name='screwdriver_free')
    com, inertia = tool_inertia()
    ET.SubElement(tool, 'inertial', pos=_numbers(com), mass='.097', diaginertia=_numbers(inertia))
    common = dict(friction='.5 .005 .0001', solref='.005 1', solimp='.95 .99 .0001')
    ET.SubElement(tool, 'geom', name='screwdriver_handle', type='cylinder', size='.011 .045',
                  quat='.7071067812 .7071067812 0 0', rgba='.08 .30 .72 1', **common)
    ET.SubElement(tool, 'geom', name='screwdriver_shaft', type='cylinder', size='.003 .045', pos='0 .09 0',
                  quat='.7071067812 .7071067812 0 0', rgba='.65 .69 .72 1', **common)
    ET.SubElement(tool, 'geom', name='screwdriver_blade', type='box', size='.003 .005 .00075',
                  pos='0 .14 0', rgba='.7 .73 .77 1', **common)
    ET.SubElement(tool, 'site', name='screwdriver_tip', pos='0 .145 0', size='.002')
    for prefix, center in [('rotor', ROTOR), ('idle', [.8, .28, .35]), ('calibration', [.8, -.28, .35])]:
        body = ET.SubElement(world, 'body', name=prefix, pos=_numbers(center), quat='.7071067812 0 0 -.7071067812')
        ET.SubElement(body, 'joint', name=prefix+'_hinge', type='hinge', axis='0 0 1',
                      limited='false', damping='0', frictionloss='.003', armature='0')
        ET.SubElement(body, 'inertial', pos='0 0 0', mass='.075', diaginertia='.00004 .00004 .00008')
        ET.SubElement(body, 'geom', name=prefix+'_floor', type='cylinder', pos='0 0 -.0015',
                      size='.012 .0015', rgba='.42 .45 .49 1', **common)
        for sign in (-1, 1):
            ET.SubElement(body, 'geom', name=f'{prefix}_wall_{sign}', type='box',
                          pos=_numbers([0, sign*.005, .0035]), size='.010 .0039 .0035', rgba='.42 .45 .49 1', **common)
        ET.SubElement(body, 'geom', name=prefix+'_marker', type='box', pos='.005 .006 .0072',
                      size='.004 .0005 .00015', contype='0', conaffinity='0', rgba='.98 .15 .02 1')
    ET.SubElement(world, 'geom', name='rotor_fixture', type='cylinder',
                  pos=_numbers([ROTOR[0], ROTOR[1], (.14+ROTOR[2]-.004)/2]),
                  size=_numbers([.024, (ROTOR[2]-.004-.14)/2]), rgba='.18 .25 .32 1')
    return ET.tostring(document, encoding='unicode')


class ScrewdriverRuntime(HandRuntime):
    def __init__(self, seed=0, perturbation=None):
        self.perturbation = dict(perturbation or {})
        self.brake_measurements = []
        def factory(random_seed):
            model, data = make_model(random_seed, scene_factory=lambda s: screwdriver_scene_xml(s, self.perturbation))
            data.qvel[model.joint('calibration_hinge').dofadr[0]] = 5.
            mujoco.mj_forward(model, data)
            return model, data
        super().__init__(seed, model_factory=factory, tool_body='screwdriver')
        self.initial_rotor_angle_rad = float(self.data.joint('rotor_hinge').qpos[0])

    def _physics_step(self):
        adr = self.model.joint('calibration_hinge').dofadr[0]
        before = self.data.qvel[adr]
        mujoco.mj_step(self.model, self.data)
        after = self.data.qvel[adr]
        if .02 < self.data.time < .10 and min(before, after) > 1.:
            self.brake_measurements.append(float((before-after)*.00008/self.model.opt.timestep))

    def physical_sample(self):
        model, data = self.model, self.data
        tool = model.body('screwdriver').id
        rotor = model.body('rotor').id
        rotation = data.body('screwdriver').xmat.reshape(3, 3)
        thumb = fingers = support = tool_rotor = tip_contact = axial = robot_rotor = maximum = penetration = 0.
        tip_contacts = []
        maximum_pair = []
        for cid, contact in enumerate(data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, cid, force)
            normal = float(force[0])
            magnitude = float(np.linalg.norm(force[:3]))
            if normal <= .0001:
                continue
            if normal > maximum:
                maximum = normal
                maximum_pair = [model.body(model.geom_bodyid[int(g)]).name for g in (contact.geom1, contact.geom2)]
            penetration = max(penetration, -float(contact.dist))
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
                    local = rotation.T @ (contact.pos-data.body('screwdriver').xpos)
                    # Source blade bounds; shaft contact is never accepted.
                    if (model.geom(geoms[1-other]).name == 'screwdriver_blade'
                            and abs(local[0]) <= .0033 and .1347 <= local[1] <= .1453 and abs(local[2]) <= .00105):
                        world_force = contact.frame.reshape(3, 3).T @ force[:3]
                        if other == 0:
                            world_force *= -1
                        axial += float(world_force[2])  # downward force on rotor, exported as positive magnitude below
                        tip_contact += normal
                        tip_contacts.append({'tool_local_m': local.tolist(), 'normal_n': normal})
            if rotor in bodies and any(n.startswith(('rh_', 'link')) for n in names):
                robot_rotor += magnitude
        tip = data.site('screwdriver_tip').xpos
        return dict(time_s=float(data.time), screwdriver_pos_m=data.body('screwdriver').xpos.tolist(),
                    screwdriver_quat_wxyz=data.body('screwdriver').xquat.tolist(), tip_world_m=tip.tolist(),
                    thumb_force_n=thumb, finger_force_n=fingers, support_force_n=support,
                    tool_rotor_force_n=tool_rotor, tip_contact_force_n=tip_contact,
                    tip_axial_force_n=-axial, tip_contacts=tip_contacts, robot_rotor_force_n=robot_rotor,
                    rotor_angle_rad=float(data.joint('rotor_hinge').qpos[0]),
                    rotor_velocity_rad_s=float(data.joint('rotor_hinge').qvel[0]),
                    tip_clearance_m=float(tip[2]-ROTOR[2]), idle_angle_rad=float(data.joint('idle_hinge').qpos[0]),
                    brake_torque_nm=float(np.median(self.brake_measurements)) if self.brake_measurements else None,
                    max_contact_force_n=maximum, max_contact_force_bodies=maximum_pair, max_penetration_m=penetration)

    def observe(self):
        sample = self.physical_sample()
        return dict(mode='simulator_state', time_s=float(self.data.time),
                    physics_step=round(self.data.time/self.model.opt.timestep), robot=self.robot_observation(),
                    tool=dict(name='screwdriver', position_m=sample['screwdriver_pos_m'],
                              quat_wxyz=sample['screwdriver_quat_wxyz'], tip_position_m=sample['tip_world_m'],
                              initial_height_m=self.initial_height_m),
                    rotor=dict(position_m=ROTOR.tolist(), angle_rad=sample['rotor_angle_rad'], initial_slot_deg=-90.),
                    contacts=sample, last_action=self.last_result)

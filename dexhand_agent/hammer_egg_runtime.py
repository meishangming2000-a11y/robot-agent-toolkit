"""Panda/Shadow egg observations and actual integrated contact measurements."""
import mujoco
import numpy as np

from .runtime import HandRuntime, InvalidAction


class HammerEggRuntime(HandRuntime):
    max_palm_translation_speed_m_s = 1.

    def __init__(self, seed=0, *, model_factory=None):
        from .hammer_egg import make_egg_model
        self.fracture = None
        self.tick_contacts = []
        self._head_pre_vz = 0.
        self._renderers = {}
        super().__init__(seed, model_factory=model_factory or make_egg_model)
        if self.fracture.broken:
            raise RuntimeError('Egg fractured during initial settling')

    def _head_velocity(self):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM,
                                self.model.geom('hammer_head').id, velocity, 0)
        return velocity[3:].copy()

    def _ik(self, position, quaternion, controls):
        try:
            return super()._ik(position, quaternion, controls)
        except InvalidAction:
            # The opposite approach has a wrist solution across the pi branch.
            # Seeds affect scratch FK only; measured robot/object state is intact.
            seed = self.data.qpos[self.arm_qadr].copy()
            lower, upper = self.model.joint('joint7').range
            for turn in (np.pi, -np.pi):
                candidate = seed.copy()
                candidate[-1] += turn
                if lower <= candidate[-1] <= upper:
                    try:
                        return super()._ik(position, quaternion, controls, seed=candidate)
                    except InvalidAction:
                        pass
            raise

    def _physics_step(self):
        if self.fracture is None:
            from .hammer_egg import EggFracture
            self.fracture = EggFracture(self.model, self.data)
        self._head_pre_vz = float(self._head_velocity()[2])
        mujoco.mj_step(self.model, self.data)
        self.tick_contacts = []
        for index, contact in enumerate(self.data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            self.tick_contacts.append({'geoms': [int(contact.geom1), int(contact.geom2)],
                'force': force.tolist(), 'dist': float(contact.dist),
                'position_world_m': contact.pos.tolist(), 'frame_world': contact.frame.tolist()})
        self.fracture.after_physics_step()

    def physical_sample(self):
        from .hammer_egg import EGG_TOP_M
        model, data = self.model, self.data
        tool = model.body('hammer').id
        head = model.geom('hammer_head').id
        handle = model.geom('hammer_handle').id
        egg = {model.geom('egg_half_a').id, model.geom('egg_half_b').id}
        hand, support, forces = set(), set(), {}
        head_hit = handle_hit = robot_hit = hand_head = False
        maximum_force = penetration = 0.
        for contact in self.tick_contacts:
            normal = max(0., float(contact['force'][0]))
            maximum_force = max(maximum_force, normal)
            penetration = max(penetration, -contact['dist'])
            geoms = contact['geoms']
            bodies = [int(model.geom_bodyid[g]) for g in geoms]
            if head in geoms:
                hand_head |= any((model.body(body).name or '').startswith('rh_') for body in bodies)
            if set(geoms) & egg:
                handle_hit |= handle in geoms
                robot_hit |= any((model.body(body).name or '').startswith(('rh_', 'link'))
                                 for body in bodies)
            if normal <= .05:
                continue
            for index in (0, 1):
                other = 1-index
                name = model.body(bodies[other]).name or 'world'
                if bodies[index] == tool:
                    if bodies[other] == 0:
                        support.add(model.geom(geoms[other]).name)
                    for prefix, label in (('rh_th', 'thumb'), ('rh_ff', 'index'),
                            ('rh_mf', 'middle'), ('rh_rf', 'ring'), ('rh_lf', 'little'), ('rh_palm', 'palm')):
                        if name.startswith(prefix) and geoms[index] == handle:
                            hand.add(label)
                            forces[label] = forces.get(label, 0.) + normal
                if geoms[index] in egg:
                    robot_hit |= name.startswith(('rh_', 'link'))
            if set(geoms) & egg:
                head_hit |= head in geoms
                handle_hit |= handle in geoms
        center = data.geom('hammer_head').xpos
        radius = abs(data.geom('hammer_head').xmat.reshape(3, 3)[2]) @ model.geom_size[head]
        hand_axis = data.body('rh_ffknuckle').xpos-data.body('rh_lfknuckle').xpos
        head_axis = center-data.body('hammer').xpos
        direction = float(hand_axis @ head_axis / (np.linalg.norm(hand_axis)*np.linalg.norm(head_axis)))
        return {'time_s': float(data.time), 'hammer_pos_m': data.body('hammer').xpos.tolist(),
            'hammer_quat_wxyz': data.body('hammer').xquat.tolist(),
            'hand_tool_contacts': sorted(hand), 'hand_contact_forces_n': forces,
            'tool_support_contacts': sorted(support), 'head_egg_contact': bool(head_hit),
            'handle_egg_contact': bool(handle_hit), 'robot_egg_contact': bool(robot_hit),
            'hand_head_contact': bool(hand_head),
            'head_pre_step_velocity_z_m_s': self._head_pre_vz,
            'grasp_direction_cosine': direction,
            'head_clearance_m': float(center[2]-radius-EGG_TOP_M),
            'egg_broken': bool(self.fracture.broken),
            'last_intact_seam_force_n': (self.fracture.last_wrench or {}).get('force_n', 0.),
            'last_intact_seam_torque_nm': (self.fracture.last_wrench or {}).get('torque_nm', 0.),
            'egg_separation_increase_m': float(self.fracture.separation_increase_m()),
            'max_contact_force_n': maximum_force, 'max_penetration_m': max(0., penetration)}

    def observe(self):
        from .hammer_egg import EGG_TOP_M, EGG_CENTER_M
        sample = self.physical_sample()
        return {'mode': 'simulator_state', 'time_s': float(self.data.time),
            'robot': self.robot_observation(),
            'tool': {'name': 'hammer', 'position_m': self.data.body('hammer').xpos.tolist(),
                'quat_wxyz': self.data.body('hammer').xquat.tolist(),
                'head_center_m': self.data.geom('hammer_head').xpos.tolist(),
                'head_bottom_m': EGG_TOP_M+sample['head_clearance_m'],
                'head_velocity_m_s': self._head_velocity().tolist(),
                'initial_height_m': self.initial_height_m},
            'egg': {'position_m': list(EGG_CENTER_M), 'top_m': EGG_TOP_M,
                'broken': sample['egg_broken'], 'separation_increase_m': sample['egg_separation_increase_m']},
            'contacts': sample, 'last_action': self.last_result}

    def render(self, camera='overview', width=960, height=720):
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        super().close()

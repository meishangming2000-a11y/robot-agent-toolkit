"""Original 252 g scanned adjustable wrench and two loaded clockwise passes."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .runtime import HandRuntime
from .scene import make_model, scene_xml
from .wrench import _action


ASSETS = Path(__file__).resolve().parents[1] / "assets/two_pass_wrench"
NATIVE_TO_LOCAL = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
NATIVE_HANDLE = np.array([-.0015, .075, 0.])
U = np.array([math.cos(math.radians(20)), math.sin(math.radians(20)), 0.])
OUT = np.array([U[1], -U[0], 0.])
JAW = NATIVE_TO_LOCAL @ (-.0251*U+.0815*OUT-NATIVE_HANDLE)
SPEC = {"mass_kg": .252, "nut_mass_kg": .075, "nut_across_flats_m": .0228,
        "nut_height_m": .012, "nut_inertia_z_kg_m2": .00008,
        "brake_cap_nm": .003, "brake_nm_per_deg_s": .0001,
        "jaw_planes_native_m": [-.03695, -.0134], "jaw_center_local_m": JAW.tolist(),
        "source_native_inertia_diag_kg_m2": [.00085, .00008, .00091],
        "local_inertia_diag_kg_m2": [.00008, .00085, .00091]}


def passive_brake_torque(speed_rad_s):
    """Zero-target viscous angular drive, capped at 3 mN m, deg/s convention."""
    return -float(np.clip(math.degrees(speed_rad_s)*.0001, -.003, .003))


def two_pass_wrench_scene_xml(seed=0, perturbation=None):
    root = ET.fromstring(scene_xml(seed))
    root.set("model", "panda_shadow_original_two_pass_wrench")
    world, asset = root.find("worldbody"), root.find("asset")
    for e in list(world):
        name = e.get("name", "")
        if name in {"hammer", "button", "button_base"} or name.startswith("rack_"):
            world.remove(e)
    p = perturbation or {}
    if set(p)-{"dx_m", "dy_m", "yaw_deg"} or not all(math.isfinite(v) for v in p.values()):
        raise ValueError("Perturbation accepts finite dx_m, dy_m and yaw_deg only")
    yaw = math.radians(p.get("yaw_deg", 0))
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.array([.47+p.get("dx_m", 0), -.13+p.get("dy_m", 0)])
    quat = f"{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}"
    tool_quat = f"0 {math.cos(yaw/2)} {math.sin(yaw/2)} 0"
    # Fixture supports the scanned tail and head; the narrow handle remains open.
    for name, local, half in (("tail", [-.012, 0], [.008, .018, .049]),
                               ("head", [.132, .004], [.016, .033, .046])):
        point = xy + np.array([[c, -s], [s, c]]) @ local
        ET.SubElement(world, "geom", name=f"wrench_rack_{name}", type="box",
                      pos=f"{point[0]} {point[1]} {half[2]+.14}", size=" ".join(map(str, half)),
                      quat=quat, rgba=".25 .3 .36 1", friction=".65 .02 .002")
    wrench = ET.SubElement(world, "body", name="wrench", pos=f"{xy[0]} {xy[1]} .242", quat=tool_quat)
    ET.SubElement(wrench, "freejoint", name="wrench_free")
    ET.SubElement(wrench, "inertial", mass=".252", pos=".100 .0015 0",
                  diaginertia=" ".join(map(str, SPEC["local_inertia_diag_kg_m2"])))
    parts = json.loads((ASSETS / "collision.json").read_text(encoding="utf8"))
    for name, vertices in parts.items():
        ET.SubElement(asset, "mesh", name=f"scan_{name}", vertex=" ".join(str(x) for row in vertices for x in row))
        ET.SubElement(wrench, "geom", name=f"wrench_{name}", type="mesh", mesh=f"scan_{name}",
                      rgba=".5 .54 .58 1", friction=".65 .02 .002", group="3")
    # Triangle scan is visual-only; five original convex parts own all contact.
    ET.SubElement(asset, "mesh", name="wrench_scan_visual", file="wrench_scan.obj")
    ET.SubElement(wrench, "geom", name="wrench_scan", type="mesh", mesh="wrench_scan_visual",
                  contype="0", conaffinity="0", mass="0", rgba=".48 .51 .55 1", group="1")
    ET.SubElement(wrench, "site", name="wrench_head_center", pos=" ".join(map(str, JAW)), size=".002", group="4")
    r = .0228/math.sqrt(3)
    vertices = [[r*math.cos(math.pi/6+i*math.pi/3), r*math.sin(math.pi/6+i*math.pi/3), z]
                for z in (-.006, .006) for i in range(6)]
    ET.SubElement(asset, "mesh", name="original_22_8mm_hexnut", vertex=" ".join(str(x) for row in vertices for x in row))
    ET.SubElement(world, "geom", name="nut_pedestal", type="box", pos=".38 -.02 .226", size=".024 .024 .086", rgba=".2 .3 .35 1", friction=".65 .02 .002")
    a = math.radians(250)
    nut = ET.SubElement(world, "body", name="hexnut", pos=".38 -.02 .340", quat=f"{math.cos(a/2)} 0 0 {math.sin(a/2)}")
    ET.SubElement(nut, "joint", name="nut_hinge", type="hinge", axis="0 0 1", limited="false", damping="0", frictionloss="0")
    ET.SubElement(nut, "inertial", pos="0 0 0", mass=".075", diaginertia=".00004 .00004 .00008")
    ET.SubElement(nut, "geom", name="hexnut_contact", type="mesh", mesh="original_22_8mm_hexnut", rgba=".15 .72 .43 1", friction=".65 .01 .001")
    ET.SubElement(nut, "geom", name="nut_angle_marker", type="box", pos=".005 0 .0062", size=".004 .00095 .000175", contype="0", conaffinity="0", mass="0", rgba="1 .2 .03 1")
    for name in parts:
        ET.SubElement(root.find("contact"), "pair", geom1=f"wrench_{name}", geom2="hexnut_contact",
                      solref=".004 1", solimp=".99 .999 .0001", friction=".65 .65 .01 .001 .001")
    return ET.tostring(root, encoding="unicode")


def make_two_pass_wrench_model(seed=0, perturbation=None):
    # make_model keeps vendor meshes in VFS; insert the one private-derived mesh.
    xml = two_pass_wrench_scene_xml(seed, perturbation).replace('file="wrench_scan.obj"',
          'vertex="' + ' '.join(line[2:].strip() for line in (ASSETS/"scan.obj").read_text().splitlines() if line.startswith('v ')) +
          '" face="' + ' '.join(str(int(x)-1) for line in (ASSETS/"scan.obj").read_text().splitlines() if line.startswith('f ') for x in line[2:].split()) + '"')
    previous = mujoco.get_mjcb_passive()
    mujoco.set_mjcb_passive(None)
    try:
        return make_model(seed, scene_factory=lambda _: xml)
    finally:
        mujoco.set_mjcb_passive(previous)


class TwoPassWrenchRuntime(HandRuntime):
    def __init__(self, seed=0, perturbation=None):
        super().__init__(seed, model_factory=lambda s: make_two_pass_wrench_model(s, perturbation), tool_body="wrench")
        self.initial_nut_angle_rad = float(self.data.qpos[self.model.joint("nut_hinge").qposadr[0]])
        self._nut_dof = int(self.model.joint("nut_hinge").dofadr[0])
        self._brake_active = True

        def callback(model, data):
            previous = self._previous_passive
            if previous is not None:
                previous(model, data)
            if self._brake_active and model is self.model:
                data.qfrc_passive[self._nut_dof] += passive_brake_torque(data.qvel[self._nut_dof])

        self._passive_callback = callback
        self._previous_passive = None

    @contextmanager
    def _brake_scope(self):
        previous = mujoco.get_mjcb_passive()
        if previous is self._passive_callback:
            yield
            return
        self._previous_passive = previous
        mujoco.set_mjcb_passive(self._passive_callback)
        try:
            yield
        finally:
            mujoco.set_mjcb_passive(previous)

    def _physics_step(self):
        if not hasattr(self, "_passive_callback"):
            return super()._physics_step()
        with self._brake_scope():
            super()._physics_step()

    def execute(self, action):
        # Include mj_forward force reconstruction and IK within the same scope.
        # At rest no global callback is installed: MuJoCo's Python binding cannot
        # compile any new model while a Python mjcb_passive is registered.
        with self._brake_scope():
            return super().execute(action)

    def close(self):
        self._brake_active = False
        if mujoco.get_mjcb_passive() is self._passive_callback:
            mujoco.set_mjcb_passive(self._previous_passive)
        super().close()

    def physical_sample(self):
        model, data = self.model, self.data
        # FixedRateAdapter's ordinary forward pass is outside the callback
        # scope. Refresh the force solution with the declared passive law too.
        with self._brake_scope():
            mujoco.mj_forward(model, data)
        tool, nut = model.body("wrench").id, model.body("hexnut").id
        hand, support = set(), set()
        side_force, direct_force, max_force, penetration = 0., 0., 0., 0.
        pair_forces = {}
        tool_nut = False
        rot = data.body("wrench").xmat.reshape(3, 3)
        world_normal = rot @ NATIVE_TO_LOCAL @ U
        for i, contact in enumerate(data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            f = float(force[0])
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or
                     mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g]))
                     for g in (contact.geom1, contact.geom2)]
            pair = "|".join(sorted(names))
            pair_forces[pair] = max(pair_forces.get(pair, 0.), f)
            max_force, penetration = max(max_force, f), max(penetration, -float(contact.dist))
            if f <= .001:
                continue
            geoms = [int(contact.geom1), int(contact.geom2)]
            bodies = [int(model.geom_bodyid[g]) for g in geoms]
            for k in (0, 1):
                other = 1-k
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bodies[other]) or "world"
                if bodies[k] == tool:
                    local = NATIVE_TO_LOCAL.T @ (rot.T @ (contact.pos-data.body("wrench").xpos)) + NATIVE_HANDLE
                    if bodies[other] == nut:
                        tool_nut = True
                        face = min(abs(float(local @ U)+.03695), abs(float(local @ U)+.0134))
                        normal = contact.frame[:3]
                        if local @ OUT >= .0635 and face <= .0016 and abs(normal @ world_normal) >= .70 and abs(normal[2]) < .55:
                            side_force += f
                    if f > .05 and local[1] > .005:
                        for prefix, label in (("rh_th", "thumb"), ("rh_ff", "index"), ("rh_mf", "middle"), ("rh_rf", "ring"), ("rh_lf", "little"), ("rh_palm", "palm")):
                            if name.startswith(prefix):
                                hand.add(label)
                    if bodies[other] == 0:
                        support.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geoms[other]))
                if bodies[k] == nut and (name.startswith("rh_") or name.startswith("link")):
                    direct_force += f
        q = float(data.qpos[model.joint("nut_hinge").qposadr[0]])
        speed = float(data.qvel[model.joint("nut_hinge").dofadr[0]])
        head = data.site("wrench_head_center").xpos
        return {"time_s": float(data.time), "wrench_pos_m": data.body("wrench").xpos.tolist(),
                "wrench_quat_wxyz": data.body("wrench").xquat.tolist(),
                "hand_tool_contacts": sorted(hand), "tool_support_contacts": sorted(support),
                "head_nut_contact": side_force > .02, "jaw_side_force_n": side_force,
                "tool_nut_contact": tool_nut, "robot_nut_contact": direct_force >= .02,
                "direct_hand_nut_force_n": direct_force, "nut_angle_rad": q, "nut_cw_deg": -math.degrees(q),
                "nut_speed_rad_s": speed, "brake_torque_nm": passive_brake_torque(speed),
                "head_clearance_m": abs(float(head[2]-data.body("hexnut").xpos[2])),
                "max_contact_force_n": max_force, "max_penetration_m": penetration,
                "contact_pair_peak_force_n": pair_forces,
                "xfrc_applied_max": float(np.max(np.abs(data.xfrc_applied))),
                "qfrc_applied_max": float(np.max(np.abs(data.qfrc_applied)))}

    def observe(self):
        return {"mode": "simulator_state", "time_s": float(self.data.time),
                "physics_step": round(self.data.time/self.model.opt.timestep),
                "robot": self.robot_observation(),
                "tool": {"name": "wrench", "position_m": self.data.body("wrench").xpos.tolist(),
                         "quat_wxyz": self.data.body("wrench").xquat.tolist(),
                         "head_center_m": self.data.site("wrench_head_center").xpos.tolist(),
                         "initial_height_m": self.initial_height_m},
                "nut": {"position_m": self.data.body("hexnut").xpos.tolist(),
                        "angle_rad": float(self.data.qpos[self.model.joint("nut_hinge").qposadr[0]]),
                        "initial_angle_rad": self.initial_nut_angle_rad, "top_m": .346, "half_height_m": .006},
                "contacts": self.physical_sample(), "last_action": self.last_result}


class TwoPassWrenchReference:
    """Measured-state engineering controller, calibrated separately from online actors."""

    def __init__(self):
        self.phase = "approach"
        self.grasp = None
        self.pass_index = 0
        self.turn_step = 0
        self.base_yaw = 0.
        self.level_step = 0
        self._pose_bias = np.array([.0045, -.002, .023])
        self._last_pose_center = None
        self.reset_step = 0

    def _pose(self, obs, center, yaw, label, duration=1.):
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, obs["tool"]["quat_wxyz"])
        c, s = math.cos(yaw), math.sin(yaw)
        desired = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        desired = desired @ np.diag([1., -1., -1.])
        change = desired @ rotation.reshape(3, 3).T
        palm, head = np.array(obs["robot"]["palm_position_m"]), np.array(obs["tool"]["head_center_m"])
        if self._last_pose_center is not None:
            self._pose_bias += .6*np.clip(self._last_pose_center-head, -.01, .01)
            self._pose_bias = np.clip(self._pose_bias, [-.015, -.015, 0], [.025, .025, .05])
        target = np.asarray(center) + change @ (palm-head) + self._pose_bias
        self._last_pose_center = np.asarray(center).copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (change @ np.asarray(obs["robot"]["palm_axes_world"])).reshape(9))
        return _action(label, duration, palm_target_m=target.tolist(), palm_quat_wxyz=quat.tolist())

    def decide(self, obs):
        if self.phase == "approach":
            q = obs["tool"]["quat_wxyz"]
            yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            c, s = math.cos(yaw), math.sin(yaw)
            offset = [c*.045-s*.020, s*.045+c*.020, .080]
            self.grasp = (np.array(obs["tool"]["position_m"])+offset).tolist()
            self.phase = "descend"
            return _action("two_pass_approach", 1.8, palm_target_m=(np.array(self.grasp)+[0, 0, .09]).tolist(), palm_quat_wxyz=[0, -math.sin(yaw/2), math.cos(yaw/2), 0])
        if self.phase == "descend":
            self.phase = "close"
            return _action("two_pass_descend", 1.2, palm_target_m=self.grasp)
        if self.phase == "close":
            targets = {f"rh_A_{finger}{joint}": value for finger in ("FF", "MF", "RF", "LF") for joint, value in (("J3", .8), ("J0", 2.0))}
            targets.update({"rh_A_THJ5": .9763313232421871, "rh_A_THJ4": .9, "rh_A_THJ3": 0., "rh_A_THJ2": -.000034637906367758, "rh_A_THJ1": .45})
            self.phase = "lift"
            return _action("two_pass_close", 1.5, targets=targets)
        if self.phase == "lift":
            self.phase = "lift_hold"
            return _action("two_pass_lift", 1.5, palm_target_m=(np.array(self.grasp)+[0, 0, .09]).tolist())
        if self.phase == "lift_hold":
            self.phase = "level"
            return _action("two_pass_lift_hold", 1.)
        if self.phase == "level":
            self.level_step += 1
            if self.level_step >= 2:
                self.phase = "raise"
            return self._pose(obs, obs["tool"]["head_center_m"], 0, f"two_pass_level_{self.level_step}")
        if self.phase == "raise":
            self.phase = "align"
            center = np.array(obs["tool"]["head_center_m"])
            center[2] = .45
            return self._pose(obs, center, 0, "two_pass_clear_transport", 1.8)
        if self.phase == "align":
            center = np.array(obs["nut"]["position_m"])+[0, 0, .08]
            self.phase = "align_hold"
            return self._pose(obs, center, self.base_yaw, "two_pass_above_nut", 2.5)
        if self.phase == "align_hold":
            self.phase = "insert"
            return self._pose(obs, np.array(obs["nut"]["position_m"])+[0, 0, .08], self.base_yaw, "two_pass_align")
        if self.phase == "insert":
            self.phase = "seat"
            return self._pose(obs, obs["nut"]["position_m"], self.base_yaw, "two_pass_insert", 1.5)
        if self.phase == "seat":
            self.phase = "turn"
            return self._pose(obs, obs["nut"]["position_m"], self.base_yaw, "two_pass_seat", .8)
        if self.phase == "turn":
            self.turn_step += 1
            if self.turn_step >= 6:
                self.phase = "unload"
            yaw = self.base_yaw-math.radians(12*self.turn_step)
            return self._pose(obs, obs["nut"]["position_m"], yaw, f"two_pass_{self.pass_index+1}_turn_{self.turn_step}", .8)
        if self.phase == "unload":
            self.exit_yaw = float(obs["nut"]["angle_rad"])+self.pass_index*math.pi/3
            self.phase = "withdraw"
            return self._pose(obs, obs["nut"]["position_m"], self.exit_yaw, "two_pass_unload", 1.)
        if self.phase == "withdraw":
            self.phase = "withdraw_hold"
            return self._pose(obs, np.array(obs["nut"]["position_m"])+[0, 0, .08], self.exit_yaw, "two_pass_withdraw", 1.5)
        if self.phase == "withdraw_hold":
            self.pass_index += 1
            self.phase = "reset" if self.pass_index < 2 else "finish"
            return _action("two_pass_retention", 2.5)
        if self.phase == "reset":
            self.turn_step = 0
            if self.reset_step == 0:
                self.base_yaw = float(obs["nut"]["angle_rad"])+math.pi/3
                q = obs["tool"]["quat_wxyz"]
                self.reset_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
            self.reset_step += 1
            yaw = self.reset_yaw+(self.base_yaw-self.reset_yaw)*self.reset_step/4
            if self.reset_step == 4:
                self.phase = "insert"
            return self._pose(obs, np.array(obs["nut"]["position_m"])+[0, 0, .08], yaw, f"two_pass_reset_{self.reset_step}", .9)
        return _action("finish", .02)

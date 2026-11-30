"""Thin two-body long200 rear-grip tweezers; no grasp attachments.

The asset dimensions, mass properties and passive hinge come from attempt 210.
The former PhysX angular-drive response has not been cross-engine validated.
"""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .runtime import HandRuntime, _quaternion
from .scene import make_model, scene_xml


LONG_TWEEZERS_SPEC = {
    "variant": "long200_reargrip_spring4_v2",
    "tool_position_m": [.53, -.13, .242],
    "source_object_position_m": [.35, .02, .285],
    "goal_position_m": [.45, .02, .16],
    "object_size_m": [.003, .002493240479826116, .006],
    "object_mass_kg": .00021491387,
    "hinge_rest_rad": .085, "hinge_range_rad": [0., .18],
    "hinge_stiffness_nm_rad": .4, "hinge_damping_nms_rad": .0008,
    "angular_drive_conversion_verified": False,
    "controller_origin": "calibrated observation-feedback engineering reference",
    "reference_decision_budget": 400,
}


def _vec(values):
    return " ".join(str(float(x)) for x in values)


def long_tweezers_scene_xml(seed=0, perturbation=None):
    root = ET.fromstring(scene_xml(seed=0))
    root.set("model", "panda_shadow_long200_reargrip_spring4_v2")
    world = root.find("worldbody")
    for element in list(world):
        if element.get("name", "") in {"hammer", "button", "button_base"} or element.get("name", "").startswith("rack_"):
            world.remove(element)
    p = dict(dx_m=0., dy_m=0., yaw_deg=0.)
    p.update(perturbation or {})
    if set(p) != {"dx_m", "dy_m", "yaw_deg"} or not all(math.isfinite(float(v)) for v in p.values()):
        raise ValueError("Perturbation accepts finite dx_m, dy_m, yaw_deg")
    angle = math.radians(p["yaw_deg"])
    yaw = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    upright = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    quat = _quaternion(yaw @ upright)
    origin = np.array(LONG_TWEEZERS_SPEC["tool_position_m"]) + [p["dx_m"], p["dy_m"], 0]
    rack = ET.SubElement(world, "body", name="tool_rack", pos=_vec(origin), quat=_vec(quat))
    for label, y in (("rear", -.055), ("front", .055)):
        ET.SubElement(rack, "geom", name=f"rack_{label}", type="box", pos=f"-.055 {y} 0",
                      size=".047 .006 .012", rgba=".25 .3 .36 1")
    tool = ET.SubElement(world, "body", name="tweezers", pos=_vec(origin), quat=_vec(quat))
    ET.SubElement(tool, "freejoint", name="tweezers_free")
    ET.SubElement(tool, "inertial", pos="0 .010603968938740294 -.000996074201898188",
                  mass=".04337574850299401", diaginertia="9.343864888671725e-7 .00011903434807437 .00011993975543530323",
                  quat="-.70710677 -.000050284303 -.000050284303 .70710677")
    metal = dict(type="box", friction=".8 .005 .0001", solref=".004 1",
                 solimp=".99 .999 .00005", condim="4")
    ET.SubElement(tool, "geom", name="reference_handle", pos="0 .01 -.001", size=".008 .09 .001",
                  rgba=".6 .7 .8 1", **metal)
    ET.SubElement(tool, "geom", name="tweezer_tip_reference", pos="0 .11 -.00035", size=".00125 .01 .00035",
                  rgba=".2 .8 .8 1", **metal)
    leaf = ET.SubElement(tool, "body", name="tweezer_leaf")
    ET.SubElement(leaf, "joint", name="tweezer_leaf_hinge", type="hinge", axis="1 0 0", range="0 .18",
                  springref=".085", stiffness=".4", damping=".0008", armature=".000001",
                  solreflimit=".004 1", solimplimit=".99 .999 .00005")
    ET.SubElement(leaf, "inertial", pos="0 .05064914992272026 .000992967542503864",
                  mass=".024214071856287427", diaginertia="5.192138177620326e-7 .000020909826660483138 .000021412841822262016",
                  quat="-.70710677 .0001710185 .0001710185 .70710677")
    ET.SubElement(leaf, "geom", name="moving_handle", pos="0 .05 .001", size=".008 .05 .001",
                  rgba=".85 .65 .25 1", **metal)
    ET.SubElement(leaf, "geom", name="tweezer_tip_moving", pos="0 .11 .00035", size=".00125 .01 .00035",
                  rgba=".9 .65 .2 1", **metal)
    for label, body, z in (("reference", tool, -.00035), ("moving", leaf, .00035)):
        ET.SubElement(body, "site", name=f"tweezer_tip_{label}_center", pos=f"0 .11 {z}", size=".001", group="4")
    objpos = LONG_TWEEZERS_SPEC["source_object_position_m"]
    # Narrow solid pedestal and an ordinary solid tray; no split support rails.
    source = ET.SubElement(world, "body", name="source_pedestal", pos=_vec([*objpos[:2], objpos[2]-.0035]))
    ET.SubElement(source, "geom", name="source_post", type="box", pos="0 0 -.0695", size=".0005 .0015 .069",
                  rgba=".2 .35 .65 1")
    ET.SubElement(source, "geom", name="source_top", type="box", pos="0 0 .00025", size=".002 .00105 .00025",
                  friction=".4 .005 .0001", rgba=".2 .4 .8 1")
    tray = ET.SubElement(world, "body", name="goal_tray", pos=_vec(LONG_TWEEZERS_SPEC["goal_position_m"]))
    ET.SubElement(tray, "geom", name="goal_bottom", type="box", pos="0 0 -.01", size=".03 .03 .01",
                  rgba=".1 .3 .7 1")
    for i, (pos, size) in enumerate((("0 -.03 -.005", ".03 .001 .005"), ("0 .03 -.005", ".03 .001 .005"),
                                      ("-.03 0 -.005", ".001 .03 .005"), (".03 0 -.005", ".001 .03 .005"))):
        ET.SubElement(tray, "geom", name=f"goal_wall_{i}", type="box", pos=pos, size=size, rgba=".12 .35 .7 1")
    obj = ET.SubElement(world, "body", name="small_object", pos=_vec(objpos))
    ET.SubElement(obj, "freejoint", name="object_free")
    ET.SubElement(obj, "geom", name="small_object_geom", type="box",
                  size=_vec(np.array(LONG_TWEEZERS_SPEC["object_size_m"])/2), mass=str(LONG_TWEEZERS_SPEC["object_mass_kg"]),
                  friction=".4 .005 .0001", solref=".004 1", solimp=".99 .999 .00005", rgba=".12 .85 .3 1")
    for label in ("reference", "moving"):
        ET.SubElement(root.find("contact"), "pair", geom1=f"tweezer_tip_{label}", geom2="small_object_geom",
                      solref=".004 1", solimp=".99 .999 .00005", friction=".6 .6 .005 .0001 .0001")
    # Source hinge does not author physics:collisionEnabled (USD default false).
    # MuJoCo's adjacent-body collision filtering preserves that joint filtering.
    ET.SubElement(world, "camera", name="long_tweezers_source_detail", pos=".51 .22 .43",
                  xyaxes="-.78 .625 0 -.31 -.39 .87", fovy="27")
    return ET.tostring(root, encoding="unicode")


def make_long_tweezers_model(seed=0, perturbation=None):
    model, data = make_model(seed, scene_factory=lambda _: long_tweezers_scene_xml(seed, perturbation))
    data.qpos[model.joint("tweezer_leaf_hinge").qposadr[0]] = .085
    mujoco.mj_forward(model, data)
    return model, data


def _bounds(model, data, gid):
    return data.geom_xpos[gid], np.abs(data.geom_xmat[gid].reshape(3, 3)) @ model.geom_size[gid]


class LongTweezersRuntime(HandRuntime):
    def __init__(self, seed=0, perturbation=None):
        super().__init__(seed, lambda s: make_long_tweezers_model(s, perturbation), "tweezers")
        self.initial_object_height_m = float(self.data.body("small_object").xpos[2])
        self.initial_object_position_m = self.data.body("small_object").xpos.copy().tolist()
        self.initial_sample = self.physical_sample()

    def physical_sample(self):
        model, data = self.model, self.data
        toolids = {model.body(n).id for n in ("tweezers", "tweezer_leaf")}
        objid = model.body("small_object").id
        tipids = {model.geom(f"tweezer_tip_{n}").id: n for n in ("reference", "moving")}
        hand, support, tips, fixtures = set(), set(), set(), set()
        robot_rack = set()
        robot_object = robot_fixture = other_tool = tool_object = goal = False
        tip_pen = hand_pen = maximum_force = maximum_penetration = 0.
        normal = dict(reference=0., moving=0.)
        for cid, contact in enumerate(data.contact):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, cid, force)
            maximum_penetration = max(maximum_penetration, -float(contact.dist))
            if force[0] < .0001:
                continue
            maximum_force = max(maximum_force, float(force[0]))
            geoms = [int(contact.geom1), int(contact.geom2)]
            bodies = [int(model.geom_bodyid[g]) for g in geoms]
            for i, j in ((0, 1), (1, 0)):
                name = model.body(bodies[j]).name
                geom = model.geom(geoms[j]).name
                robot = name.startswith(("rh_", "link"))
                if bodies[i] in toolids:
                    if bodies[j] == objid:
                        tool_object = True
                        if geoms[i] in tipids:
                            label = tipids[geoms[i]]
                            normal[label] = max(normal[label], float(force[0]))
                            tip_pen = max(tip_pen, -float(contact.dist))
                            if force[0] > .0005:
                                tips.add(label)
                        else:
                            other_tool = True
                    if robot:
                        hand_pen = max(hand_pen, -float(contact.dist))
                        if force[0] > .01:
                            for prefix, label in (("rh_th", "thumb"), ("rh_ff", "index"), ("rh_mf", "middle"),
                                                   ("rh_rf", "ring"), ("rh_lf", "little"), ("rh_palm", "palm")):
                                if name.startswith(prefix):
                                    hand.add(label)
                    if not robot and bodies[j] not in toolids and bodies[j] != objid:
                        support.add(geom)
                if bodies[i] == objid:
                    if robot:
                        robot_object = True
                    elif bodies[j] not in toolids:
                        if geom.startswith("goal_"):
                            goal = True
                        else:
                            fixtures.add(geom)
                if bodies[i] not in toolids and bodies[i] != objid and robot:
                    if model.body(bodies[i]).name in {"source_pedestal", "goal_tray"}:
                        robot_fixture = True
                    if model.body(bodies[i]).name == "tool_rack":
                        robot_rack.add(name)
                        if name.startswith("link"):
                            robot_fixture = True
        objgid = model.geom("small_object_geom").id
        oc, os = _bounds(model, data, objgid)
        clearance = min(float(np.linalg.norm(np.maximum(np.abs(c-oc)-s-os, 0)))
                        for c, s in (_bounds(model, data, gid) for gid in tipids))
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, objid, velocity, 0)
        palmrot = data.site("palm_frame").xmat.reshape(3, 3)
        relrot = palmrot.T @ data.body("tweezers").xmat.reshape(3, 3)
        return {"time_s": float(data.time), "tool_pos_m": data.body("tweezers").xpos.tolist(),
                "tool_quat_wxyz": data.body("tweezers").xquat.tolist(), "object_pos_m": oc.tolist(),
                "hand_tool_contacts": sorted(hand), "tool_support_contacts": sorted(support),
                "object_tip_contacts": sorted(tips), "object_other_tool_contact": other_tool,
                "tool_object_contact": tool_object, "object_fixture_contacts": sorted(fixtures),
                "object_goal_support": goal, "robot_object_contact": robot_object, "robot_fixture_contact": robot_fixture,
                "robot_rack_contacts": sorted(robot_rack),
                "hand_rack_contact": any(name.startswith("rh_") for name in robot_rack),
                "max_tip_penetration_m": tip_pen, "max_hand_tool_penetration_m": hand_pen,
                "max_contact_force_n": maximum_force, "max_penetration_m": maximum_penetration,
                "max_contact_normal_n_by_tip": normal, "object_speed_m_s": float(np.linalg.norm(velocity[3:])),
                "object_to_goal_xy_m": float(np.linalg.norm(oc[:2] - np.array(LONG_TWEEZERS_SPEC["goal_position_m"])[:2])),
                "tip_object_clearance_m": clearance,
                "leaf_angle_rad": float(data.qpos[model.joint("tweezer_leaf_hinge").qposadr[0]]),
                "leaf_passive_torque_nm": float(data.qfrc_passive[model.joint("tweezer_leaf_hinge").dofadr[0]]),
                "tool_palm_relative_pos_m": (palmrot.T @ (data.body("tweezers").xpos-data.site("palm_frame").xpos)).tolist(),
                "tool_palm_relative_quat_wxyz": _quaternion(relrot).tolist()}

    def observe(self):
        return {"mode": "simulator_state", "time_s": float(self.data.time),
                "physics_step": round(self.data.time / self.model.opt.timestep),
                "robot": self.robot_observation(),
                "tool": {"name": "long200_reargrip_spring4_v2", "position_m": self.data.body("tweezers").xpos.tolist(),
                         "quat_wxyz": self.data.body("tweezers").xquat.tolist(),
                         "reference_tip_m": self.data.site("tweezer_tip_reference_center").xpos.tolist(),
                         "moving_tip_m": self.data.site("tweezer_tip_moving_center").xpos.tolist(),
                         "initial_height_m": self.initial_height_m},
                "object": {"position_m": self.data.body("small_object").xpos.tolist(),
                           "initial_height_m": self.initial_object_height_m},
                "goal": {"position_m": LONG_TWEEZERS_SPEC["goal_position_m"]},
                "contacts": self.physical_sample(), "last_action": self.last_result}


def _action(stage, duration=1., position=None, quat=None, targets=None):
    return {"operation": "finish" if stage == "finish" else "move" if position is not None or targets else "hold",
            "targets": [{"actuator": k, "value": v} for k, v in (targets or {}).items()],
            "palm_target_m": None if position is None else list(position), "palm_quat_wxyz": quat,
            "duration_s": duration, "memory": f"Engineering long200 reference: {stage}"}


class LongTweezersReference:
    """Local observation-feedback reference, with no state or evaluator access."""

    def __init__(self):
        self.phase = 0
        self.pose_bias = np.zeros(3)
        self.last_tip_target = None
        self.working_palm_quat = None
        self.translate_bias = np.zeros(3)
        self.last_translate_target = None
        self.pinch_target = None
        self.place_pitch = 0.
        self.place_pivot = None

    def _tip_pose(self, obs, target, stage, targets=None, duration=1.2):
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, obs["tool"]["quat_wxyz"])
        rotation = rotation.reshape(3, 3)
        desired = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        change = desired @ rotation.T
        palm = np.asarray(obs["robot"]["palm_position_m"])
        tip = np.asarray(obs["tool"]["reference_tip_m"])
        if self.last_tip_target is not None:
            self.pose_bias = np.clip(self.pose_bias+.65*(self.last_tip_target-tip), -.04, .04)
        self.last_tip_target = np.asarray(target).copy()
        position = np.asarray(target) + change @ (palm - tip) + self.pose_bias
        quat = _quaternion(change @ np.asarray(obs["robot"]["palm_axes_world"])).tolist()
        duration = min(3., max(duration, np.linalg.norm(position-palm)/.15))
        return _action(stage, duration, position, quat, targets)

    def _grip_feedback(self, obs):
        normal = min(obs["contacts"]["max_contact_normal_n_by_tip"].values())
        command = obs["robot"]["actuators"]["rh_A_THJ5"]["commanded"]
        change = float(np.clip((.2-normal)*.05, -.004, .006))
        return {"rh_A_THJ5":float(np.clip(command+change, -.1, 1.0))}

    def _translate_tip(self, obs, target, stage, targets=None, duration=.05):
        if self.working_palm_quat is None:
            self.working_palm_quat = obs["robot"]["palm_quat_wxyz"]
        current=np.asarray(obs["tool"]["reference_tip_m"])
        if self.last_translate_target is not None:
            self.translate_bias=np.clip(self.translate_bias+.25*(self.last_translate_target-current),-.02,.02)
        self.last_translate_target=np.asarray(target).copy()
        change = np.asarray(target)-current+self.translate_bias
        palm = np.asarray(obs["robot"]["palm_position_m"])+change
        duration = min(3.,max(duration,float(np.linalg.norm(change))/.15))
        return _action(stage,duration,palm,self.working_palm_quat,targets)

    @staticmethod
    def _object_reference_target(obs):
        rotation=np.zeros(9)
        mujoco.mju_quat2Mat(rotation,obs["tool"]["quat_wxyz"])
        outside=-rotation.reshape(3,3)[:,2]
        half=np.asarray(LONG_TWEEZERS_SPEC["object_size_m"])/2
        half[2]=min(half[2],.00125)
        radius=float(np.abs(outside)@half)+.00055
        return np.asarray(obs["object"]["position_m"])+outside*radius

    @staticmethod
    def _thumb(fraction):
        opened = [.1373623,.1101667,.123056,-.138577,.0018005]
        closed = [.04426005,.31605875,.074447,.06338565,.6139359]
        return {f"rh_A_THJ{5-i}":float(a+(b-a)*fraction)
                for i,(a,b) in enumerate(zip(opened,closed))}

    def decide(self, obs):
        tool = np.asarray(obs["tool"]["position_m"])
        palm = np.asarray(obs["robot"]["palm_position_m"])
        # Keep the broad handle beyond the rim, inside the unchanged 25 mm goal.
        placement = np.asarray(obs["goal"]["position_m"])+[.021, 0, 0]
        grasp = tool + [.01422237, -.02451421, .03397009]
        phase = self.phase
        self.phase += 1
        if phase == 0:
            return _action("approach", 2., grasp + [0, 0, .08], [-.05169960,-.05836877,.84658728,.52650757])
        if phase == 1:
            return _action("descend", 1.5, grasp)
        if phase == 2:
            targets = {"rh_A_FFJ4":-.1394,"rh_A_FFJ3":.1135,"rh_A_FFJ0":.3077,
                       "rh_A_MFJ4":-.3087,"rh_A_MFJ3":1.3245,"rh_A_MFJ0":3.1415,
                       "rh_A_RFJ4":-.2043,"rh_A_RFJ3":1.3319,"rh_A_RFJ0":3.1415,
                       "rh_A_LFJ5":.0673,"rh_A_LFJ4":-.3397,"rh_A_LFJ3":.7335,"rh_A_LFJ0":3.1415}
            targets.update(rh_A_THJ5=-1.0331435,rh_A_THJ4=.0955249,rh_A_THJ3=-.171423,
                           rh_A_THJ2=-.3931543,rh_A_THJ1=1.5668691)
            return _action("close_rear", 3., targets=targets)
        if phase == 3:
            return _action("lift", 1.8, palm + [0, 0, .14])
        if phase == 4:
            return _action("hold", 2.2)
        if phase in (5, 6, 7):
            thumb = self._thumb(1.) if phase == 7 else None
            if thumb is not None:
                thumb["rh_A_THJ5"] = -.1
            return self._tip_pose(obs, [.35, .02, .35], "level", duration=2.5,
                                  targets=thumb)
        if phase in (8, 9, 10):
            target = self._object_reference_target(obs)
            if phase < 10:
                if phase == 9 and np.linalg.norm(target+[0,0,.03]-np.asarray(obs["tool"]["reference_tip_m"]))>.001:
                    self.phase=9
                return self._translate_tip(obs,target+[0,0,.03],"align_above_object",duration=1.2 if phase==8 else .05)
            if obs["object"]["position_m"][2]<obs["object"]["initial_height_m"]-.02:
                return _action("finish",.02)
            current=np.asarray(obs["tool"]["reference_tip_m"])
            difference=target-current
            distance=float(np.linalg.norm(difference))
            if distance>.001:
                self.phase=10
            return self._translate_tip(obs,current+difference*min(1.,.0015/max(distance,1e-9)),"descend_object")
        if phase == 11:
            obj = np.asarray(obs["object"]["position_m"])
            self.phase = 11
            if self.pinch_target is None:
                self.pinch_target=self._object_reference_target(obs)
            if obj[2] < obs["object"]["initial_height_m"]-.02:
                action = _action("finish",.02)
                action["memory"] = "Engineering long200 reference: object lost before pinch"
                return action
            if ({"reference", "moving"}.issubset(obs["contacts"]["object_tip_contacts"])
                    and min(obs["contacts"]["max_contact_normal_n_by_tip"].values()) >= .05):
                self.phase = 17
                return _action("pinch_settle", .2)
            return self._translate_tip(obs, self.pinch_target, "squeeze_feedback", duration=.05,
                                  targets=self._grip_feedback(obs))
        if phase in (17, 18):
            tip = np.asarray(obs["tool"]["reference_tip_m"])
            tip[2] = obs["object"]["initial_height_m"] + .04
            return self._translate_tip(obs, tip, "object_lift",duration=1.2)
        if 19 <= phase <= 26:
            obj = np.asarray(obs["object"]["position_m"])
            offset = obj-np.asarray(obs["tool"]["reference_tip_m"])
            goal = placement.copy()
            goal[2] = {19:.325, 20:.325, 21:.215, 22:.175, 23:.164, 24:.163, 25:.163, 26:.163}[phase]
            difference = goal-obj
            distance = float(np.linalg.norm(difference))
            if phase==20 and distance<=.0025 and self.place_pitch<.35:
                self.phase=20
                if self.place_pivot is None:
                    self.place_pivot=np.asarray(obs["tool"]["reference_tip_m"]).copy()
                angle=-min(.025,.35-self.place_pitch)
                change=np.array([[math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]])
                palm_rotation=np.zeros(9)
                mujoco.mju_quat2Mat(palm_rotation,self.working_palm_quat)
                self.working_palm_quat=_quaternion(change@palm_rotation.reshape(3,3)).tolist()
                action=self._translate_tip(obs,self.place_pivot,"pitch_handle_clear",targets=self._grip_feedback(obs),duration=.1)
                offset=np.asarray(obs["robot"]["palm_position_m"])-np.asarray(obs["tool"]["reference_tip_m"])
                action["palm_target_m"]=(np.asarray(action["palm_target_m"])+(change-np.eye(3))@offset).tolist()
                self.place_pitch-=angle
                return action
            if distance > .0025:
                self.phase = phase
            intermediate = obj+difference*min(1., .0015/max(distance, 1e-9))
            targets = self._grip_feedback(obs)
            return self._translate_tip(obs, intermediate-offset, "transport_feedback" if phase <= 20 else "lower_feedback",
                                  duration=.05, targets=targets)
        if 27 <= phase <= 32:
            target = placement+[0, .0016, .004]
            return self._translate_tip(obs, target, "release", duration=.9,
                                  targets=self._thumb(max(0.,1-(phase-26)/6)))
        if phase in (33, 34, 35):
            target = placement+[.065, .0016, .055]
            return self._translate_tip(obs, target, "withdraw", duration=1.5)
        if phase == 36:
            return _action("terminal_hold", 1.5)
        return _action("finish", .02)

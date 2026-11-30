"""Private 093 scan tweezers with a declared passive leaf approximation.

The scan supplies both appearance and segmented collision geometry. Material,
mass, scale and spring parameters are assumptions, not measurements of item 093.
"""

from collections import deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .long_tweezers import (LongTweezersReference,
                            LongTweezersRuntime, _action, _vec,
                            long_tweezers_scene_xml)
from .long_tweezers_evaluate import LongTweezersEvaluator
from .runtime import HandRuntime, _quaternion
from .scene import make_model


TASK_ID = "scanned_tweezers_v1"
FIXTURE_VERSION = "scan_tipdown_cup_v4_open_negative_x01"
RAW_SHA256 = "1de9b769bc28b8ca3bd85f16e81f065667d54f94c113f11f6e8af1c2fa53e3f4"
CONDITIONED_SHA256 = "0479840e8abe0d0b053f33407cffe3f43a0a0df6ed488927d78912780b4c75bb"


def profile_path(path=None):
    if path is not None:
        return Path(path).resolve()
    folder = os.environ.get("ROBOT_AGENT_SCAN_ASSET_ROOT")
    if not folder:
        raise ValueError("Set ROBOT_AGENT_SCAN_ASSET_ROOT to the private prepared scan cache")
    return (Path(folder) / "tweezers" / "profile.json").resolve()


def _read_profile(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (profile.get("task_id") != TASK_ID or profile.get("profile_version") != 1
            or profile.get("raw_sha256") != RAW_SHA256
            or profile.get("conditioned_sha256") != CONDITIONED_SHA256):
        raise ValueError("Unrecognized scanned tweezers profile/provenance")
    if not profile.get("private_only") or profile.get("physical_calibrated") is not False:
        raise ValueError("093 profile must retain private, uncalibrated source status")
    directory = Path(path).parent
    files = {}
    for name, digest in profile["files"].items():
        asset = (directory / name).resolve()
        if not asset.is_relative_to(directory.resolve()):
            raise ValueError("Scan cache file escaped its profile directory")
        if hashlib.sha256(asset.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Scan derivative hash mismatch: {name}")
        files[name] = str(asset)
    profile["resolved_files"] = files
    for leaf in ("reference", "moving"):
        if profile["visual_meshes"][leaf] not in files:
            raise ValueError("Missing scan leaf visual")
        if not profile["collision_meshes"][leaf]:
            raise ValueError("Missing mesh-derived collision leaves")
        if any(name not in files for name in profile["collision_meshes"][leaf]):
            raise ValueError("Unpinned scan collision derivative")
    return profile


def load_profile(path=None):
    path = profile_path(path)
    return _read_profile(str(path))


def end_rack_supports(profile):
    """Move only the obstructing rear rail; derive its height from pinned scan."""
    bounds=np.asarray(profile['scan_bounds_tool_m'])
    length=bounds[1,1]-bounds[0,1]
    y=float(bounds[0,1]+.05*length);lows=[]
    dtype=np.dtype([('normal','<f4',3),('points','<f4',(3,3)),('attr','<u2')])
    for label in ('reference','moving'):
        points=np.fromfile(profile['resolved_files'][profile['visual_meshes'][label]],dtype=dtype,offset=84)['points'].reshape(-1,3)
        if label=='moving':
            points=points+np.asarray(profile['hinge_pivot_m'])
        selected=points[np.abs(points[:,1]-y)<=.002]
        if len(selected):
            lows.append(float(selected[:,0].min()))
    top=min(lows)+.00005;bottom=.14-.242
    rear=dict(center_m=[(top+bottom)/2,y,0.],halfsize_m=[(top-bottom)/2,.002,.012])
    supports=[rear,dict(center_m=list(profile['rack_supports'][1]['center_m']),
                        halfsize_m=list(profile['rack_supports'][1]['halfsize_m']))]
    return supports


def _scan_scene_xml(seed=0, perturbation=None, profile=None):
    profile = profile or load_profile()
    root = ET.fromstring(long_tweezers_scene_xml(seed, perturbation))
    root.set("model", TASK_ID + "_passive_leaf_v1_" + FIXTURE_VERSION)
    camera = root.find(".//camera[@name='front']")
    camera.attrib.clear()
    camera.attrib.update(name="front", pos="0.7 -0.5 0.62",
        quat="0.8236960088987361 0.503904116106763 0.13568728756915144 0.22179830181288945", fovy="40")
    assets = root.find("asset")
    tool = root.find(".//body[@name='tweezers']")
    leaf = tool.find("body[@name='tweezer_leaf']")
    for element in list(tool):
        if element is not leaf and element.tag != "freejoint":
            tool.remove(element)
    for element in list(leaf):
        leaf.remove(element)
    pivot = np.asarray(profile["hinge_pivot_m"], dtype=float)
    leaf.set("pos", _vec(pivot))
    physics = profile["physics_assumptions"]
    ET.SubElement(leaf, "joint", name="tweezer_leaf_hinge", type="hinge", axis="1 0 0",
                  range=_vec(physics["hinge_range_rad"]), springref="0",
                  stiffness=str(physics["stiffness_nm_rad"]), damping=str(physics["damping_nms_rad"]),
                  armature=".000001", solreflimit=".004 1", solimplimit=".99 .999 .00005")
    for label, body in (("reference", tool), ("moving", leaf)):
        inertial = physics[label]
        ET.SubElement(body, "inertial", mass=str(inertial["mass_kg"]),
                      pos=_vec(inertial["center_m"]), diaginertia=_vec(inertial["diaginertia_kg_m2"]))
        visual = profile["visual_meshes"][label]
        ET.SubElement(assets, "mesh", name=f"scan_{label}_visual", file=profile["resolved_files"][visual])
        ET.SubElement(body, "geom", name=f"scan_{label}_appearance", type="mesh", mesh=f"scan_{label}_visual",
                      contype="0", conaffinity="0", group="2", mass="0", rgba=".58 .64 .70 1")
        segments = profile["collision_meshes"][label]
        for index, filename in enumerate(segments):
            mesh = f"scan_{label}_collision_{index}"
            ET.SubElement(assets, "mesh", name=mesh, file=profile["resolved_files"][filename])
            name = f"tweezer_tip_{label}" if index == len(segments)-1 else mesh
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=mesh, group="3", mass="0",
                          rgba=".2 .7 .8 .3", friction=".8 .005 .0001", condim="4",
                          solref=".004 1", solimp=".99 .999 .00005")
        ET.SubElement(body, "site", name=f"tweezer_tip_{label}_center",
                      pos=_vec(profile["tip_centers_m"][label]), size=".0007", group="4")
    # Supports are sized from the scan, with their upper surfaces below its bounds.
    rack = root.find(".//body[@name='tool_rack']")
    for element in list(rack):
        rack.remove(element)
    for index, support in enumerate(end_rack_supports(profile)):
        ET.SubElement(rack, "geom", name=f"rack_scan_{index}", type="box", pos=_vec(support["center_m"]),
                      size=_vec(support["halfsize_m"]), rgba=".25 .3 .36 1")
    ET.SubElement(root.find("worldbody"), "camera", name="scanned_tweezers_detail",
                  pos=".75 -.55 .60", mode="targetbody", target="tweezers", fovy="30")
    ET.SubElement(root.find("worldbody"), "camera", name="scanned_tweezers_contact",
                  pos=".55 .35 .38", mode="targetbody", target="tweezers", fovy="32")
    # Collision geometry stays available for explicit inspection, but images show
    # only the actual scan. Both use the same coordinate transform and leaf joint.
    return ET.tostring(root, encoding="unicode")


def _scene_components(seed=0, perturbation=None, profile=None):
    from .scanned_tweezers_fixture import build_scene, scan_bounds
    profile = profile or load_profile()
    return build_scene(_scan_scene_xml(seed, perturbation, profile), scan_bounds(profile))


def scanned_tweezers_scene_xml(seed=0, perturbation=None, profile=None):
    return _scene_components(seed, perturbation, profile)[0]


def make_scanned_tweezers_model(seed=0, perturbation=None, profile=None):
    profile = profile or load_profile()
    return make_model(seed, scene_factory=lambda _: scanned_tweezers_scene_xml(seed, perturbation, profile))


class ScannedTweezersRuntime(LongTweezersRuntime):
    def __init__(self, seed=0, perturbation=None, profile=None):
        self.profile = profile or load_profile()
        provenance_profile = {k: v for k, v in self.profile.items() if k != "resolved_files"}
        self.asset_provenance = dict(task_id=TASK_ID, raw_sha256=RAW_SHA256,
            conditioned_sha256=CONDITIONED_SHA256,
            profile_sha256=hashlib.sha256(json.dumps(provenance_profile,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
            profile_hash_method="canonical_json_sorted_compact_utf8",
            derivative_sha256s=dict(self.profile["files"]),
            physically_calibrated=False, private_only=True,
            scale_assumption=self.profile.get("scale_assumption"),
            physics_assumptions=self.profile["physics_assumptions"],
            geometry_approximation="scan-derived convex longitudinal leaf segments with one passive spring hinge",
            collision_friction_estimate=[.8,.005,.0001],
            tip_object_pair_friction_estimate=[.6,.6,.005,.0001,.0001],
            perturbation=dict(dx_m=0.,dy_m=0.,yaw_deg=0.) | (perturbation or {}),
            seed_geometry_variety=False)
        xml, self.fixture_geometry = _scene_components(seed, perturbation, self.profile)
        self.asset_provenance.update(fixture_version=FIXTURE_VERSION,
            runtime_rack_supports=[dict(name=box['name'],
                center_m=[float(v) for v in box['center_m']],
                halfsize_m=[float(v) for v in box['halfsize_m']])
                for box in self.fixture_geometry['boxes']],scene_changed_from_profile=True,
            candidate_status='prepared_unqualified',full_continuation_validated=False)
        self.reset_samples = []; self._reset_controls = None; self._resetting = True
        self._preparation_window = deque(maxlen=1101)
        try:
            HandRuntime.__init__(self, seed, lambda s: make_model(s,scene_factory=lambda _:xml), "tweezers")
        finally:
            self._resetting = False
        ready = (len(self.reset_samples) == 500 and bool(self.reset_samples[-1]['tool_support_contacts'])
            and all(all(n.startswith('rack_cup26_') for n in row['tool_support_contacts'])
                and not row['robot_tool_contact_count'] and not row['robot_cup_contact_count']
                and not row['robot_object_contact'] and not row['robot_fixture_contact']
                and not row['tool_object_contact'] for row in self.reset_samples))
        self.asset_provenance['reset_gate'] = dict(passed=ready,ticks=len(self.reset_samples),
            no_controls_before_gate=True,scene_readiness_only=True)
        if not ready:
            self.close()
            raise RuntimeError('Fixture35 zero-action reset gate rejected before controls')
        self.initial_object_height_m = float(self.data.body("small_object").xpos[2])
        self.initial_object_position_m = self.data.body("small_object").xpos.copy().tolist()
        self.initial_sample = self.physical_sample()

    def _physics_step(self):
        HandRuntime._physics_step(self)
        if not self._resetting:
            return
        mujoco.mj_forward(self.model,self.data)
        if self._reset_controls is None:
            self._reset_controls = self.data.ctrl.copy()
        if not np.array_equal(self._reset_controls,self.data.ctrl):
            raise RuntimeError('Uncommanded reset control change')
        sample = LongTweezersRuntime.physical_sample(self)
        toolids = {self.model.body(n).id for n in ('tweezers','tweezer_leaf')}
        cupid = self.model.body('tool_rack').id
        counts = dict(robot_tool_contact_count=0,robot_cup_contact_count=0)
        for contact in self.data.contact:
            if contact.dist > 0: continue
            bodies = [int(self.model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)]
            for i,j in ((0,1),(1,0)):
                if self.model.body(bodies[i]).name.startswith(('rh_','link')):
                    if bodies[j] in toolids: counts['robot_tool_contact_count'] += 1
                    if bodies[j] == cupid: counts['robot_cup_contact_count'] += 1
        sample.update(counts)
        sample['tool_y_dot_world_z'] = float(self.data.body('tweezers').xmat.reshape(3,3)[2,1])
        self.reset_samples.append(sample)
        if not all(np.isfinite(x).all() for x in (self.data.qpos,self.data.qvel)):
            raise RuntimeError('Nonfinite reset state')
        if sample['max_contact_force_n'] > 25 or sample['max_penetration_m'] > .002:
            raise RuntimeError('Original reset physical quality guard reached')

    def physical_sample(self):
        sample = super().physical_sample()
        if not self._resetting:
            from .scanned_tweezers_feedback import read_native_feedback
            native = read_native_feedback(self)
            if not self._preparation_window or sample['time_s'] > self._preparation_window[-1]['time_s']:
                self._preparation_window.append(dict(sample,tip_center_opening_m=native['tip_center_opening_m'],
                    minimum_contact_behind_tip_m=native['minimum_contact_behind_tip_m']))
        return sample

    def preparation_gate(self, *, opening):
        from .scanned_tweezers_feedback import unsupported_duration, operating_open_gate
        rows = list(self._preparation_window)
        if not rows:
            return dict(passed=False,rows=0)
        gate = (operating_open_gate(rows,self.initial_height_m) if opening else
            unsupported_duration(rows,rows[0]['time_s'],self.initial_height_m))
        gate['passed'] = bool(gate['passed'] and gate['rows'] == gate['eligible_rows'] == 1101
            and gate['cadence_gaps'] == 0 and gate['max_run_s']+1e-9 >= 2.2)
        return gate

    def observe(self):
        from .scanned_tweezers_feedback import read_native_feedback
        result = super().observe()
        result['native_feedback'] = read_native_feedback(self)
        result["tool"].update(name=TASK_ID, physical_calibrated=False,
                              nominal_length_m=self.profile["nominal_length_m"],
                              geometry_origin="093 3D-COSI scan segmented into a passive leaf approximation")
        return result


class ScannedTweezersEvaluator(LongTweezersEvaluator):
    """Reuse the unchanged ordered physical gates under an explicit new task ID."""

    def update(self, sample):
        # A retained scan must be grasped by thumb and at least two fingers.
        # A palm plus one finger cannot qualify as a dexterous grasp.
        contacts = set(sample["hand_tool_contacts"])
        fingers = contacts & {"index", "middle", "ring", "little"}
        if "thumb" not in contacts or len(fingers) < 2:
            sample = dict(sample, hand_tool_contacts=[])
        super().update(sample)

    def summary(self):
        result = super().summary()
        result["task_id"] = TASK_ID
        return result


class ScannedTweezersReference(LongTweezersReference):
    """Engineering feedback reference; calibrated parameters are profile data."""

    def __init__(self, profile=None):
        super().__init__()
        self.profile = profile or load_profile()
        self.release_start_command = None
        self.alignment_steps = {2: 0, 3: 0}
        self.alignment_position_bias = np.zeros(3)
        self.alignment_rotation_bias = np.eye(3)
        self.alignment_control_bias = {}
        self.alignment_registered_pose = None
        self.last_closed_alignment_pose = None
        self.pregrasp_height_m = .08
        self.pregrasp_corrections = 0
        self.descent_corrections = 0

    def _grasp_target(self, obs, configuration):
        tool_rotation=np.zeros(9)
        mujoco.mju_quat2Mat(tool_rotation,obs['tool']['quat_wxyz'])
        tool_rotation=tool_rotation.reshape(3,3)
        desired=np.asarray(obs['tool']['position_m'])+tool_rotation@np.asarray(configuration['palm_tool_translation_m'])
        desired_rotation=tool_rotation@np.asarray(configuration['palm_tool_rotation'])
        if configuration.get('freeze_rack_frame'):
            if self.alignment_registered_pose is None:
                self.alignment_registered_pose=(desired.copy(),desired_rotation.copy())
            desired,desired_rotation=self.alignment_registered_pose
        return desired,desired_rotation

    def _align_grasp(self, obs, configuration, close, *, height_m=0., duration_s=.6):
        desired,desired_rotation=self._grasp_target(obs,configuration)
        desired=np.asarray(desired).copy()+[0,0,height_m]
        actual=np.asarray(obs['robot']['palm_position_m'])
        self.alignment_position_bias=np.clip(self.alignment_position_bias+.7*(desired-actual),-.025,.025)
        error=_quaternion(desired_rotation@np.asarray(obs['robot']['palm_axes_world']).T)
        if error[0]<0:
            error=-error
        vector=np.zeros(3);mujoco.mju_quat2Vel(vector,error,1.)
        vector*=min(.7,.05/max(float(np.linalg.norm(vector)),1e-12))
        angle=float(np.linalg.norm(vector));rotation=np.eye(3)
        if angle>1e-12:
            axis=vector/angle;cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
            rotation=np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)
        self.alignment_rotation_bias=rotation@self.alignment_rotation_bias
        total=np.zeros(3);mujoco.mju_quat2Vel(total,_quaternion(self.alignment_rotation_bias),1.)
        if np.linalg.norm(total)>.15:
            total*=.15/np.linalg.norm(total);angle=.15;axis=total/angle
            cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
            self.alignment_rotation_bias=np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)
        targets={}
        if close:
            for name,desired_value in configuration['control_targets'].items():
                observed=obs['robot']['actuators'][name]
                limit=.45 if name.endswith('J0') else .25
                bias=self.alignment_control_bias.get(name,0.)+.7*(desired_value-observed['measured'])
                self.alignment_control_bias[name]=float(np.clip(bias,-limit,limit))
                targets[name]=float(np.clip(desired_value+self.alignment_control_bias[name],*observed['range']))
        action=_action('measured_grasp_alignment',duration_s,desired+self.alignment_position_bias,
            _quaternion(self.alignment_rotation_bias@desired_rotation).tolist(),targets)
        if close:
            self.last_closed_alignment_pose=(np.asarray(action['palm_target_m']).copy(),list(action['palm_quat_wxyz']))
        return action

    def _descend_grasp(self, obs, configuration):
        desired,rotation=self._grasp_target(obs,configuration)
        previous=np.asarray(desired)+[0,0,self.pregrasp_height_m]
        error=_quaternion(rotation@np.asarray(obs['robot']['palm_axes_world']).T)
        error=error if error[0]>=0 else -error
        vector=np.zeros(3);mujoco.mju_quat2Vel(vector,error,1.)
        tracking=(np.linalg.norm(previous-np.asarray(obs['robot']['palm_position_m']))<=.001
                  and np.linalg.norm(vector)<=np.deg2rad(.5))
        above=self.pregrasp_height_m>=.08-1e-12
        if not tracking:
            count=self.pregrasp_corrections if above else self.descent_corrections
            if count>=6:
                raise RuntimeError('Scanned pregrasp tracking budget exhausted before descent completed')
            if above:
                self.pregrasp_corrections+=1
            else:
                self.descent_corrections+=1
        # Correct error at the previous physical reference, then advance the
        # reference by at most 5 mm without clearing the tracking compensation.
        action=self._align_grasp(obs,configuration,False,height_m=self.pregrasp_height_m,
                                 duration_s=.6 if above and not tracking else .25)
        if tracking:
            step=min(.005,self.pregrasp_height_m)
            self.pregrasp_height_m=max(0.,self.pregrasp_height_m-step)
            action['palm_target_m'][2]-=step
            if self.pregrasp_height_m<=1e-12:
                self.phase=2
            stage='scan_descend_feedback'
        else:
            stage='scan_pregrasp_correct' if above else 'scan_descend_correct'
        action['memory']=action['memory'].replace('measured_grasp_alignment',stage)
        return action

    def _grip_feedback(self, obs):
        closure = self.profile.get("reference_grasp", {}).get("closure_control")
        if not closure:
            return super()._grip_feedback(obs)
        channel = closure["actuator"]
        opened, closed = closure["open_value"], closure["closed_value"]
        normal = min(obs["contacts"]["max_contact_normal_n_by_tip"].values())
        command = obs["robot"]["actuators"][channel]["commanded"]
        change = np.sign(closed-opened)*float(np.clip((.08-normal)*.08, -.004, .006))
        return {channel: float(np.clip(command+change, min(opened,closed), max(opened,closed)))}

    def _thumb(self, fraction):
        grip = self.profile.get("reference_grasp", {})
        opened, closed = grip.get("thumb_open"), grip.get("thumb_closed")
        if not opened or not closed:
            return super()._thumb(fraction)
        return {name: float(opened[name]+(closed[name]-opened[name])*fraction) for name in opened}

    def _tip_pose(self, obs, target, stage, targets=None, duration=1.2):
        pitch = float(self.profile.get("reference_grasp", {}).get("working_pitch_rad", 0.))
        if pitch == 0.:
            return super()._tip_pose(obs, target, stage, targets, duration)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, obs["tool"]["quat_wxyz"])
        c, s = np.cos(pitch), np.sin(pitch)
        desired = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]) @ np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        change = desired @ rotation.reshape(3, 3).T
        palm = np.asarray(obs["robot"]["palm_position_m"])
        tip = np.asarray(obs["tool"]["reference_tip_m"])
        if self.last_tip_target is not None:
            self.pose_bias = np.clip(self.pose_bias+.65*(self.last_tip_target-tip), -.04, .04)
        self.last_tip_target = np.asarray(target).copy()
        position = np.asarray(target)+change@(palm-tip)+self.pose_bias
        quat = _quaternion(change@np.asarray(obs["robot"]["palm_axes_world"])).tolist()
        return _action(stage, min(3.,max(duration,np.linalg.norm(position-palm)/.15)), position, quat, targets)

    def decide(self, obs):
        phase = self.phase
        grasp = self.profile.get("reference_grasp", {})
        alignment=grasp.get('alignment_feedback')
        if alignment and grasp.get('pregrasp_actuators') and phase==1:
            return self._descend_grasp(obs,alignment)
        if alignment and phase in (2,3) and self.alignment_steps[phase]<(3 if phase==2 else 6):
            self.alignment_steps[phase]+=1
            return self._align_grasp(obs,alignment,phase==3)
        if phase in (3, 4, 5):
            contacts = set(obs["contacts"]["hand_tool_contacts"])
            fingers = contacts & {"index", "middle", "ring", "little"}
            if "thumb" not in contacts or len(fingers) < 2:
                result = _action("finish", .02)
                result["memory"] = "Engineering scanned tweezers v1: stopped because thumb plus two-finger retention was not established"
                return result
        closure = grasp.get("closure_control")
        if closure and phase in (5, 6, 7):
            self.phase += 1
            return self._tip_pose(obs, [.35,.02,.35], "rear_grip_level", duration=2.5,
                                  targets=grasp["actuators"] if phase == 7 and not alignment else None)
        if closure and 27 <= phase <= 32:
            self.phase += 1
            channel = closure["actuator"]
            if self.release_start_command is None:
                self.release_start_command = obs["robot"]["actuators"][channel]["commanded"]
            fraction = (phase-26)/6
            target = self.release_start_command+(closure["open_value"]-self.release_start_command)*fraction
            placement = np.asarray(obs["goal"]["position_m"])+[.021,0,0]
            return self._translate_tip(obs,placement+[0,.0016,.004],"rear_grip_release",duration=.9,targets={channel:target})
        if phase in (0, 1):
            self.phase += 1
            target = np.asarray(obs["tool"]["position_m"]) + np.asarray(grasp.get("palm_offset_world_m", [.01422237,-.02451421,.03397009]))
            quat=grasp.get("palm_quat_wxyz", [-.05169960,-.05836877,.84658728,.52650757])
            if phase==0 and alignment and grasp.get('pregrasp_actuators'):
                # Register the unbiased grasp anchor before motion. Integrating
                # the far approach error here would saturate its compensation.
                target,rotation=self._grasp_target(obs,alignment)
                target=np.asarray(target).copy()
                quat=_quaternion(rotation).tolist()
            if phase == 0:
                target += [0, 0, .08]
            return _action("scan_approach" if phase == 0 else "scan_descend", 2. if phase == 0 else 1.5,
                           target, quat,
                           targets=grasp.get("pregrasp_actuators") if phase == 0 else None)
        if phase == 2 and grasp.get("actuators"):
            self.phase += 1
            return _action("scan_close", 3., targets=grasp["actuators"])
        result = super().decide(obs)
        if phase==3 and alignment and self.last_closed_alignment_pose is not None:
            position,quaternion=self.last_closed_alignment_pose
            result['palm_target_m']=(position+[0,0,.14]).tolist()
            result['palm_quat_wxyz']=list(quaternion)
        result["memory"] = result["memory"].replace("long200", "scanned tweezers v1")
        return result


def make_evaluator(runtime):
    return ScannedTweezersEvaluator(runtime.initial_height_m, runtime.initial_object_height_m,
                                    runtime.initial_object_position_m, runtime.initial_sample)


def make_components(seed=0, perturbation=None):
    from .scanned_tweezers_controller import NormalScannedTweezersReference
    runtime = ScannedTweezersRuntime(seed, perturbation)
    try:
        if runtime.asset_provenance['profile_sha256'] != '95db66abb38f4e2a3da55e199b6a1c36754362e264085c63f9a00cd0395671bc':
            raise ValueError('Canonical scanned profile changed')
        runtime.asset_provenance.update(candidate_status='normal95_candidate_pending_qualification',
            physical_prototype_source='stroke24_full_prototype', physical_prototype_source_full_validated=True,
            grasp_source_sha256='a1d1b19a7c5918ab49da8d74c87e72a321aeb93e525c234f6e35dd31296bc10b',
            grasp_delta_tool_m=[0.,.015,0.], rfj0_target_rad=2.4,
            pickup_open_backoff_rad=.05, operating_open_increment_rad=0., closure_stroke_rad=.24,
            work_segments=3, FF_work_additional_cap_rad=.02)
        reference = NormalScannedTweezersReference(runtime)
        return runtime, make_evaluator(runtime), reference
    except Exception:
        runtime.close()
        raise

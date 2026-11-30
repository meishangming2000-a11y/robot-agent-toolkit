"""Original procedural egg and solver-measured, reversible seam fracture.

The weld multipliers are constraint coordinates, not a six-axis SI wrench.
Only this weld's J.T @ lambda is projected onto the upper free body's DOFs;
a point Jacobian then recovers force and moment about the physical seam.
"""

from functools import lru_cache
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import scene


EGG_GEOM_NAMES = ("egg_half_a", "egg_half_b")
EGG_CENTER_M = np.array([.53, .16, .2092])
EGG_TOP_M = float(EGG_CENTER_M[2] + .029 + .0002 / np.linalg.norm([.65, 0., 1.]))
EGG_SPEC = {
    "mass_kg": .06, "height_m": .058, "radius_m": .022,
    "split_normal": [.65, 0., 1.], "split_offset_m": .003,
    "seam_gap_m": .0004, "base_flat_radius_m": .004, "force_threshold_n": 22.,
    "torque_threshold_nm": .25, "stand_top_m": .18, "tail_clear": True, "left_support_removed": True,
}


def _numbers(values):
    return " ".join(f"{v:.10g}" for v in np.asarray(values).ravel())


@lru_cache(maxsize=2)
def _egg_meshes(taper=.15):
    """Clip a convex egg surface against an oblique plane; cap both cuts."""
    levels, angles = np.linspace(-1., 1., 37), np.arange(48) * math.tau / 48
    profile = np.sqrt(np.maximum(0., 1 - levels * levels)) * (1 - taper * levels)
    radii = .022 * profile / profile.max()
    # A 4 mm flat at the broad base lets the egg rest on the passive stand.
    radii[0] = .004
    vertices = np.array([[r * math.cos(a), r * math.sin(a), t * .029]
                         for t, r in zip(levels, radii) for a in angles])
    surface = []
    for row in range(len(levels) - 1):
        for col in range(len(angles)):
            a, b = row * 48 + col, row * 48 + (col + 1) % 48
            c, d = a + 48, b + 48
            surface.extend(((a, b, d), (a, d, c)))
    # Close the small flat base; the point at the crown already closes the top.
    bottom = len(vertices)
    vertices = np.vstack((vertices, [0., 0., -.029]))
    surface.extend((bottom, (k + 1) % 48, k) for k in range(48))
    normal = np.array(EGG_SPEC["split_normal"])
    unit = normal / np.linalg.norm(normal)
    result = []
    for sign in (-1, 1):
        points, faces, lookup, cut = [], [], {}, []

        def index(point):
            key = tuple(np.round(point, 10))
            if key not in lookup:
                lookup[key] = len(points)
                points.append(np.array(key))
            return lookup[key]

        for triangle in vertices[np.array(surface)]:
            polygon = []
            for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
                da, db = a @ normal - .003, b @ normal - .003
                if sign * da >= 0:
                    polygon.append(a)
                if da * db < 0:
                    crossing = a + (b - a) * da / (da - db)
                    polygon.append(crossing)
                    cut.append(crossing)
            for k in range(1, len(polygon) - 1):
                face = [index(polygon[j]) for j in (0, k, k + 1)]
                if len(set(face)) == 3:
                    faces.append(face)
        cut = np.unique(np.round(cut, 10), axis=0)
        center = cut.mean(0)
        axis_u = np.array([0., 1., 0.])
        axis_v = np.cross(unit, axis_u)
        order = np.argsort(np.arctan2((cut - center) @ axis_v, (cut - center) @ axis_u))
        cut = cut[order]
        ci = index(center)
        for k in range(len(cut)):
            face = [ci, index(cut[k]), index(cut[(k + 1) % len(cut)])]
            if sign == 1:
                face.reverse()
            faces.append(face)
        points, faces = np.array(points), np.array(faces)
        # All full-egg surface triangles point out; cut cap points into the gap.
        tri = points[faces]
        volumes = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
        volume = float(volumes.sum())
        centroid = ((tri.sum(axis=1) / 4) * volumes[:, None]).sum(0) / volume
        shift = sign * EGG_SPEC["seam_gap_m"] / 2 * unit
        # A thin, closed visual cap covers the cream-colored cut face.
        outward = -sign * unit
        cap_top = cut + outward * .000015
        cap_vertices = np.vstack((cap_top, cap_top - outward * .00005))
        count = len(cut)
        cap_faces = []
        for k in range(1, count - 1):
            cap_faces.extend(((0, k, k + 1), (count, count + k + 1, count + k)))
        for k in range(count):
            j = (k + 1) % count
            cap_faces.extend(((k, count + k, count + j), (k, count + j, j)))
        cap_faces = np.array(cap_faces)
        if sign == 1:
            cap_faces = cap_faces[:, ::-1]
        result.append((points - centroid, faces, volume, centroid + shift,
                       cap_vertices - centroid, cap_faces))
    return tuple(result)


@lru_cache(maxsize=1)
def _source_egg_meshes():
    """Exact source 37-level/64-angle pointed halves, generated offline."""
    path = Path(__file__).resolve().parents[1]/"assets/legacy_hammer/source-egg.json"
    source = json.loads(path.read_text(encoding="utf8"))
    return tuple((np.asarray(part["vertices_local_m"]), np.asarray(part["faces"]),
                  part["volume_m3"], np.asarray(part["center_relative_m"]),
                  np.asarray(part["visual_cap_vertices_local_m"]), np.asarray(part["visual_cap_faces"]))
                 for part in source["halves"])


def _append_egg(root, *, taper=.15, meshes=None):
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    meshes = _egg_meshes(taper) if meshes is None else meshes
    for name, (vertices, faces, volume, center, cap_vertices, cap_faces) in zip(EGG_GEOM_NAMES, meshes):
        ET.SubElement(assets, "mesh", name=name + "_mesh", vertex=_numbers(vertices),
                      face=_numbers(faces), inertia="convex")
        ET.SubElement(assets, "mesh", name=name + "_cut_mesh", vertex=_numbers(cap_vertices),
                      face=_numbers(cap_faces), inertia="convex")
        body = ET.SubElement(world, "body", name=name, pos=_numbers(EGG_CENTER_M + center))
        ET.SubElement(body, "freejoint", name=name + "_free")
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name + "_mesh",
                      mass=str(.06 * volume / sum(h[2] for h in meshes)), rgba=".93 .86 .70 1",
                      friction=".45 .003 .0002", condim="3", solref=".004 1",
                      solimp=".95 .99 .001", margin="0", priority="1")
        ET.SubElement(body, "geom", name=name + "_cut", type="mesh", mesh=name + "_cut_mesh",
                      mass="0", rgba="1 .91 .56 1", contype="0", conaffinity="0", group="2")
    ET.SubElement(world, "geom", name="egg_stand", type="cylinder", pos=".53 .16 .16",
                  size=".035 .02", rgba=".25 .34 .38 1", friction=".65 .003 .0002",
                  solref=".004 1", solimp=".95 .99 .001")
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    seam_local_b = np.array([0, 0, .003]) - meshes[1][3]
    ET.SubElement(equality, "weld", name="egg_seam", body1=EGG_GEOM_NAMES[0], body2=EGG_GEOM_NAMES[1],
                  anchor=_numbers(seam_local_b), torquescale=".04", solref=".004 1",
                  solimp=".999 .999 .001", active="true")


def egg_scene_xml(seed=0):
    """The existing public scene with a fixed nominal egg target."""
    root = ET.fromstring(scene.scene_xml(0))
    root.set("model", "panda_shadow_hammer_egg")
    ET.SubElement(root.find("option"), "flag", multiccd="enable")
    world = root.find("worldbody")
    world.remove(world.find("body[@name='button']"))
    world.remove(world.find("geom[@name='button_base']"))
    _append_egg(root)
    # The remaining handle and head supports straddle the tool COM; free its tail.
    world.remove(world.find("geom[@name='rack_left']"))
    # A presentation camera; the front camera used for policy input is unchanged.
    eye, target = np.array([.95, -.62, .70]), np.array([.50, .02, .38])
    direction = target - eye
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    world.find("camera[@name='overview']").attrib.update(
        pos=_numbers(eye), xyaxes=_numbers(np.r_[right, up]), fovy="42")
    return ET.tostring(root, encoding="unicode")


def make_egg_model(seed=0):
    return scene.make_model(seed, scene_factory=egg_scene_xml)


class EggFracture:
    """Observe every solved physics tick; deactivate only the seam on failure."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.seam_id = model.eq("egg_seam").id
        self.body_a, self.body_b = (model.body(n).id for n in EGG_GEOM_NAMES)
        joint = model.joint("egg_half_b_free")
        self._dofs = np.arange(joint.dofadr[0], joint.dofadr[0] + 6)
        self._anchor_b = model.eq_data[self.seam_id, :3].copy()
        self.initial_fragment_distance_m = float(np.linalg.norm(data.xpos[self.body_a] - data.xpos[self.body_b]))
        self.events = []
        self.last_wrench = None
        self.config = dict(EGG_SPEC, wrench_mapping="seam equality J.T lambda; upper free-body point Jacobian transpose inverse",
                           wrench_frame="world", torque_reference="weld anchor on egg_half_b",
                           weld_torquescale_m=float(model.eq_data[self.seam_id, 10]), physics_timestep_s=float(model.opt.timestep))

    @property
    def broken(self):
        return not bool(self.data.eq_active[self.seam_id])

    def separation_increase_m(self):
        return float(np.linalg.norm(self.data.xpos[self.body_a] - self.data.xpos[self.body_b]) - self.initial_fragment_distance_m)

    def after_physics_step(self):
        if self.broken:
            return
        model, data = self.model, self.data
        rows = np.flatnonzero((data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id == self.seam_id))
        if not len(rows):
            return
        multipliers = np.zeros(data.nefc)
        multipliers[rows] = data.efc_force[rows]
        generalized = np.zeros(model.nv)
        mujoco.mj_mulJacTVec(model, data, generalized, multipliers)
        point = data.xpos[self.body_b] + data.xmat[self.body_b].reshape(3, 3) @ self._anchor_b
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacp, jacr, point, self.body_b)
        jacobian = np.vstack((jacp[:, self._dofs], jacr[:, self._dofs]))
        wrench = np.linalg.solve(jacobian.T, generalized[self._dofs])
        self.last_wrench = {
            "time_s": float(data.time), "force_world_n": wrench[:3].tolist(),
            "torque_world_nm": wrench[3:].tolist(), "force_n": float(np.linalg.norm(wrench[:3])),
            "torque_nm": float(np.linalg.norm(wrench[3:])), "seam_point_world_m": point.tolist(),
            "equality_rows": rows.tolist(), "equality_multipliers": data.efc_force[rows].tolist(),
            "upper_free_generalized_force": generalized[self._dofs].tolist(),
        }
        if self.last_wrench["force_n"] > 22. or self.last_wrench["torque_nm"] > .25:
            self.events.append(dict(self.last_wrench, event="egg_seam_broken", eq_name="egg_seam"))
            data.eq_active[self.seam_id] = False

"""Freeze and run a small collision-representation experiment.

`freeze` performs geometry preparation only. `run` is for the authorized remote
worker: no robot, renderer or learning. A free sphere falls against a fixed tool.
Only the collision meshes differ between each frozen pair.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh
from dexhand_agent.study_assets import convex_union_clearance, load_asset_manifest, sha256, write_json


VERSION = "collision_ablation_v2"
PINS = {"numpy": "2.2.4", "trimesh": "5.1.1", "mujoco": "3.5.0"}
SEEDS = {"debug": [271828], "repeat": [101, 202, 303]}
PROBES = [
    dict(object_id="031_spoon", feature="bowl_concavity", kind="concavity",
         spawn=[-.10233333333333333, .023, .035], radius=.0005,
         down=[0, 0, -1], gate=[-.10233333333333333, .023, .013], corridor=.001,
         evidence_point=[-.10233333333333333, .023, .012979689362725633],
         expectation="CoACD permits deeper bowl entry; single hull bridges the sampled concavity."),
    dict(object_id="030_fork", feature="inter_tine_gap", kind="concavity",
         spawn=[-.113, -.028745, .025], radius=.0008,
         down=[0, 0, -1], gate=[-.113, -.028745, -.004], corridor=.001,
         evidence_point=[-.113, -.028745, .0035715],
         expectation="CoACD permits passage through the sampled gap; single hull bridges it."),
    dict(object_id="025_mug", feature="open_cavity", kind="concavity",
         spawn=[-.025, .018, .105], radius=.0045,
         down=[0, 0, -1], gate=[-.025, .018, .040], corridor=.012,
         evidence_point=[-.025, .018, .035],
         expectation="CoACD permits entry below the rim; single hull caps the cavity."),
    dict(object_id="033_spatula", feature="solid_blade_control", kind="solid_control",
         spawn=[.09, -.113, .040], radius=.002,
         down=[0, 0, -1], gate=[.09, -.113, .007], corridor=.002,
         evidence_point=[.09, -.113, .010],
         expectation="Both collision representations contact the solid blade before the gate."),
    dict(object_id="040_large_marker", feature="plain_end_control", kind="solid_control",
         spawn=[-.043, -.0855670017, .0094473033], radius=.002,
         down=[0, 1, 0], gate=[-.043, -.064, .0094473033], corridor=.002,
         evidence_point=[-.043, -.064, .0094473033],
         expectation="Both representations contact the selected broad plain end; tip end is opposite."),
]


def numbers(value):
    return " ".join(f"{x:.17g}" for x in np.asarray(value).ravel())


def rotation_for(probe):
    # Rigidly rotate native +Y downward for the marker; native shape is unchanged.
    return np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]) if probe["object_id"] == "040_large_marker" else np.eye(3)


def ray_hits(mesh, point, axis):
    triangles = mesh.triangles
    dims = [i for i in range(3) if i != axis]
    u = triangles[:, 1, dims] - triangles[:, 0, dims]
    v = triangles[:, 2, dims] - triangles[:, 0, dims]
    w = np.asarray(point)[dims] - triangles[:, 0, dims]
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / determinant
        t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / determinant
        result = triangles[:, 0, axis] + s * (triangles[:, 1, axis] - triangles[:, 0, axis]) + t * (triangles[:, 2, axis] - triangles[:, 0, axis])
    valid = (s >= 0) & (t >= 0) & (s + t <= 1) & (np.abs(determinant) > 1e-15)
    return np.sort(result[valid]).tolist()


def freeze(manifest_path, output):
    manifest_path, output = manifest_path.resolve(), output.resolve()
    if (output / "protocol.json").exists():
        raise ValueError("Frozen protocol already exists; use a new version directory")
    for package, expected in PINS.items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f"Pinned {package}=={expected} required")
    manifest = load_asset_manifest(manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": VERSION, "script_sha256": sha256(Path(__file__)),
        "input_cache_manifest_sha256": sha256(manifest_path), "packages": PINS,
        "seeds": SEEDS, "timestep_s": .0005, "duration_s": 1.5,
        "gravity_world_m_s2": [0., 0., -9.81], "sphere_mass_kg": .001,
        "friction": [.4, .005, .0001], "solref": [.002, 1.],
        "seed_lateral_jitter_uniform_m": .00005, "max_phase_wall_s": 600,
        "primary_metrics": ["crossed_gate_before_corridor_exit", "solid_contact_before_gate"],
        "limitations": [
            "Finite free-sphere probes test collision representations, not five robot tasks.",
            "Tools are fixed; tool COM, inertia and published mass do not affect these probes.",
            "Sphere mass and contact material are controlled assumptions, not calibrated replicas.",
            "A corridor exit censors subsequent gate crossings; all full trajectories remain recorded.",
            "Spatula native length differs11.1percent from published length; native geometry is retained.",
            "Mug2of627 OBJ pieces fail strict post-export convexity by less than.443micrometers; MuJoCo uses each piece convex hull.",
        ], "probes": [],
        "references": ["https://mujoco.readthedocs.io/en/stable/computation/index.html",
                       "https://mujoco.readthedocs.io/en/stable/XMLreference.html"],
    }
    for spec in PROBES:
        probe = dict(spec)
        asset = manifest["assets"][probe["object_id"]]
        source = Path(asset["collision_source_ply"])
        if sha256(source) != asset["sha256s"][str(source)]:
            raise ValueError("Source SHA differs from cache provenance")
        if not asset["collision_objs"]:
            raise ValueError(f"Missing convex pieces for {probe['object_id']}")
        scan = trimesh.load_mesh(source, process=False)
        single = scan.convex_hull
        pieces = []
        for item in asset["collision_objs"]:
            path = Path(item)
            if sha256(path) != asset["sha256s"][str(path)]:
                raise ValueError("CoACD mesh SHA differs from cache provenance")
            pieces.append(trimesh.load_mesh(path, process=False))
        point = np.array([probe["evidence_point"]])
        probe["evidence_coacd_signed_clearance_lower_bound_m"] = float(convex_union_clearance(pieces, point)[0])
        probe["evidence_single_hull_signed_bound_m"] = float(convex_union_clearance([single], point)[0])
        if probe["kind"] == "concavity" and probe["evidence_coacd_signed_clearance_lower_bound_m"] < probe["radius"]:
            raise ValueError("Chosen sphere radius exceeds the frozen feature clearance evidence")
        if probe["kind"] == "solid_control" and probe["evidence_coacd_signed_clearance_lower_bound_m"] >= 0:
            raise ValueError("Solid control evidence point is outside collision material")
        baseline = output / "single_hulls" / f"{probe['object_id']}.obj"
        baseline.parent.mkdir(exist_ok=True)
        single.export(baseline, include_texture=False, digits=17)
        probe["source_ply_sha256"] = sha256(source)
        probe["rotation_native_to_world"] = rotation_for(probe).tolist()
        probe["source_vertical_or_axial_surface_intersections_m"] = ray_hits(scan, probe["spawn"], int(np.argmax(np.abs(probe["down"]))))
        probe["single_hull_surface_intersections_m"] = ray_hits(single, probe["spawn"], int(np.argmax(np.abs(probe["down"]))))
        probe["meshes"] = {}
        for name, paths in (("single_hull", [baseline]), ("coacd", [Path(p) for p in asset["collision_objs"]])):
            probe["meshes"][name] = [{"file": os.path.relpath(p, output).replace("\\", "/"), "sha256": sha256(p)} for p in paths]
        probe["spawns_by_seed"] = {}
        lateral_axes = [i for i, x in enumerate(probe["down"]) if x == 0]
        for seed in SEEDS["debug"] + SEEDS["repeat"]:
            spawn = np.asarray(probe["spawn"], dtype=float).copy()
            spawn[lateral_axes] += np.random.default_rng(seed).uniform(-.00005, .00005, 2)
            probe["spawns_by_seed"][str(seed)] = spawn.tolist()
        protocol["probes"].append(probe)
    path = output / "protocol.json"
    write_json(path, protocol)
    write_json(output / "freeze.json", {"protocol_sha256": sha256(path), "script_sha256": protocol["script_sha256"], "physics_run": False})
    print(json.dumps({"protocol": str(path), "sha256": sha256(path), "physics_run": False}))


def make_model(mujoco, protocol, protocol_dir, probe, condition, seed):
    model = ET.Element("mujoco", model=VERSION)
    ET.SubElement(model, "compiler", angle="radian")
    ET.SubElement(model, "option", timestep=str(protocol["timestep_s"]), gravity=numbers(protocol["gravity_world_m_s2"]), iterations="100", solver="Newton", integrator="implicitfast")
    assets, world = ET.SubElement(model, "asset"), ET.SubElement(model, "worldbody")
    rotation = np.asarray(probe["rotation_native_to_world"])
    quaternion = [2**-.5, -2**-.5, 0., 0.] if probe["object_id"] == "040_large_marker" else [1., 0., 0., 0.]
    tool = ET.SubElement(world, "body", name="fixed_native_tool", quat=numbers(quaternion))
    mesh_bytes = {}
    for i, item in enumerate(probe["meshes"][condition]):
        key = f"part_{i}.obj"
        mesh_bytes[key] = (protocol_dir / item["file"]).read_bytes()
        ET.SubElement(assets, "mesh", name=f"mesh_{i}", file=key)
        ET.SubElement(tool, "geom", name=f"tool_{i}", type="mesh", mesh=f"mesh_{i}", mass="0", contype="1", conaffinity="2", friction=numbers(protocol["friction"]), solref=numbers(protocol["solref"]), margin="0")
    spawn = rotation @ np.asarray(probe["spawns_by_seed"][str(seed)])
    body = ET.SubElement(world, "body", name="probe", pos=numbers(spawn))
    ET.SubElement(body, "freejoint", name="probe_free")
    ET.SubElement(body, "geom", name="sphere", type="sphere", size=str(probe["radius"]), mass=str(protocol["sphere_mass_kg"]), contype="2", conaffinity="1", friction=numbers(protocol["friction"]), solref=numbers(protocol["solref"]), margin="0")
    xml = ET.tostring(model, encoding="unicode")
    compiled = mujoco.MjModel.from_xml_string(xml, assets=mesh_bytes)
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    return compiled, data, xml


def one_run(mujoco, protocol, protocol_dir, probe, condition, seed, output, deadline):
    output.mkdir(parents=True)
    start = time.monotonic()
    model, data, xml = make_model(mujoco, protocol, protocol_dir, probe, condition, seed)
    (output / "model.xml").write_text(xml, encoding="utf-8")
    rotation = np.asarray(probe["rotation_native_to_world"])
    spawn = np.asarray(probe["spawns_by_seed"][str(seed)])
    down = np.asarray(probe["down"], dtype=float)
    gate = float(np.asarray(probe["gate"]) @ down)
    first_contact = gate_cross = corridor_exit = None
    max_force = max_depth = 0.
    minimum_z = np.inf
    minimum_z_in_corridor = np.inf
    total_contacts = 0
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as tf, (output / "contacts.csv").open("w", newline="", encoding="utf-8") as cf:
        trajectory, contacts = csv.writer(tf), csv.writer(cf)
        trajectory.writerow(["step", "time_s", "native_x_m", "native_y_m", "native_z_m", "native_vx_m_s", "native_vy_m_s", "native_vz_m_s", "lateral_displacement_m", "contacts", "normal_force_sum_n", "normal_force_peak_n", "penetration_peak_m", "qpos_world_x", "qpos_world_y", "qpos_world_z", "qpos_quat_w", "qpos_quat_x", "qpos_quat_y", "qpos_quat_z", "qvel_world_vx", "qvel_world_vy", "qvel_world_vz", "qvel_angular_local_x", "qvel_angular_local_y", "qvel_angular_local_z"])
        contacts.writerow(["step", "time_s", "geom1", "geom2", "native_x_m", "native_y_m", "native_z_m", "normal_force_n", "tangent1_n", "tangent2_n", "contact_distance_m"])
        for step in range(round(protocol["duration_s"] / protocol["timestep_s"])):
            if step % 100 == 0 and time.monotonic() > deadline:
                raise TimeoutError("Frozen phase wall-clock budget exceeded; partial CSV preserved")
            mujoco.mj_step(model, data)
            position = rotation.T @ data.qpos[:3]
            velocity = rotation.T @ data.qvel[:3]
            if not np.isfinite(position).all() or not np.isfinite(velocity).all():
                raise ValueError("Non-finite physics state; partial CSV preserved")
            lateral = position - spawn
            lateral -= down * float(lateral @ down)
            distance = float(np.linalg.norm(lateral))
            in_corridor = distance <= probe["corridor"]
            if not in_corridor and corridor_exit is None:
                corridor_exit = float(data.time)
            if gate_cross is None and corridor_exit is None and float(position @ down) > gate:
                gate_cross = float(data.time)
            minimum_z = min(minimum_z, float(position[2]))
            if in_corridor:
                minimum_z_in_corridor = min(minimum_z_in_corridor, float(position[2]))
            forces, depths = [], []
            for i, contact in enumerate(data.contact):
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                normal = max(0., float(force[0]))
                forces.append(normal)
                depths.append(max(0., -float(contact.dist)))
                point = rotation.T @ contact.pos
                contacts.writerow([step, float(data.time), model.geom(contact.geom1).name, model.geom(contact.geom2).name, *point, normal, float(force[1]), float(force[2]), float(contact.dist)])
                if normal > .00001 and first_contact is None:
                    first_contact = float(data.time)
            force_peak, depth_peak = max(forces, default=0.), max(depths, default=0.)
            max_force, max_depth = max(max_force, force_peak), max(max_depth, depth_peak)
            total_contacts += len(forces)
            trajectory.writerow([step, float(data.time), *position, *velocity, distance, len(forces), sum(forces), force_peak, depth_peak, *data.qpos, *data.qvel])
    result = {
        "object_id": probe["object_id"], "condition": condition, "seed": seed,
        "first_force_contact_s": first_contact, "first_gate_cross_in_corridor_s": gate_cross,
        "first_corridor_exit_s": corridor_exit,
        "crossed_gate_before_corridor_exit": gate_cross is not None,
        "solid_contact_before_gate": first_contact is not None and (gate_cross is None or first_contact <= gate_cross),
        "minimum_native_z_m": minimum_z, "minimum_native_z_in_corridor_m": minimum_z_in_corridor,
        "final_position_native_m": position.tolist(), "final_velocity_native_m_s": velocity.tolist(),
        "final_speed_m_s": float(np.linalg.norm(velocity)), "peak_normal_force_n": max_force,
        "max_contact_penetration_m": max_depth, "contact_rows": total_contacts,
        "elapsed_wall_s": time.monotonic() - start,
        "contact_timing_note": "Contacts are produced by the step; qpos/velocity are the integrated end-of-step state.",
    }
    write_json(output / "summary.json", result)
    return result


def run(protocol_path, phase):
    protocol_path = protocol_path.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    freeze_record = json.loads(protocol_path.with_name("freeze.json").read_text(encoding="utf-8"))
    if sha256(protocol_path) != freeze_record["protocol_sha256"] or sha256(Path(__file__)) != protocol["script_sha256"]:
        raise ValueError("Frozen protocol/script changed; preserve this version and freeze a new one")
    for package, version in protocol["packages"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"Frozen package mismatch: {package}")
    for probe in protocol["probes"]:
        for items in probe["meshes"].values():
            for item in items:
                if sha256(protocol_path.parent / item["file"]) != item["sha256"]:
                    raise ValueError("Frozen collision mesh changed")
    output = protocol_path.parent / phase
    if output.exists():
        raise ValueError("Phase directory already exists; no overwriting or extra debug seeds")
    output.mkdir()
    journal = {"phase": phase, "status": "running", "host": socket.gethostname(), "protocol_sha256": sha256(protocol_path), "script_sha256": sha256(Path(__file__)), "results": []}
    write_json(output / "phase.json", journal)
    # MuJoCo is deliberately imported only by the remote physics command.
    import mujoco
    deadline = time.monotonic() + protocol["max_phase_wall_s"]
    try:
        for seed in protocol["seeds"][phase]:
            conditions = ["single_hull", "coacd"] if seed % 2 else ["coacd", "single_hull"]
            for probe in protocol["probes"]:
                for condition in conditions:
                    result = one_run(mujoco, protocol, protocol_path.parent, probe, condition, seed, output / probe["object_id"] / f"seed_{seed}" / condition, deadline)
                    journal["results"].append(result)
                    write_json(output / "phase.json", journal)
        journal["status"] = "complete"
    except BaseException as error:
        journal["status"] = "failed"
        journal["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "phase.json", journal)
    print(json.dumps({"phase": phase, "status": journal["status"], "runs": len(journal["results"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze", help="Geometry preparation only; no physics")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    execute = commands.add_parser("run", help="Authorized remote physics only")
    execute.add_argument("--protocol", type=Path, required=True)
    execute.add_argument("--phase", choices=["debug", "repeat"], required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.manifest, args.output)
    else:
        run(args.protocol, args.phase)


if __name__ == "__main__":
    main()

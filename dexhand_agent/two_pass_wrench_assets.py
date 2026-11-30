"""Regenerate small scan-derived meshes; scipy is needed only for this offline step."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np


def derive_inertia(destination):
    """Integrate the five compiled convex volumes at a common density."""
    import mujoco

    destination = Path(destination)
    source = destination/"collision.json"
    parts = json.loads(source.read_text(encoding="utf8"))
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", inertiafromgeom="true")
    assets = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="wrench")
    ET.SubElement(body, "freejoint")
    for name, vertices in parts.items():
        ET.SubElement(assets, "mesh", name=name, inertia="convex", vertex=" ".join(str(x) for row in vertices for x in row))
        ET.SubElement(body, "geom", type="mesh", mesh=name, density="1")
    previous = mujoco.get_mjcb_passive()
    mujoco.set_mjcb_passive(None)
    try:
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    finally:
        mujoco.set_mjcb_passive(previous)
    tool = model.body("wrench")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, tool.iquat)
    rotation = rotation.reshape(3, 3)
    scale = .252/float(tool.mass[0])
    centered = rotation @ np.diag(tool.inertia) @ rotation.T * scale
    declared = np.array([.100, .0015, 0.])
    offset = tool.ipos-declared
    tensor = centered+.252*((offset@offset)*np.eye(3)-np.outer(offset, offset))
    result = {"method": "MuJoCo convex mesh volume integration, common density scaled to 252g; parallel-axis shift to source declared COM",
              "mujoco_version": mujoco.__version__, "collision_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "volume_m3": float(tool.mass[0]), "common_density_kg_m3": scale,
              "mass_kg": .252, "uniform_volume_com_local_m": tool.ipos.tolist(),
              "source_declared_com_local_m": declared.tolist(), "tensor_at_uniform_com_kg_m2": centered.tolist(),
              "tensor_at_declared_com_kg_m2": tensor.tolist(),
              "mjcf_fullinertia_kg_m2": [float(tensor[i,j]) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],
              "source_declared_native_inertia_diag_kg_m2": [.00085, .00008, .00091],
              "source_declared_local_inertia_diag_kg_m2": [.00008, .00085, .00091],
              "used_by_runtime": False,
              "limitation": "Diagnostic calculated estimate only; runtime uses exact source-declared inertia from both historical build.py bundles, not this estimate. Convex-piece overlaps count once per collider."}
    (destination/"inertia.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def convert(source, destination):
    from scipy.spatial import ConvexHull

    source = Path(source)
    raw = source.read_bytes()
    text = raw.decode("utf8")
    points = np.array([tuple(map(float, x.split(","))) for x in re.findall(
        r"\(([^()]+)\)", text.split("point3f[] points = [", 1)[1].split("]", 1)[0])])
    indices = list(map(int, re.findall(r"-?\d+", text.split("faceVertexIndices = [", 1)[1].split("]", 1)[0])))
    u = np.array([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20)), 0])
    out = np.array([u[1], -u[0], 0])

    def clip(p, normal, limit):
        distances = p @ normal - limit
        faces = ConvexHull(p).simplices
        edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        a, b = edges[(distances[edges[:, 0]] > 0) != (distances[edges[:, 1]] > 0)].T
        t = -distances[a] / (distances[b] - distances[a])
        return np.vstack([p[distances <= 0], p[a] + t[:, None] * (p[b] - p[a])])

    transverse, depth = points @ u, points @ out
    parts = {"handle": points[(points[:, 1] > -.032) & (points[:, 1] < .080)],
             "tail": points[points[:, 1] > .075],
             "head": points[(depth < .0655) & (points[:, 1] < -.025)],
             "fixed_jaw": clip(points[(depth >= .064) & (transverse < -.030)], u, -.03695),
             "movable_jaw": clip(points[(depth >= .064) & (transverse > -.020)], -u, .0134)}
    # A rigid change of coordinates only: original rear HANDLE becomes origin,
    # +X points along the handle toward the open head. No rescaling or inflation.
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    handle = np.array([-.0015, .075, 0])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = {}
    for name, p in parts.items():
        p = np.unique(np.round(p, 7), axis=0)
        p = p[ConvexHull(p).vertices]
        output[name] = ((p - handle) @ rotation.T).round(9).tolist()
    (destination / "collision.json").write_text(json.dumps(output, separators=(",", ":")), encoding="utf8")
    visual = (points - handle) @ rotation.T
    obj = "\n".join("v " + " ".join(f"{x:.9g}" for x in row) for row in visual)
    obj += "\n" + "\n".join("f " + " ".join(str(x + 1) for x in indices[i:i+3]) for i in range(0, len(indices), 3)) + "\n"
    (destination / "scan.obj").write_text(obj, encoding="ascii")
    provenance = {"source": str(source), "source_sha256": hashlib.sha256(raw).hexdigest(),
                  "source_units": "m", "mass_kg": .252, "mass_basis": "YCB nominal; not weighed",
                  "source_license_declaration": "YCB Google scan, CC BY 4.0",
                  "source_url": "https://ycb-benchmarks.s3.amazonaws.com/data/google/042_adjustable_wrench_google_16k.tgz",
                  "collision_method": "Original shadow_wrench_v1/build.py wrench_parts and clip_hull, five convex point sets",
                  "build_source_sha256": hashlib.sha256((source.parents[4] / "isaac_simulation/experiments/shadow_wrench_v1/build.py").read_bytes()).hexdigest(),
                  "native_to_local_rotation": rotation.tolist(), "native_handle_origin_m": handle.tolist(),
                  "native_jaw_normal": u.tolist(), "native_opening_direction": out.tolist(),
                  "native_jaw_planes_m": [-.03695, -.0134],
                  "native_jaw_center_m": (-.0251*u+.0815*out).tolist(),
                  "scan_vertices": len(points), "scan_triangles": len(indices)//3,
                  "outputs": {name: hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in ("collision.json", "scan.obj")}}
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?")
    parser.add_argument("destination")
    parser.add_argument("--derive-inertia", action="store_true")
    args = parser.parse_args()
    if args.derive_inertia:
        print(json.dumps(derive_inertia(args.destination), indent=2))
    else:
        convert(args.source, args.destination)

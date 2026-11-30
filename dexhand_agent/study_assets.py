"""Private scan study: preserve source geometry and record collision approximations.

No generated replacement shapes, rescaling, repair or physical calibration is
performed here. Convex parts are separate assets for MuJoCo's convex mesh path.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request

import numpy as np
import trimesh


SOURCE_INDEX = "https://ycb-benchmarks.s3.amazonaws.com/index.html"
MASS_SOURCE = "https://www.eng.yale.edu/grablab/pubs/Calli_RAM2015.pdf"
MASS_KG = {"031_spoon": 0.030, "033_spatula": 0.0515,
           "030_fork": 0.034, "025_mug": 0.118, "040_large_marker": 0.0158}
ALLOWED_SCAN_FILES = {"textured.obj", "textured.mtl", "texture_map.png",
                      "nontextured.ply", "textured.dae"}
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
MAX_EXTRACTED_BYTES = 32 * 1024 * 1024
SOURCE_CATALOG = Path(__file__).resolve().parents[1] / "assets/public_scan_study/manifest.json"
_PATH_FIELDS = {"visual_obj", "texture_png", "collision_source_ply", "source_catalog"}
_PATH_LIST_FIELDS = {"collision_objs", "collision_attempts"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _map_manifest_paths(value, convert):
    if isinstance(value, list):
        return [_map_manifest_paths(item, convert) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in _PATH_FIELDS:
            result[key] = convert(item) if item is not None else None
        elif key in _PATH_LIST_FIELDS:
            result[key] = [convert(path) for path in item]
        elif key == "sha256s":
            result[key] = {convert(path): digest for path, digest in item.items()}
        else:
            result[key] = _map_manifest_paths(item, convert)
    return result


def load_asset_manifest(path: Path) -> dict:
    """Resolve cache artifact paths relative to the manifest, independent of cwd."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_kind") == "source_catalog":
        raise ValueError("A source catalog has no runtime files; prepare and supply a cache manifest")
    return _map_manifest_paths(manifest, lambda item: str((path.parent / item).resolve()))


def write_asset_manifest(path: Path, manifest: dict) -> None:
    """Store artifact paths relative to the cache manifest without changing input."""
    path = Path(path).resolve()
    def relative(item):
        return os.path.relpath(Path(item).resolve(), path.parent).replace("\\", "/")
    write_json(path, _map_manifest_paths(manifest, relative))


def safe_extract_scan(archive_path: Path, destination: Path, object_id: str) -> list[Path]:
    """Validate every member before copying only regular whitelisted scan files."""
    destination = destination.resolve()
    prefix = f"{object_id}/google_16k/"
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        selected = []
        for member in members:
            name = member.name
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or ":" in name or not (member.isdir() or member.isfile())):
                raise ValueError(f"Unsafe archive member: {name!r}")
            if name.startswith(prefix) and name[len(prefix):] in ALLOWED_SCAN_FILES and member.isfile():
                selected.append(member)
        if len({m.name for m in selected}) != len(selected):
            raise ValueError("Duplicate scan paths")
        if sum(m.size for m in selected) > MAX_EXTRACTED_BYTES:
            raise ValueError("Scan exceeds extraction budget")
        output = []
        for member in selected:
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Extraction target escaped destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            output.append(target)
        return output


def inspect_mesh(mesh: trimesh.Trimesh) -> dict:
    vertices = np.asarray(mesh.vertices)
    if not len(vertices) or not len(mesh.faces) or not np.isfinite(vertices).all():
        raise ValueError("Empty or non-finite scan")
    center = vertices.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(np.cov((vertices - center).T))
    axes = vectors[:, np.argsort(eigenvalues)[::-1]].T
    # Make PCA sign deterministic; these axes do not identify semantic tool ends.
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    projected = (vertices - center) @ axes.T
    return {
        "bbox_min_m": vertices.min(axis=0).tolist(),
        "bbox_max_m": vertices.max(axis=0).tolist(),
        "bbox_center_native_m": mesh.bounds.mean(axis=0).tolist(),
        "vertex_mean_native_m": center.tolist(),
        "pca_axes_native": axes.tolist(),
        "pca_extents_m": np.ptp(projected, axis=0).tolist(),
        "topology": {"vertices": len(vertices), "triangles": len(mesh.faces),
                     "watertight": bool(mesh.is_watertight),
                     "winding_consistent": bool(mesh.is_winding_consistent),
                     "euler_number": int(mesh.euler_number),
                     "connected_components": len(mesh.split(only_watertight=False)),
                     "signed_volume_m3": float(mesh.volume),
                     "surface_area_m2": float(mesh.area)},
        "pca_note": "Vertex PCA only; origin/scale/orientation unchanged; sign is not semantic.",
    }


def validate_collision_parts(scan: trimesh.Trimesh, parts: list[trimesh.Trimesh]) -> dict:
    """Necessary geometry checks; feature probes are a separate qualification gate."""
    if not parts:
        return {"qualified": False, "checks": {"nonempty_parts": False}}
    combined_bounds = np.stack([p.bounds for p in parts])
    bounds = np.stack([combined_bounds[:, 0].min(axis=0), combined_bounds[:, 1].max(axis=0)])
    scan_volume = abs(float(scan.volume))
    hull_volume = float(scan.convex_hull.volume)
    concave = scan_volume < 0.98 * hull_volume
    checks = {
        "nonempty_parts": True,
        "finite_vertices": all(bool(np.isfinite(p.vertices).all()) for p in parts),
        "all_parts_watertight": all(bool(p.is_watertight) for p in parts),
        "all_parts_convex": all(bool(p.is_convex) for p in parts),
        "positive_part_volumes": all(float(p.volume) > 1e-15 for p in parts),
        "bbox_matches_within_0_5mm": bool(np.max(np.abs(bounds - scan.bounds)) <= 0.0005),
        "concavity_not_replaced_by_single_hull": not concave or len(parts) > 1,
    }
    return {"qualified": all(checks.values()), "checks": checks,
            "parts": len(parts), "bbox_max_abs_error_m": float(np.max(np.abs(bounds - scan.bounds))),
            "scan_to_convex_hull_volume_ratio": scan_volume / hull_volume,
            "sum_part_volume_m3": sum(float(p.volume) for p in parts),
            "note": "Necessary checks only; does not certify cavities, gaps, physical inertia or friction."}


def convex_union_clearance(parts: list[trimesh.Trimesh], points: np.ndarray) -> np.ndarray:
    """Conservative signed distance lower bound to a union of convex solids.

    A positive value >= sphere radius proves nonintersection at that point.
    A negative value means inside a piece. Small positive values can be
    inconclusive at edges; this method never overstates an exterior clearance.
    """
    if not parts:
        raise ValueError("Cannot validate clearance without collision parts")
    points = np.asarray(points, dtype=float).reshape((-1, 3))
    result = np.full(len(points), np.inf)
    for part in parts:
        normals = part.face_normals
        offsets = np.einsum("ij,ij->i", normals, part.triangles_center)
        plane_distance = points @ normals.T - offsets
        result = np.minimum(result, plane_distance.max(axis=1))
    return result


def download_scan(object_id: str, root: Path) -> Path:
    if object_id not in MASS_KG:
        raise ValueError("Object is outside the five-object study whitelist")
    target = root / f"{object_id}_google_16k.tgz"
    if target.exists():
        if target.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("Cached archive exceeds budget")
        return target
    root.mkdir(parents=True, exist_ok=True)
    url = f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{object_id}_google_16k.tgz"
    partial = target.with_suffix(".tgz.partial")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as stream:
        size = 0
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > MAX_ARCHIVE_BYTES:
                raise ValueError("Download exceeds per-object budget")
            stream.write(block)
    partial.replace(target)
    return target


def prepare_raw_scan(object_id: str, root: Path, source_metadata: dict | None = None) -> dict:
    archive = download_scan(object_id, root)
    if source_metadata:
        if sha256(archive) != source_metadata["archive_sha256"]:
            raise ValueError(f"Archive SHA256 differs from source catalog: {object_id}")
        if archive.stat().st_size != source_metadata["archive_bytes"]:
            raise ValueError(f"Archive size differs from source catalog: {object_id}")
    files = safe_extract_scan(archive, root / "source", object_id)
    obj = root / "source" / object_id / "google_16k" / "textured.obj"
    texture = obj.with_name("texture_map.png")
    ply = obj.with_name("nontextured.ply")
    mesh = trimesh.load_mesh(ply, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Expected a single scan mesh")
    inspection = inspect_mesh(mesh)
    return {
        "object_id": object_id, "visual_obj": str(obj.resolve()),
        "collision_source_ply": str(ply.resolve()),
        "texture_png": str(texture.resolve()) if texture.exists() else None,
        "collision_objs": [], "mass_kg": MASS_KG[object_id],
        "mass_provenance": {"kind": "published_YCB_object_mass", "source_url": MASS_SOURCE,
                            "table": "Table 2", "pdf_page_1based": 8,
                            "measured_for_this_scan": False},
        "source_url": f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{archive.name}",
        "source_index": SOURCE_INDEX, "source_units": "m",
        "units_evidence": "Native coordinates interpreted as meters; scale checked against public physical dimensions, no rescaling.",
        "license": "CC BY 4.0", "sha256s": {str(p.resolve()): sha256(p) for p in [archive, *files]},
        **inspection, "qualified": False, "simulation_ready": False,
        "physically_calibrated": False,
        "dimension_crosscheck": (source_metadata or {}).get("dimension_crosscheck", {"status": "unverified"}),
        "topology_note": "Topology evaluated on official nontextured.ply; textured.obj duplicates UV seams.",
        "qualification_checks": {"raw_scan_loaded": True, "collision_parts_validated": False,
                                  "working_features_preserved": False},
        "physical_assumptions": {"com": "not measured; runtime must state approximation",
                                 "inertia": "not measured; runtime must state approximation",
                                 "friction": "not measured; runtime must state chosen coefficient",
                                 "rigidity": "rigid-body approximation"},
        "geometry_modifications": [],
    }


def decompose_scan(obj: Path, output_dir: Path, *, threshold: float = 0.001) -> dict:
    """Run one CoACD conversion. Caller enforces process timeout and CPU limits."""
    import coacd

    mesh = trimesh.load_mesh(obj, process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Source is not a watertight consistently wound solid; no silent remesh")
    parameters = {"threshold": threshold, "real_metric": True,
                  "preprocess_mode": "off", "resolution": 2000,
                  "mcts_nodes": 10, "mcts_iterations": 60, "mcts_max_depth": 3,
                  "pca": False, "merge": True, "decimate": False,
                  "extrude": False, "seed": 20261125}
    coacd.set_log_level("info")
    result = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **parameters)
    output_dir.mkdir(parents=True, exist_ok=True)
    parts, paths = [], []
    for index, (vertices, faces) in enumerate(result):
        part = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        path = output_dir / f"part_{index:03d}.obj"
        part.export(path, include_texture=False)
        parts.append(part)
        paths.append(path.resolve())
    return {"collision_objs": [str(p) for p in paths],
            "sha256s": {str(p): sha256(p) for p in paths},
            "coacd_version": importlib.metadata.version("coacd"),
            "parameters": parameters, "geometry_checks": validate_collision_parts(mesh, parts)}

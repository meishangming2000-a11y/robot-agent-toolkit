import io
import tarfile

import numpy as np
import pytest
import trimesh

from dexhand_agent.study_assets import (
    convex_union_clearance, inspect_mesh, load_asset_manifest, safe_extract_scan,
    validate_collision_parts, write_asset_manifest,
)


def archive_at(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, data, kind in members:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            entry.size = len(data) if kind == tarfile.REGTYPE else 0
            archive.addfile(entry, io.BytesIO(data) if entry.size else None)


@pytest.mark.parametrize("name,kind", [
    ("../escape.obj", tarfile.REGTYPE),
    ("/escape.obj", tarfile.REGTYPE),
    ("C:/escape.obj", tarfile.REGTYPE),
    ("031_spoon/google_16k/link.obj", tarfile.SYMTYPE),
    ("031_spoon/google_16k/link.obj", tarfile.LNKTYPE),
])
def test_extraction_rejects_paths_and_links_before_writing(tmp_path, name, kind):
    archive = tmp_path / "scan.tgz"
    archive_at(archive, [
        ("031_spoon/google_16k/textured.obj", b"v 0 0 0", tarfile.REGTYPE),
        (name, b"bad", kind),
    ])
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        safe_extract_scan(archive, target, "031_spoon")
    assert not list(target.rglob("*.obj"))


def test_extraction_only_copies_declared_scan_files(tmp_path):
    archive = tmp_path / "scan.tgz"
    archive_at(archive, [
        ("031_spoon/google_16k/textured.obj", b"v 0 0 0", tarfile.REGTYPE),
        ("031_spoon/google_16k/texture_map.png", b"png", tarfile.REGTYPE),
        ("031_spoon/google_16k/ignored.py", b"code", tarfile.REGTYPE),
    ])
    files = safe_extract_scan(archive, tmp_path / "target", "031_spoon")
    assert {p.name for p in files} == {"textured.obj", "texture_map.png"}
    assert not list((tmp_path / "target").rglob("*.py"))


def test_inspection_preserves_native_origin_and_units():
    mesh = trimesh.creation.box([0.02, 0.04, 0.2])
    mesh.apply_translation([0.1, -0.3, 0.05])
    before = mesh.vertices.copy()
    report = inspect_mesh(mesh)
    np.testing.assert_allclose(mesh.vertices, before)
    np.testing.assert_allclose(report["bbox_min_m"], [0.09, -0.32, -0.05])
    assert report["topology"]["watertight"]
    assert abs(report["pca_axes_native"][0][2]) == pytest.approx(1)
    np.testing.assert_allclose(report["pca_extents_m"], [0.2, 0.04, 0.02])


def test_single_hull_cannot_qualify_a_concave_scan():
    # Two offset solids form a U-shaped concavity that a single hull fills.
    pieces = [trimesh.creation.box([0.01, 0.04, 0.01]),
              trimesh.creation.box([0.01, 0.04, 0.01])]
    pieces[1].apply_translation([0.03, 0, 0])
    scan = trimesh.util.concatenate(pieces)
    report = validate_collision_parts(scan, [scan.convex_hull])
    assert not report["qualified"]
    assert not report["checks"]["concavity_not_replaced_by_single_hull"]


def test_collision_piece_validation_rejects_geometry_drift():
    scan = trimesh.creation.box([0.01, 0.04, 0.2])
    altered = scan.copy()
    altered.apply_translation([0.1, 0, 0])
    report = validate_collision_parts(scan, [altered])
    assert not report["qualified"]
    assert not report["checks"]["bbox_matches_within_0_5mm"]


def test_clearance_detects_gap_filled_by_one_hull():
    left = trimesh.creation.box([0.01, 0.04, 0.01])
    right = left.copy()
    right.apply_translation([0.03, 0, 0])
    point = np.array([[0.015, 0, 0]])
    assert convex_union_clearance([left, right], point)[0] == pytest.approx(0.01)
    filled = trimesh.util.concatenate([left, right]).convex_hull
    assert convex_union_clearance([filled], point)[0] <= 0


def test_cache_manifest_paths_are_relative_and_load_from_any_working_directory(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    visual = cache / "scan.obj"
    collision = cache / "part.obj"
    manifest_path = cache / "manifest.json"
    original = {"manifest_kind": "cache_manifest", "assets": {"item": {
        "visual_obj": str(visual), "texture_png": None,
        "collision_source_ply": str(cache / "source.ply"),
        "collision_objs": [str(collision)], "sha256s": {str(visual): "digest"},
        "collision_conversion": {"collision_objs": [str(collision)],
                                 "sha256s": {str(collision): "partdigest"}},
    }}}
    write_asset_manifest(manifest_path, original)
    import json
    stored = json.loads(manifest_path.read_text())
    assert stored["assets"]["item"]["visual_obj"] == "scan.obj"
    assert stored["assets"]["item"]["sha256s"] == {"scan.obj": "digest"}
    monkeypatch.chdir(tmp_path.parent)
    loaded = load_asset_manifest(manifest_path)
    assert loaded["assets"]["item"]["visual_obj"] == str(visual)
    assert loaded["assets"]["item"]["collision_conversion"]["collision_objs"] == [str(collision)]
    assert loaded["assets"]["item"]["collision_source_ply"] == str(cache / "source.ply")
    assert loaded["assets"]["item"]["texture_png"] is None
    # Serializing must not mutate the runtime's resolved object.
    assert original["assets"]["item"]["visual_obj"] == str(visual)


def test_source_catalog_is_not_mistaken_for_resolved_runtime_assets(tmp_path):
    from dexhand_agent.study_assets import write_json
    path = tmp_path / "catalog.json"
    write_json(path, {"manifest_kind": "source_catalog", "assets": {}})
    with pytest.raises(ValueError, match="cache manifest"):
        load_asset_manifest(path)

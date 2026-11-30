"""Prepare the five official YCB Google16k scans for the private value study."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dexhand_agent.study_assets import (
    MASS_KG, SOURCE_CATALOG, SOURCE_INDEX, decompose_scan, load_asset_manifest,
    prepare_raw_scan, write_asset_manifest, write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/public_scan_assets"))
    parser.add_argument("--manifest", type=Path, help="Cache manifest path (default: ROOT/manifest.json)")
    parser.add_argument("--objects", nargs="+", choices=list(MASS_KG), default=list(MASS_KG))
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--collision-timeout-s", type=float, default=600)
    parser.add_argument("--threshold-m", type=float, default=0.001)
    parser.add_argument("--worker-obj", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_obj:
        result = decompose_scan(args.worker_obj, args.worker_output, threshold=args.threshold_m)
        write_json(args.worker_output / "conversion.json", result)
        return 0
    root = args.root.resolve()
    args.manifest = args.manifest or root / "manifest.json"
    if args.manifest.resolve() == SOURCE_CATALOG:
        raise ValueError("The tracked source catalog cannot be used as a generated cache manifest")
    catalog = json.loads(SOURCE_CATALOG.read_text(encoding="utf-8"))
    manifest = load_asset_manifest(args.manifest) if args.manifest.exists() else {
        "schema_version": 2, "manifest_kind": "cache_manifest",
        "source_catalog": str(SOURCE_CATALOG),
        "source_index": SOURCE_INDEX, "license": "CC BY 4.0",
        "attribution": "YCB Object and Model Set; Berk Calli, Arjun Singh, Aaron Walsman, Siddhartha Srinivasa, Pieter Abbeel, Aaron Dollar",
        "assets": {}, "physics_calibrated": False,
    }
    manifest["packages"] = {x: importlib.metadata.version(x) for x in ("numpy", "trimesh", "scipy", "coacd", "Pillow")}
    manifest["environment"] = "Caller-selected Python; mesh package versions recorded above."
    for object_id in args.objects:
        if object_id not in manifest["assets"]:
            manifest["assets"][object_id] = prepare_raw_scan(object_id, root, catalog["assets"][object_id])
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_asset_manifest(args.manifest, manifest)
        print(f"Raw scan ready: {object_id}", flush=True)
    if args.raw_only:
        return 0
    for object_id in args.objects:
        asset = manifest["assets"][object_id]
        # Feature probes describe a particular set of convex pieces; a new
        # conversion must be reviewed even when an earlier cache was ready.
        asset["qualification_checks"]["working_features_preserved"] = False
        asset["qualified"] = asset["simulation_ready"] = False
        attempt = root / object_id / f"coacd_{time.time_ns()}"
        attempt.mkdir(parents=True)
        environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [sys.executable, str(Path(__file__).resolve()), "--worker-obj", asset["collision_source_ply"],
                   "--worker-output", str(attempt), "--threshold-m", str(args.threshold_m)]
        report = {"command": command, "timeout_s": args.collision_timeout_s, "threads_requested": 2}
        start = time.monotonic()
        with (attempt / "stdout.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            report.update({"pid": process.pid, "status": "running"})
            write_json(attempt / "attempt.json", report)
            try:
                report["returncode"] = process.wait(timeout=args.collision_timeout_s)
                report["status"] = "converted" if report["returncode"] == 0 else "failed"
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                report["status"] = "timeout"
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                report["status"] = "cancelled"
                report["elapsed_s"] = time.monotonic() - start
                write_json(attempt / "attempt.json", report)
                return 130
        report["elapsed_s"] = time.monotonic() - start
        write_json(attempt / "attempt.json", report)
        asset.setdefault("collision_attempts", []).append(str((attempt / "attempt.json").resolve()))
        if report["status"] == "converted":
            conversion = json.loads((attempt / "conversion.json").read_text(encoding="utf-8"))
            asset["collision_objs"] = conversion["collision_objs"]
            asset["sha256s"].update(conversion["sha256s"])
            asset["collision_conversion"] = conversion
            asset["qualification_checks"]["collision_parts_validated"] = conversion["geometry_checks"]["qualified"]
        # Working cavity/gap probes must be reviewed before asset qualification.
        asset["qualified"] = all(asset["qualification_checks"].values())
        asset["simulation_ready"] = asset["qualified"]
        asset["physically_calibrated"] = False
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_asset_manifest(args.manifest, manifest)
        print(f"Collision {report['status']}: {object_id} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

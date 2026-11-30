# Scanned-tool data

The registered tasks `scanned_screwdriver_v1` and `scanned_tweezers_v1` use
engineering feedback references, RGB/state/action recording, original task
qualification and independent fresh dynamics replay. The tweezers front view
is recorded at 384 × 384. Other task camera sizes keep their own defaults.
Physical profile values remain declared assumptions rather than calibration.

## Prepared assets and one demonstration

Raw screwdriver and tweezers scans and prepared caches are not bundled.
For the screwdriver, obtain the pinned official YCB044 archive and follow the
[rebuild recipe](../tools/scanned_screwdriver_recipe_v1.md). It produces a profile
that can be copied into a fresh asset-root directory. For tweezers, supply your
own correctly licensed, hash-pinned raw and conditioned STL inputs:

```sh
.venv/Scripts/python.exe -m pip install ".[scans]"
.venv/Scripts/python.exe tools/prepare_scanned_screwdriver.py --profile build/ycb044_rebuild_001/cache/profile.json --output build/scan_assets/screwdriver
.venv/Scripts/python.exe tools/condition_scanned_tweezers.py --raw inputs/093_raw.stl --output build/093_conditioned.stl
.venv/Scripts/python.exe tools/prepare_scanned_tweezers.py --raw inputs/093_raw.stl --conditioned build/093_conditioned.stl --output build/scan_assets/tweezers --nominal-length .120
```

Set `ROBOT_AGENT_SCAN_ASSET_ROOT` to the absolute path of `build/scan_assets`,
then collect and independently check a fresh episode:

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task scanned_tweezers_v1 --output runs/tweezers_scan_demo --max-decisions 1024 --max-control-steps 3000 --video
.venv/Scripts/python.exe tools/check_migration.py runs/tweezers_scan_demo
```

The default reference uses simulator-state feedback. These records describe
simulated tool use; they do not contain a trained robot policy.

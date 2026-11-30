# Screwdriver task

Task ID: `screwdriver`. The hand grasps a free screwdriver, engages a passive
slotted rotor, turns it under contact and withdraws. The scene is defined in
[screwdriver.py](../dexhand_agent/screwdriver.py); the
[evaluator](../dexhand_agent/screwdriver_evaluate.py) measures task progress.

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task screwdriver --output runs/screwdriver_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_demo
```

For the YCB mesh-based variant, use the [scanned-tool workflow](scanned-tool-data.md).

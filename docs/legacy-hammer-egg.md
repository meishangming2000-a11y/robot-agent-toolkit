# Hammer and egg task

Task ID: `legacy_hammer_egg`. A free 510 g hammer strikes a breakable egg.
The source egg geometry is stored in [source-egg.json](../assets/legacy_hammer/source-egg.json).
The runtime, fracture tracking and physical evaluator are in
[legacy_hammer_egg.py](../dexhand_agent/legacy_hammer_egg.py).

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task legacy_hammer_egg --output runs/hammer_egg_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/hammer_egg_demo
```

Only robot controls move the tool. Record contact, fracture, retention and
quality measurements together with actions and images.

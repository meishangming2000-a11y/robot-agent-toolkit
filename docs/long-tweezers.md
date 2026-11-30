# Long spring tweezers

Task ID: `long_tweezers_transfer`. The tool has a passive spring hinge and separate
working tips. The task picks up a passive object, carries it and releases it
while the hand retains the tool. See the [runtime](../dexhand_agent/long_tweezers.py)
and [evaluator](../dexhand_agent/long_tweezers_evaluate.py) for exact measurements.

Use `python -m dexhand_agent.migration_collection --task long_tweezers_transfer --output runs/long_tweezers_demo --video`,
then `python tools/check_migration.py runs/long_tweezers_demo`.
The mesh-based task has a separate [asset workflow](scanned-tool-data.md).

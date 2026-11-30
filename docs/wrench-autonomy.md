# Online wrench operation

Follow the [coding-agent guide](../.agents/skills/dexhand-tool-use/SKILL.md).
Fresh requests provide images, measured state, action bounds and the exact reply
path. Choose each action after reading its current request.

The supplied experience records and pose/withdrawal programs can be provided
explicitly. These engineering resources are separate from an agent's online
decisions. Recorded actions, local program calls and physical outcomes retain
their own counts. Audit tools include [audit_wrench_autonomy.py](../tools/audit_wrench_autonomy.py)
and [audit_native_skill.py](../tools/audit_native_skill.py).

The [wrench contract](wrench-contract.md) defines physical success. Freeze the
declared source and inputs before evaluating a run; save failed attempts.

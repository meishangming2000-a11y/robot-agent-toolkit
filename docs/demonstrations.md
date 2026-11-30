# Actions and demonstration data

## Coding-agent interface

Follow the [agent guide](../.agents/skills/dexhand-tool-use/SKILL.md). Each request
contains a task goal, measured state, action schema and fresh images. A reply
names the exact request and one bounded action. The runtime records actual
execution and evaluates physical outcomes separately.

## Engineering reference data

```sh
.venv/Scripts/python.exe tools/collect_learning_data.py --task all --seed 0 --output runs/reference_data
.venv/Scripts/python.exe tools/check_learning_data.py --episode runs/reference_data/wrench_turn --output runs/reference_data/wrench_integrity.json
```

The collector saves synchronized RGB, qpos, qvel, controls, integration state,
action boundaries, a model and a manifest. The checker verifies hashes,
alignment and physical continuation. Its integrity result is separate from
task quality. Use a new output directory for every collection.

The [migration collector](scanned-tool-data.md) also records applied controls
at 20 Hz and physical measurements at 500 Hz, with fresh replay and task
qualification. Reference controllers are engineering programs. Student-facing
RGB and proprioception are distinguishable from full simulator state used by
the reference. A split label alone does not establish generalization.

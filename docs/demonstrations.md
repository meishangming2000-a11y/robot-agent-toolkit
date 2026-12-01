# Collect and read demonstration data

[中文](demonstrations.zh-CN.md) · [Documentation](index.md)

This guide records a built-in engineering controller, then checks the saved
episode in a fresh physical replay. Start with the screwdriver; its scene ships
with the project and uses the public robot assets prepared by quickstart.

## Collect one screwdriver demonstration

Complete [quickstart](getting-started.md) first. From the repository root, use
the generated environment:

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task screwdriver --output runs/screwdriver_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_demo --output runs/screwdriver_check.json
```

On macOS/Linux, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.
Both the episode directory and the check report must be new paths. Choose new
names for another attempt.

The first command records a reference demonstration. The second checks hashes,
data alignment, task qualification and fresh dynamics replay. Inspect its JSON
report and exit status; the final `accepted` field combines those checks.

## What the episode contains

```text
runs/screwdriver_demo/
├── manifest.json     # schema, file hashes, source versions and outcome
├── images/           # original student-view RGB images
├── chunks/           # bounded NPZ archives of aligned rows
├── model.mjb         # the compiled model used by this episode
├── validation.json   # collection-time data validation
├── audit/            # physical samples, original controls and replay evidence
└── episode.mp4       # preview when --video is supplied
```

The schema lists joint and actuator names in order. Keep the manifest, model,
images, chunks and audit files together when moving an episode.

### Read the student-facing rows

```python
from dexhand_agent.vla_data import iter_episode_rows

row = next(iter_episode_rows("runs/screwdriver_demo"))
print(row["image"].shape)
print(row["state"].shape, row["action"].shape)
print(row["instruction"])
```

The reader validates the recording before yielding rows. This example inspects
the data; selecting training episodes also requires an accepted outcome and the
intended training split.

| Field | Meaning |
| --- | --- |
| `image` | RGB image observed before the action, as a `uint8` array |
| `state` | 31 robot joint positions in radians; order is in `schema.joint_names` |
| `action` | 27 absolute actuator targets, exposed as `float32`; order is in `schema.actuator_names` |
| `time_s`, `dt` | Observation time and control interval in seconds |
| `task`, `instruction` | Task ID and language goal |

For this collector, one action lasts 50 ms: 20 control rows per second, with
25 physics ticks at 500 Hz per complete row. The original archives retain
control precision and tick records for audit. Image dimensions come from the
episode's `image_shape`; do not assume one camera size across all tasks.

Joint positions and actuator targets have different orders and dimensions.
Coupled hand actuators also have their own target semantics. Use the manifest
and task implementation rather than treating the action as a joint-position delta.

Simulator truth, contacts, controller memory and evaluation fields are audit or
teacher information. The reader exposes the student fields above separately;
loading every array from an NPZ archive would mix these roles.

## Collect a bounded batch

Request two accepted screwdriver episodes, with at most four attempts:

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_batch --task screwdriver --output runs/screwdriver_train --count 2 --max-attempts 4 --split train --video-first
```

The batch stops at the target or attempt limit. `index.json` records every
attempt, including rejected and failed ones. The process exits successfully only
when the accepted target is reached.

```text
runs/screwdriver_train/
├── index.json
└── attempts/
    ├── 000000/
    └── ...
```

Each index entry identifies its episode directory. Independently check an
attempt with the same checker:

```sh
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_train/attempts/000000 --output runs/screwdriver_train_check_000000.json
```

Use a separate batch directory and `--split validation` for validation records.
Seeds identify resets; geometric variation requires task-supported explicit
perturbations supplied with `--cases`. A different seed or split label alone
does not establish a new scene or a generalization result.

## The quickstart tasks have another recording format

For the three original tasks, the synchronized collector keeps detailed
runtime and action-boundary records:

```sh
.venv/Scripts/python.exe tools/collect_learning_data.py --task wrench_turn --seed 0 --output runs/reference_data
.venv/Scripts/python.exe tools/check_learning_data.py --episode runs/reference_data/wrench_turn --output runs/reference_data/wrench_integrity.json
```

This writes `samples.npz` and a manifest under `runs/reference_data/wrench_turn`.
Its arrays include RGB, measured qpos/qvel, controls, integration state and
per-tick control alignment. Full qpos/qvel and integration state include object
truth; they are identified as privileged teacher data in the manifest.
Use this format's own checker. Its `accepted` field reports recording integrity;
read the recorded task outcome separately.

## Coding-agent records and asset preparation

Online agent runs save fresh requests, views, high-level actions and execution
results at decision boundaries. The [agent guide](agent-guide.md) explains that
workflow. Those records and the dense collector rows describe different action
and timing interfaces.

[Tool tasks](index.md#tool-tasks) list the other collection entrypoints.
Mesh-based screwdriver and tweezers tasks have a separate
[scan asset preparation guide](scanned-tool-data.md).

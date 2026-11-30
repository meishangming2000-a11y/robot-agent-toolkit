# Robot Agent Demo

Let a coding agent operate a simulated robot arm and dexterous hand, use tools, and save replayable demonstrations.

Built with MuJoCo, a Panda arm and Shadow Hand, the project provides an action interface, built-in demos, data recording and physical outcome checks.

[中文](README.zh-CN.md) · [Agent guide](.agents/skills/dexhand-tool-use/SKILL.md) · [Data interface](docs/demonstrations.md)

![Simulated robot tool-use examples](media/toolkit.png)

## What you can do

- Give a coding agent images and robot state so it can choose grasping, movement and tool actions.
- Run built-in reference controllers to watch complete tasks.
- Save RGB, state, actions and measured results, with videos and reports.
- Replay recorded actions and check the outcome.

| Tool | Example operations |
| --- | --- |
| Hammer | Press a button or strike an egg |
| Screwdriver | Turn a slotted rotor and withdraw |
| Tweezers | Pick up, transfer and release a small object |
| Wrench | Turn a nut, re-engage and turn again |

## Quickstart

Use Python 3.12 and working OpenGL. Windows is the tested platform. From the repository directory:

```sh
python quickstart.py --task all
```

This creates `.venv`, installs dependencies, downloads pinned public robot models, and runs the hammer, wrench and tweezers built-in demos. It produces an HTML report with videos.

Once the environment is ready, collect a screwdriver demonstration and independently replay it. Use a new output directory each time:

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task screwdriver --output runs/screwdriver_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/screwdriver_demo
```

On macOS/Linux, use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

## Use a coding agent

Open the repository in your coding agent and give it a goal such as:

```text
Read .agents/skills/dexhand-tool-use/SKILL.md and complete one wrench_turn demonstration.
Inspect each fresh observation before choosing an action. Save the video, action record and task result.
```

## Docs and license

[Task descriptions](docs/task-contract.md) · [Actions and data](docs/demonstrations.md) · [Robot asset provenance](docs/robot-provenance.md) · [Contributing](CONTRIBUTING.md)

Original code and documentation use the [MIT License](LICENSE). Public robot models are downloaded at a pinned revision and retain their [third-party licenses and attribution](THIRD_PARTY_NOTICES.md).

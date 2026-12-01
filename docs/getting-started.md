# Run your first tool demo

[中文](getting-started.zh-CN.md) · [Documentation](index.md)

This walkthrough runs the built-in wrench controller. You will get a video and
an HTML report before setting up online agent operation.

## 1. Prepare your environment

Install Git and **Python 3.12**, then check the Python selected by your terminal:

```sh
python --version
```

Use a desktop with working OpenGL. Windows is the tested desktop platform.
The first run needs internet access for Python dependencies and approximately
36 MB of pinned public robot assets. Subsequent runs reuse the environment and
verified assets.

On Windows, if `python` selects another version, use `py -3.12` in the quickstart
command below. On macOS/Linux, use your Python 3.12 command, such as `python3.12`.

## 2. Download the project and run a demo

```sh
git clone https://github.com/meishangming2000-a11y/robot-agent-toolkit.git
cd robot-agent-toolkit
python quickstart.py --task wrench_turn
```

Quickstart creates `.venv`, installs the project and video dependencies, checks
the robot model files and runs the reference controller. It prints progress in
the terminal, followed by a line beginning with `Report:`.

No coding-agent account is needed for this built-in controller. To have your
agent make the decisions, continue with the [agent walkthrough](agent-guide.md).

## 3. Open the report

Open the exact `Report:` path in a browser. Each run gets a unique directory:

```text
runs/quickstart-<timestamp>-<id>/
├── report.html       # video and measured task result
├── episode.mp4       # recorded simulation
├── summary.json      # measured task outcome
└── steps/            # observations, actions and execution results
```

Use the report to inspect the wrench operation and the measured result. The
terminal exit code also reflects whether the reference finished successfully.

These files review a tool-use run. For a synchronized image/state/action dataset,
follow the separate [data collection walkthrough](demonstrations.md).

## Try the other demos

From the same repository directory:

```sh
python quickstart.py --task hammer_button
python quickstart.py --task tweezers_transfer
python quickstart.py --task all
```

`all` runs the three quickstart tasks and prints the combined report path. The
individual reports sit in task subdirectories. [Other tool tasks](index.md#tool-tasks)
have their own collection commands.

Quickstart creates a fresh output directory by default. When supplying
`--output`, choose a new path so previous recordings remain available.

## Use the project environment for later commands

Quickstart sets up the environment automatically. For tools run afterward, use
its Python executable from the repository root:

| Platform | Project Python |
| --- | --- |
| Windows | `.venv/Scripts/python.exe` |
| macOS/Linux | `.venv/bin/python` |

The data and task guides show the Windows path; replace it with `.venv/bin/python`
on macOS/Linux. Keep using the same environment for collection and checks.

For a Linux machine without a desktop, the [CI rendering setup](../.github/workflows/checks.yml)
shows the OSMesa system package and `MUJOCO_GL=osmesa` configuration used by the
headless rendering check.

Next: [let your agent operate](agent-guide.md), [collect data](demonstrations.md)
or [choose a task](index.md#tool-tasks).

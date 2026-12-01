# Robot Agent Toolkit

Let a coding agent operate a simulated robot arm and dexterous hand, use tools, and save replayable demonstrations.

Built with MuJoCo, a Panda arm and Shadow Hand. Start with a built-in demo, let your agent choose actions, or collect images and controls for a data workflow.

[Quickstart](#quickstart) · [Agent guide](docs/agent-guide.md) · [Data guide](docs/demonstrations.md) · [中文](README.zh-CN.md)

[![Checks](https://github.com/meishangming2000-a11y/robot-agent-toolkit/actions/workflows/checks.yml/badge.svg)](https://github.com/meishangming2000-a11y/robot-agent-toolkit/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Panda and Shadow Hand holding a wrench against a nut in simulation](media/wrench-reference.png)

*Built-in wrench demo, operated by the reference controller. [Image source](media/toolkit-sources.json).*

<details>
<summary>More tool-use examples</summary>

![Hammer, wrench and spring-forceps examples, with controller sources labelled](media/toolkit.png)

The hammer frame comes from an online coding-agent run; the wrench and forceps frames use reference controllers. [Browse the tasks](docs/index.md#tool-tasks).

</details>

## What you can do

- **Run a demo.** Watch a supplied controller complete a tool task.
- **Use your coding agent.** Give it images and measured robot state so it can choose actions.
- **Record and check data.** Save images, state, actions and task results, then replay recorded controls.

## Quickstart

Use **Python 3.12**, Git and a working OpenGL environment. Windows is the tested desktop platform.

```sh
git clone https://github.com/meishangming2000-a11y/robot-agent-toolkit.git
cd robot-agent-toolkit
python quickstart.py --task wrench_turn
```

The first run creates `.venv`, installs dependencies and downloads the pinned public robot models. It then runs the built-in wrench controller; no model account is needed for this demo.

Open the `Report:` path printed in your terminal to see the video and task result. Runs are saved in a new directory under `runs/` each time.

[First-run walkthrough](docs/getting-started.md) · [Run all three built-in demos](docs/getting-started.md#try-the-other-demos)

## Use a coding agent

After quickstart, open this repository in Codex and give it a goal:

```text
Read .agents/skills/dexhand-tool-use/SKILL.md and complete one wrench_turn demonstration.
Inspect each fresh observation before choosing an action.
Save the video, action record and measured task result.
```

The agent reads images and simulator state, chooses actions and inspects the result. The runtime records its decisions and any local control programs it invokes.

[Follow the agent walkthrough](docs/agent-guide.md).

## Collect demonstration data

For an image/state/action recording, start with the [screwdriver data example](docs/demonstrations.md#collect-one-screwdriver-demonstration). It includes the collection command, an independent replay check and a small Python reading example.

The [data guide](docs/demonstrations.md) also covers bounded batches, saved files and the distinction between student inputs and simulator audit data.

## Explore the tasks

| Tool | Example operations | Guide |
| --- | --- | --- |
| Hammer | Press a button; strike an egg | [Hammer tasks](docs/index.md#hammer) |
| Screwdriver | Turn a slotted rotor and withdraw | [Screwdriver](docs/screwdriver.md) |
| Tweezers | Pick up, transfer and release a small object | [Tweezers tasks](docs/index.md#tweezers) |
| Wrench | Turn a nut; re-engage for a second turn | [Wrench tasks](docs/index.md#wrench) |

## Docs and license

[Documentation](docs/index.md) · [Ask a question or report an issue](https://github.com/meishangming2000-a11y/robot-agent-toolkit/issues) · [Contributing](CONTRIBUTING.md)

Original code and documentation use the [MIT License](LICENSE). Downloaded robot and tool assets retain their [third-party licenses and attribution](THIRD_PARTY_NOTICES.md).

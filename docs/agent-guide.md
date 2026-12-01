# Let your coding agent operate a tool

[中文](agent-guide.zh-CN.md) · [Documentation](index.md)

In this workflow, your coding agent reads the current observation, chooses a
robot action and checks the result. It uses your existing Codex setup.

## Prepare once

Complete the [first-run walkthrough](getting-started.md), then open the repository
in Codex. Quickstart provides the project environment, robot assets and a
reference run you can inspect.

## Give the agent a goal

Use this prompt for the supplied wrench workflow:

```text
Read .agents/skills/dexhand-tool-use/SKILL.md and complete one wrench_turn demonstration.
Follow its wrench workflow and use a new run directory.
Inspect each fresh observation and both images before choosing the next action.
Continue until the episode ends. Return the video, measured task result and action record.
Report online decisions and invoked local control programs separately.
```

The [agent skill](../.agents/skills/dexhand-tool-use/SKILL.md) contains the launch
command, supplied experience and decision loop. It is the procedural reference;
you do not need to copy its full runtime instructions into your prompt.

## What happens during the run

1. The runtime provides a fresh goal, two image views, measured state and the allowed actions.
2. The agent inspects the observation and submits an action for that request.
3. The simulator executes it, records the result and provides the next observation.
4. Physical measurements determine the task result. The agent saves the final recording for review.

The simulator pauses while the agent deliberates. Available observations include
simulator geometry and contacts as well as RGB and joint state. The wrench
workflow can invoke supplied local control programs; the run keeps their actions
separate from the agent's online decisions.

## Inspect what was saved

| File or directory | Use it to |
| --- | --- |
| `report.html`, `episode.mp4` | Watch the run and review the task result |
| `steps/` | Inspect the observation, chosen action and actual result at each boundary |
| `summary.json`, `samples.jsonl` | Read the measured result and physical trace |
| `metadata.json`, `experience.json` | Identify the run's sources and reusable experience |

The [wrench operation notes](wrench-autonomy.md) link the physical and action-trace
audits. Keep the run directory intact so those checks can use its recorded sources.

## Choose another task

The agent entrypoint also supports `hammer_button` and `tweezers_transfer`.
Give the intended task ID and let the skill select its physical contract. Use
the detailed wrench prompt above for the published wrench workflow.

For synchronized image/state/action samples, use the [data collector](demonstrations.md).
It records applied controls at their own cadence; the agent's high-level
decision boundaries describe a different kind of record.

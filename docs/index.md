# Documentation

[中文](index.zh-CN.md) · [Project home](../README.md)

Choose the guide that matches what you want to do.

| Your goal | Start here | What you will get |
| --- | --- | --- |
| See the robot use a tool | [First run](getting-started.md) | A local demo, video and HTML report |
| Let a coding agent choose actions | [Agent walkthrough](agent-guide.md) | Recorded observations, decisions and task results |
| Collect image/state/action data | [Data guide](demonstrations.md) | A recorded episode, manifest and replay check |
| Run several collection attempts | [Bounded batches](demonstrations.md#collect-a-bounded-batch) | An index containing every attempt and its result |
| Understand physical checks | [Checking a run](validation.md) | The appropriate checker and task contract |
| Add or change a task | [Contributing](../CONTRIBUTING.md) | Setup, tests and the task components to provide |

## Tool tasks

Quickstart includes three tasks: `hammer_button`, `wrench_turn` and `tweezers_transfer`.
They also have coding-agent entrypoints. Additional tool tasks use the migration
collector described in the [data guide](demonstrations.md). These are separate
task IDs with their own scenes and checks.

### Hammer

- **Press a spring button** — `hammer_button`. The hand picks up a hammer, presses the button while holding it, then withdraws. [Physical task contract](task-contract.md).
- **Strike an egg** — `legacy_hammer_egg`. A held hammer strikes a breakable egg. [Collection command and task description](legacy-hammer-egg.md).

### Screwdriver

- **Turn a slotted rotor** — `screwdriver`. Grasp the screwdriver, engage the rotor, turn it and withdraw. [Collection command and task description](screwdriver.md).

### Tweezers

- **Transfer a small object** — `tweezers_transfer`. The built-in spring-forceps task used by quickstart. [Physical task contract](tweezers-contract.md).
- **Use long spring tweezers** — `long_tweezers_transfer`. Pick up, carry and release an object while retaining the tool. [Collection command and task description](long-tweezers.md).

### Wrench

- **Turn a nut** — `wrench_turn`. The built-in socket-wrench task used by quickstart. [Physical task contract](wrench-contract.md) · [Online operation](wrench-autonomy.md).
- **Re-engage and turn again** — `two_pass_wrench`. Use an adjustable wrench for two turns. [Collection command and task description](two-pass-wrench.md).

## Data and implementation references

- [Actions and demonstration data](demonstrations.md): collection, files, timing and reading an episode.
- [Agent skill](../.agents/skills/dexhand-tool-use/SKILL.md): the runtime procedure, observation/action exchange and recording rules.
- [Checking a run](validation.md): data checks and independent physical replay.
- [Robot model provenance](robot-provenance.md) and [third-party notices](../THIRD_PARTY_NOTICES.md): asset versions, licenses and attribution.
- [Scanned-tool workflow](scanned-tool-data.md): prepare separately supplied scan assets for the mesh-based tasks.

For help, [open an issue](https://github.com/meishangming2000-a11y/robot-agent-toolkit/issues)
with the task ID, command, Python version and relevant terminal output.

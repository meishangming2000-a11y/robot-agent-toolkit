# Generic tool-use workflow

Read the current task, action schema, observation fields and named actuator limits.
Use only the episode material and the declared runtime. Begin from fresh state
and named geometric/contact observations. Record what you intend to change and
what observation will confirm it. Keep reasoning tied to the current episode.

Identify a tool's graspable area, working area, nearby supports and the target.
Treat visual alignment as a proposal: verify contact, separation and motion in
the declared measurements. Use object-relative or tool-relative frames when
comparing approach, contact, transport and withdrawal. Recheck those relations
after motion; an old frame can become stale when a tool rotates.

Use the named actuator interface to make bounded movements. Inspect a fresh
observation in a read-only call, wait for its response, and then issue an action
in a separate call. A locally computed feedback program may translate an online
decision into bounded controls only within the same declared allowance as the
other study arm; log it as assistance. Do not describe an offline reference or
replay as an online decision.

Check whether the robot has actual tool contact and whether the tool remains
supported by a fixture. Compare pose and contact over time to distinguish a
retained tool from a tool that is resting, slipping or falling. Before advancing
to a new phase, check the physical condition the current phase was meant to
establish. During interaction verify that the intended working area contacts the
target and that the robot has not contacted the target directly. After release,
verify the target's required support and stability, the tool's clearance, and
continued retention while withdrawing.

When an action is rejected, inspect the reported reason and current state before
choosing another action. When progress fails, describe the observed cause and
make only a bounded correction justified by that evidence. Include unsuccessful
commands, rejected commands and assistance in the episode record. Stop within
the declared budgets and report the observed outcome honestly.

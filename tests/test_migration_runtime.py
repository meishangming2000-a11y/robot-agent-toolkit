"""New physics hooks must retain the existing named robot/control behavior."""
import numpy as np

from dexhand_agent.runtime import HandRuntime


def test_task_physics_hook_runs_during_settle_and_every_executed_tick():
    class CountingRuntime(HandRuntime):
        def __init__(self):
            self.ticks = 0
            super().__init__()

        def _physics_step(self):
            self.ticks += 1
            super()._physics_step()

    runtime = CountingRuntime()
    try:
        assert runtime.ticks == 500
        runtime.execute({'operation': 'hold', 'duration_s': .02})
        assert runtime.ticks == 510
        assert len(runtime.robot_observation()['joints_rad']) == 31
        assert len(runtime.actuator_ids) == 27
    finally:
        runtime.close()


def test_alternate_ik_seed_only_changes_scratch_state():
    runtime = HandRuntime()
    try:
        before = runtime.data.qpos.copy()
        observation = runtime.robot_observation()
        target = runtime._ik(np.array(observation['palm_position_m']),
                             np.array(observation['palm_quat_wxyz']),
                             runtime.data.ctrl.copy(), seed=before[runtime.arm_qadr])
        np.testing.assert_allclose(target, before[runtime.arm_qadr], atol=.001)
        np.testing.assert_array_equal(runtime.data.qpos, before)
        assert runtime.max_palm_translation_speed_m_s == .18
    finally:
        runtime.close()

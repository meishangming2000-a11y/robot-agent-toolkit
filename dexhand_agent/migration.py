"""Private migration collection: 20 Hz held targets, actual 500 Hz dynamics."""

import math
import sys

import mujoco
import numpy as np

from .runtime import InvalidAction


class FixedRateAdapter:
    def __init__(self, runtime, evaluator, *, width=256, height=256):
        self.runtime, self.evaluator = runtime, evaluator
        self.model, self.data = runtime.model, runtime.data
        self.width, self.height = width, height
        if not np.isclose(self.model.opt.timestep, .002, rtol=0, atol=1e-12):
            raise ValueError('Migration requires 500 Hz physics')
        names = list(runtime.robot_observation()['joints_rad'])
        actuators = list(runtime.actuator_ids)
        if len(names) != 31 or len(actuators) != 27 or self.model.nu != 27:
            raise ValueError('Migration requires 31 robot joints and 27 actuators')
        self._qadr = np.array([self.model.joint(name).qposadr[0] for name in names])
        self.schema = {'robot_id': 'public_panda_shadow', 'joint_names': names,
            'actuator_names': actuators, 'actuator_ctrlrange': self.model.actuator_ctrlrange.tolist(),
            'control_hz': 20, 'physics_hz': 500, 'ticks_per_action': 25,
            'action_semantics': 'absolute_original_actuator_targets', 'state_units': 'rad'}
        self.on_tick = None
        self.physics_ticks = 0
        self.sampled_ticks = self.retained_ticks = 0
        self.time_advance_complete = True
        self.peak_force_n = 0.
        self.max_penetration_m = 0.
        self.quality_complete = True

    def observe_student(self):
        return {'observation.images.front': self.runtime.render('front', width=self.width, height=self.height),
                'observation.state': self.data.qpos[self._qadr].astype(np.float32, copy=True)}

    def macro_controls(self, action):
        operation, duration, target = self.runtime._validate(action)
        if operation == 'finish':
            return []
        count = max(1, math.ceil(duration*20-1e-9))
        before = self.data.ctrl.copy()
        result = []
        for i in range(count):
            if i == count-1:
                result.append(target.copy())
                continue
            fraction = (i+1)/count
            fraction = fraction*fraction*(3-2*fraction)
            result.append(before+fraction*(target-before))
        return result

    def step(self, action):
        target = np.asarray(action, dtype=np.float64)
        bounds = self.model.actuator_ctrlrange
        if (target.shape != (27,) or not np.isfinite(target).all()
                or np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1])):
            raise InvalidAction('Expected 27 finite targets within original actuator ranges')
        self.data.ctrl[:] = target
        try:
            for _ in range(25):
                before = float(self.data.time)
                try:
                    self.runtime._physics_step()
                finally:
                    elapsed = float(self.data.time)-before
                    advanced = math.isfinite(elapsed) and abs(elapsed-.002) <= 1e-8
                    if advanced:
                        self.physics_ticks += 1
                    elif not math.isfinite(elapsed) or abs(elapsed) > 1e-8:
                        self.time_advance_complete = False
                if not advanced:
                    raise RuntimeError('Physics step did not advance exactly 2 ms')
                mujoco.mj_forward(self.model, self.data)
                if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                    raise RuntimeError('Non-finite physical state')
                sample = self.runtime.physical_sample()
                self.sampled_ticks += 1
                for key in ('max_contact_force_n', 'max_penetration_m'):
                    self.quality_complete &= key in sample and math.isfinite(sample[key])
                self.peak_force_n = max(self.peak_force_n, sample.get('max_contact_force_n', float('inf')))
                self.max_penetration_m = max(self.max_penetration_m, sample.get('max_penetration_m', float('inf')))
                if self.on_tick is not None:
                    try:
                        self.on_tick(sample)
                    except Exception as observer_error:
                        # The available physical sample still belongs to E on observer abort.
                        try:
                            self.evaluator.update(sample)
                        except Exception as evaluation_error:
                            observer_error.add_note('Evaluator update also failed: '+str(evaluation_error))
                        raise
                    self.retained_ticks += 1
                self.evaluator.update(sample)
        except Exception:
            self.quality_complete = False
            raise
        self.runtime.last_result = {'status': 'completed', 'time_s': float(self.data.time)}
        return dict(self.runtime.last_result)

    def close(self):
        self.runtime.close()


def replay_controls(make_adapter, actions, endpoints, *, atol=1e-8):
    """Start once from reset, integrate all controls, compare measured endpoints.

    Never restore recorded frames or object poses. A successful dynamics replay
    alone does not imply that either trajectory completed the physical task.
    """
    adapter = make_adapter()
    maximum, first = 0., None
    try:
        if len(actions) != len(endpoints):
            raise ValueError('Replay action/endpoint lengths differ')
        for i, (action, expected) in enumerate(zip(actions, endpoints)):
            adapter.step(action)
            measured = np.r_[adapter.data.qpos, adapter.data.qvel]
            expected = np.asarray(expected)
            if measured.shape != expected.shape:
                raise ValueError('Replay endpoint shape differs')
            error = float(np.max(np.abs(measured-expected)))
            if not math.isfinite(error):
                raise ValueError('Non-finite replay endpoint')
            maximum = max(maximum, error)
            if error > atol and first is None:
                first = i
        return {'verified': first is None and bool(actions), 'control_rows': len(actions),
                'actual_physics_ticks': adapter.physics_ticks, 'max_state_error': maximum,
                'atol': atol, 'first_mismatch_row': first,
                'evaluation': adapter.evaluator.summary(),
                'method': 'one reset followed by complete held-control dynamics integration'}
    finally:
        primary = sys.exc_info()[1]
        try:
            adapter.close()
        except Exception as exc:
            if primary is None:
                raise
            primary.add_note(f'Replay close failed: {type(exc).__name__}: {exc}')

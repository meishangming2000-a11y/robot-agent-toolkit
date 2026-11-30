import math
import unittest

import numpy as np

from dexhand_agent.screwdriver import ScrewdriverRuntime, SCREWDRIVER_SPEC
from dexhand_agent.screwdriver_evaluate import ScrewdriverEvaluator
from dexhand_agent.screwdriver_reference import ScrewdriverReference


def sample(t, deg=0, **changes):
    row = dict(time_s=t, screwdriver_pos_m=[0, 0, .3], thumb_force_n=.3,
               finger_force_n=.3, support_force_n=0., tool_rotor_force_n=1.,
               tip_contact_force_n=.3, tip_axial_force_n=.2, robot_rotor_force_n=0.,
               rotor_angle_rad=-math.radians(deg), tip_clearance_m=0.,
               idle_angle_rad=0., brake_torque_nm=.003, max_contact_force_n=1.,
               max_penetration_m=.0001)
    row.update(changes)
    return row


class ScrewdriverContractTests(unittest.TestCase):
    def test_original_model_and_robot_contract(self):
        runtime = ScrewdriverRuntime()
        try:
            self.assertAlmostEqual(runtime.model.body('screwdriver').mass[0], .097)
            self.assertEqual(len(runtime.robot_observation()['joints_rad']), 31)
            self.assertEqual(runtime.model.nu, 27)
            self.assertAlmostEqual(runtime.model.dof_frictionloss[runtime.model.joint('rotor_hinge').dofadr[0]], .003)
            self.assertEqual(SCREWDRIVER_SPEC['tip_local_m'], [0., .145, 0.])
            self.assertEqual(runtime.model.neq, 0)
            # Numbers from the original preflight.json, including its cylinder
            # approximation for blade inertia (not newly inferred box inertia).
            self.assertAlmostEqual(runtime.model.body('screwdriver').ipos[1], .031237113402061856)
            self.assertAlmostEqual(runtime.model.body('screwdriver').inertia[0], .0002645647963917526)
            self.assertAlmostEqual(runtime.model.body('screwdriver').inertia[1], .0000040765)
            self.assertEqual(runtime.model.body('rotor').jntnum[0], 1)
        finally:
            runtime.close()

    def test_full_physical_gates_and_signed_net(self):
        evaluator = ScrewdriverEvaluator(.242)
        for i in range(301):
            evaluator.update(sample(i*.002, 0, tool_rotor_force_n=0., tip_contact_force_n=0.))
        for i in range(1, 601):
            evaluator.update(sample(.6+i*.002, i*.105))
        for i in range(1, 601):
            evaluator.update(sample(1.8+i*.002, 63., tool_rotor_force_n=0.,
                                    tip_contact_force_n=0., tip_clearance_m=.03))
        self.assertTrue(evaluator.summary()['success'])

    def test_peak_and_forward_ratchet_cannot_substitute_for_signed_net(self):
        evaluator = ScrewdriverEvaluator(.242)
        for i, angle in enumerate([0, 35, 0, 35, 0, 35, 65, 0]):
            evaluator.update(sample(i*.002, angle))
        self.assertLess(evaluator.summary()['contact_qualified_net_deg'], 60)
        self.assertFalse(evaluator.summary()['success'])

    def test_air_rotation_does_not_count_as_loaded_motion(self):
        evaluator = ScrewdriverEvaluator(.242)
        evaluator.update(sample(0, 0))
        evaluator.update(sample(.002, 65, tip_contact_force_n=0.))
        evaluator.update(sample(.004, 65))
        self.assertEqual(evaluator.summary()['contact_qualified_net_deg'], 0)

    def test_wrong_tool_contact_or_robot_contact_fails(self):
        evaluator = ScrewdriverEvaluator(.242)
        evaluator.update(sample(0, 0, robot_rotor_force_n=.02))
        self.assertTrue(evaluator.summary()['direct_robot_contact'])

    def test_missing_physics_samples_cannot_prove_continuous_hold_or_advance(self):
        evaluator = ScrewdriverEvaluator(.242)
        evaluator.update(sample(0, 0))
        evaluator.update(sample(2, 65, tip_clearance_m=.03))
        evaluator.update(sample(4, 65, tip_clearance_m=.03, tool_rotor_force_n=0., tip_contact_force_n=0.))
        evaluator.update(sample(6, 65, tip_clearance_m=.03, tool_rotor_force_n=0., tip_contact_force_n=0.))
        self.assertEqual(evaluator.summary()['unsupported_grip_span_s'], 0)
        self.assertEqual(evaluator.summary()['withdrawn_hold_span_s'], 0)
        self.assertEqual(evaluator.summary()['contact_qualified_net_deg'], 0)

    def test_reverse_contact_rotation_is_subtracted(self):
        evaluator = ScrewdriverEvaluator(.242)
        for i, deg in enumerate([0, 30, 65, 25]):
            evaluator.update(sample(i*.002, deg))
        self.assertAlmostEqual(evaluator.summary()['contact_qualified_net_deg'], 25.)

    def test_perturbation_moves_only_tool_and_rack(self):
        nominal = ScrewdriverRuntime()
        perturbed = ScrewdriverRuntime(perturbation={'dx_m': .005, 'dy_m': -.005, 'yaw_deg': 3.})
        try:
            self.assertEqual(nominal.model.body('rotor').pos.tolist(), perturbed.model.body('rotor').pos.tolist())
            for body in ('screwdriver', 'screwdriver_rack'):
                self.assertAlmostEqual(perturbed.model.body(body).pos[0]-nominal.model.body(body).pos[0], .005)
                self.assertAlmostEqual(perturbed.model.body(body).pos[1]-nominal.model.body(body).pos[1], -.005)
            self.assertEqual(nominal.model.ntendon, 4)
        finally:
            nominal.close()
            perturbed.close()

    def test_reference_grasp_follows_observed_initial_yaw(self):
        def observation(deg):
            half = math.radians(deg-90)/2
            return {'tool': {'position_m': [.53, -.13, .242],
                             'quat_wxyz': [math.cos(half), 0, 0, math.sin(half)]},
                    'robot': {}, 'rotor': {'position_m': [.35, -.03, .24]}}
        nominal = ScrewdriverReference().decide(observation(0))
        turned = ScrewdriverReference().decide(observation(3))
        angle = math.radians(3)
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                             [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        origin = np.array([.53, -.13, .242])
        self.assertTrue(np.allclose(turned['palm_target_m'], origin+rotation@(np.array(nominal['palm_target_m'])-origin)))

    def test_contact_settling_uses_only_bounded_ordinary_holds(self):
        policy = ScrewdriverReference()
        policy.phase = 'turn'
        observation = {'tool': {}, 'robot': {}, 'rotor': {'position_m': [.35, -.03, .24]},
                       'contacts': {'thumb_force_n': 0., 'finger_force_n': .3}}
        for _ in range(3):
            action = policy.decide(observation)
            self.assertEqual(action['operation'], 'hold')
            self.assertEqual(action['targets'], [])
            self.assertIsNone(action['palm_target_m'])
        with self.assertRaisesRegex(RuntimeError, 'bilateral grip lost'):
            policy.decide(observation)


if __name__ == '__main__':
    unittest.main()

import tempfile
from pathlib import Path
import unittest

import numpy as np

from dexhand_agent.study_runtime import StudyRuntime, canonical_frame, contact_normal_from_tool, geometry_metadata, make_study_model, read_asset_spec


def synthetic_asset(folder):
    path = Path(folder)/'tool.obj'
    vertices = np.array([[x,y,z] for x in (-.06,.06) for y in (-.01,.01) for z in (-.01,.01)])
    faces = [(1,2,4),(1,4,3),(5,7,8),(5,8,6),(1,5,6),(1,6,2),
             (3,4,8),(3,8,7),(1,3,7),(1,7,5),(2,6,8),(2,8,4)]
    path.write_text(''.join('v '+' '.join(map(str,v))+'\n' for v in vertices)
                    + ''.join('f '+' '.join(map(str,f))+'\n' for f in faces))
    return {'object_id':'040_large_marker','visual_obj':str(path),'collision_objs':[str(path)],
            'mass_kg':.0158,'bbox_min_m':vertices.min(0).tolist(),
            'bbox_max_m':vertices.max(0).tolist(),'qualified':True,'source_units':'m'}


class StudyRuntimeTests(unittest.TestCase):
    def test_clearance_enclosure_includes_collider_protrusions(self):
        with tempfile.TemporaryDirectory() as folder:
            spec=synthetic_asset(folder)
            hull=Path(folder)/'hull.obj'
            hull.write_text(Path(spec['visual_obj']).read_text().replace('v 0.06 ', 'v 0.065 '))
            spec['collision_objs']=[str(hull)]
            meta=geometry_metadata(spec)
            self.assertGreater(meta['collision_upper'][0],meta['upper'][0]+.004)

    def test_catalog_cannot_masquerade_as_generated_runtime_cache(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'catalog.json'
            path.write_text(json.dumps({'assets':{'040_large_marker':{'source_url':'public'}}}))
            with self.assertRaisesRegex(ValueError,'generated'):
                read_asset_spec(path,'marker_button_press')

    def test_frame_is_rigid_and_preserves_distances(self):
        points = np.array([[-.1,0,0],[.1,0,0],[.1,.02,.002],[-.1,.002,.001]])
        center, rotation = canonical_frame(points, '033_spatula')
        transformed = (points-center)@rotation.T
        np.testing.assert_allclose(rotation@rotation.T,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation),1.)
        self.assertAlmostEqual(np.linalg.norm(points[0]-points[2]),np.linalg.norm(transformed[0]-transformed[2]))

    def test_unqualified_scan_cannot_start_actor_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            spec=synthetic_asset(folder);spec['qualified']=False
            with self.assertRaisesRegex(ValueError,'qualified'):
                StudyRuntime('marker_button_press',asset_spec=spec)

    def test_public_robot_unchanged_and_target_is_passive(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime=StudyRuntime('marker_button_press',asset_spec=synthetic_asset(folder))
            try:
                self.assertEqual(len(runtime.robot_observation()['joints_rad']),31)
                self.assertEqual(runtime.model.nu,27)
                self.assertEqual(runtime.model.neq,0)
                self.assertAlmostEqual(runtime.model.body('study_tool').mass,.0158)
                self.assertTrue(np.isfinite(runtime.data.qpos).all())
                self.assertFalse(np.any(runtime.data.qfrc_applied))
                self.assertFalse(np.any(runtime.data.xfrc_applied))
                sample=runtime.physical_sample()
                self.assertEqual(sample['targets'],[])
                self.assertIn('working_end_button_contact',sample)
                self.assertEqual(runtime.observe()['task_id'],'marker_button_press')
            finally:runtime.close()

    def test_same_scene_reset_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            spec=synthetic_asset(folder)
            m,a=make_study_model('spatula_lift_transfer',asset_spec=spec,seed=3)
            n,b=make_study_model('spatula_lift_transfer',asset_spec=spec,seed=3)
            np.testing.assert_array_equal(a.qpos,b.qpos)
            self.assertEqual(m.nu,n.nu)


class StudyContactGeometryTests(unittest.TestCase):
    """Pure contact classification; these tests never construct a simulator."""

    def marker(self):
        runtime=StudyRuntime.__new__(StudyRuntime)
        runtime.task_id='marker_button_press'
        runtime.geometry={'upper':np.array([.06,.01,.01]),'working_min_x':.048}
        return runtime

    def mug(self):
        runtime=StudyRuntime.__new__(StudyRuntime)
        runtime.task_id='mug_pour_transfer'
        return runtime

    def test_marker_flat_end_contact_requires_end_slab_and_outward_normal(self):
        runtime=self.marker()
        self.assertEqual(runtime._working_surface([.059,0,0],[1,0,0]),'flat_end')
        self.assertIsNone(runtime._working_surface([.054,.01,0],[0,1,0]))
        self.assertIsNone(runtime._working_surface([.059,.01,0],[0,1,0]))
        self.assertIsNone(runtime._working_surface([.059,0,0],[-1,0,0]))
        self.assertIsNone(runtime._working_surface([.064,0,0],[1,0,0]))

    def test_marker_observed_plane_anchor_and_region_match_end_slab(self):
        with tempfile.TemporaryDirectory() as folder:
            meta=geometry_metadata(synthetic_asset(folder))
            self.assertEqual(meta['work'][0],meta['upper'][0])
            self.assertEqual(meta['working_min_x'],meta['upper'][0]-.0025)
            self.assertIn('plane approach anchor',meta['work_definition'])
            self.assertIn('recessed',meta['work_definition'])

    def test_contact_normal_is_tool_outward_for_either_geom_order_and_body_rotation(self):
        rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        np.testing.assert_array_equal(contact_normal_from_tool([0,1,0,0,0,0,0,0,0],0,rotation),[1,0,0])
        np.testing.assert_array_equal(contact_normal_from_tool([0,-1,0,0,0,0,0,0,0],1,rotation),[1,0,0])

    def test_mug_engineering_contacts_do_not_assert_unvalidated_interior(self):
        runtime=self.mug()
        for point,normal in (([.021,0,.04],[1,0,0]),([0,0,.003],[0,0,-1]),
                             ([.05,0,.04],[-1,0,0]),([0,0,.003],[0,0,1]),
                             ([.02,0,.04],[-1,0,0]),([.021,0,.077],[0,0,1])):
            self.assertIsNone(runtime._working_surface(point,normal))

    def test_mug_engineering_sample_does_not_assert_unvalidated_containment(self):
        runtime=self.mug()
        for point in ([0,0,.04],[.016,0,.04],[0,0,.007],[0,0,.074]):
            self.assertFalse(runtime._inside_mug(point))

    def test_mug_online_runtime_and_model_reject_before_asset_or_robot_loading(self):
        for construct in (StudyRuntime,make_study_model):
            with self.assertRaisesRegex(ValueError,'validated containment volume and interior surface profile'):
                construct('mug_pour_transfer',asset_spec={'qualified':True})


if __name__=='__main__':unittest.main()

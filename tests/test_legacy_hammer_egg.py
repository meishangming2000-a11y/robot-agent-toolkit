import xml.etree.ElementTree as ET
import hashlib
import math

import mujoco
import numpy as np

from dexhand_agent.legacy_hammer_egg import legacy_egg_scene_xml, make_legacy_egg_model


def test_original_510g_tool_dimensions_com_and_inertia():
    model, data = make_legacy_egg_model()
    hammer = model.body('hammer')
    assert np.isclose(hammer.mass[0], .510)
    np.testing.assert_allclose(hammer.ipos, [.07058823529411766, 0, 0], atol=1e-12)
    # MuJoCo sorts principal moments, so compare the reconstructed tensor.
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, hammer.iquat)
    rotation = rotation.reshape(3, 3)
    np.testing.assert_allclose(rotation @ np.diag(hammer.inertia) @ rotation.T,
        np.diag([.00026523, .0005579885294117647, .0007763885294117647]), atol=1e-12)
    handle, head = model.geom('hammer_handle'), model.geom('hammer_head')
    assert handle.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(handle.size[:2], [.011, .09])
    np.testing.assert_allclose(head.size, [.015, .04, .012])
    np.testing.assert_allclose(head.pos, [.08, 0, 0])
    assert model.nu == 27
    assert np.isclose(sum(model.body(n).mass[0] for n in ('egg_half_a', 'egg_half_b')), .06)
    assert np.count_nonzero(model.eq_type == mujoco.mjtEq.mjEQ_WELD) == 1
    assert model.eq('egg_seam').id >= 0
    assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)


def test_perturbation_moves_tool_and_racks_but_not_target():
    nominal = ET.fromstring(legacy_egg_scene_xml())
    moved = ET.fromstring(legacy_egg_scene_xml(perturbation={'dx_m': .005, 'dy_m': -.005, 'yaw_deg': 3}))
    for name in ('egg_half_a', 'egg_half_b'):
        assert nominal.find(f".//body[@name='{name}']").get('pos') == moved.find(f".//body[@name='{name}']").get('pos')
    assert nominal.find(".//geom[@name='egg_stand']").attrib == moved.find(".//geom[@name='egg_stand']").attrib
    a = np.fromstring(nominal.find(".//body[@name='hammer']").get('pos'), sep=' ')
    b = np.fromstring(moved.find(".//body[@name='hammer']").get('pos'), sep=' ')
    np.testing.assert_allclose(b-a, [.005, -.005, 0])
    assert moved.find(".//body[@name='hammer']").get('quat') != nominal.find(".//body[@name='hammer']").get('quat')


def test_old_light_factory_is_unchanged():
    from dexhand_agent.hammer_egg import make_egg_model, egg_scene_xml
    model, _ = make_egg_model()
    assert np.isclose(model.body('hammer').mass[0], .165)
    assert hashlib.sha256(egg_scene_xml().encode()).hexdigest() == '44373b7f2e12d8d26ca5a13f822bee26be6cf277a41c4203c5b9dfa27a9e94f9'


def test_legacy_material_maps_original_dynamic_friction_and_reports_geometry():
    from dexhand_agent.legacy_hammer_egg import LegacyHammerEggRuntime
    runtime = LegacyHammerEggRuntime()
    try:
        for name in ('hammer_handle', 'hammer_head', 'rack_head', 'rack_right',
                     'egg_half_a', 'egg_half_b', 'egg_stand', 'egg_stand_rim_0'):
            np.testing.assert_allclose(runtime.model.geom(name).friction, [.5, .005, .0001])
        assert runtime.fracture.config['base_flat_radius_m'] == 0
        assert runtime.fracture.config['profile_normalized'] is False
        assert runtime.fracture.config['profile_taper'] == .16
        assert runtime.fracture.config['source_material']['dynamic_friction'] == .5
    finally:
        runtime.close()


def test_legacy_egg_preserves_every_original_profile_level_and_point_base():
    from dexhand_agent.hammer_egg import EGG_CENTER_M
    root = ET.fromstring(legacy_egg_scene_xml())
    normal = np.array([.65, 0, 1.])
    surfaces = []
    for sign, name in zip((-1, 1), ('egg_half_a', 'egg_half_b')):
        mesh = root.find(f".//mesh[@name='{name}_mesh']")
        body = root.find(f".//body[@name='{name}']")
        vertices = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1, 3)
        center = np.fromstring(body.get('pos'), sep=' ')-EGG_CENTER_M
        surfaces.append(vertices+center-sign*.0002*normal/np.linalg.norm(normal))
    surface = np.vstack(surfaces)
    for t in np.linspace(-1., 1., 37):
        radius = .022*math.sqrt(max(0., 1-t*t))*(1-.16*t)
        expected = np.array([[radius*math.cos(a), radius*math.sin(a), t*.029]
                             for a in np.arange(64)*math.tau/64])
        for point in expected:
            assert np.min(np.linalg.norm(surface-point, axis=1)) <= 1e-9
    bottom = surface[np.isclose(surface[:, 2], -.029, atol=1e-10, rtol=0)]
    assert np.max(np.linalg.norm(bottom[:, :2], axis=1)) < 1e-10
    assert np.max(surface[:, 0]) > .0222


def test_legacy_egg_uses_the_original_passive_cup_dimensions():
    root = ET.fromstring(legacy_egg_scene_xml())
    base = root.find(".//geom[@name='egg_stand']")
    np.testing.assert_allclose(np.fromstring(base.get('size'), sep=' '), [.043, .01985])
    for i in range(16):
        rim = root.find(f".//geom[@name='egg_stand_rim_{i}']")
        np.testing.assert_allclose(np.fromstring(rim.get('size'), sep=' '), [.0035, .0015, .003])
        position = np.fromstring(rim.get('pos'), sep=' ')
        assert np.isclose(np.linalg.norm(position[:2]-[.53, .16]), .018)
        assert np.isclose(position[2], .1827)


def test_original_pointed_egg_survives_one_second_initial_settling():
    from dexhand_agent.legacy_hammer_egg import LegacyHammerEggRuntime
    runtime = LegacyHammerEggRuntime()
    try:
        assert runtime.data.time >= .999999
        assert not runtime.fracture.broken
        assert np.isfinite(runtime.data.qpos).all() and np.isfinite(runtime.data.qvel).all()
        sample = runtime.physical_sample()
        assert sample['egg_separation_increase_m'] < .001
        assert not runtime.fracture.events
    finally:
        runtime.close()

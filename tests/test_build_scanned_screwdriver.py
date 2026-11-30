"""Pure recipe/hash/math checks; no real scan, CoACD or simulator execution."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tools import build_scanned_screwdriver as builder


def test_recipe_pins_original_native_and_ordered_collision_reference():
    recipe = json.loads(builder.RECIPE.read_text(encoding='utf8'))
    assert recipe['source']['archive_bytes'] == 5147902
    assert recipe['source']['archive_sha256'] == '145589358015d641b1b0998dd8685dc01ed1b6a40535dd18f2063df84f69af91'
    profile = recipe['reference_profile']
    assert len(profile['parts']) == 130
    assert [sum(p['role']==role for p in profile['parts']) for role in ('blade','shaft','handle')] == [1,4,125]
    payload = (json.dumps(profile,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    assert builder.digest(payload) == recipe['reference_portable_profile_sha256'] == 'b8b13d6f974005d8c9398c96bdd1e57c02c5aa5f0ede26b33b050b3183a450f1'
    assert profile['physically_calibrated'] is False and profile['mass_kg'] == .0984


def test_archive_checks_length_and_exact_same_payload(tmp_path):
    path = tmp_path/'synthetic.tgz'
    path.write_bytes(b'synthetic archive bytes')
    source = dict(archive_bytes=path.stat().st_size,archive_sha256=builder.digest(path.read_bytes()))
    assert builder.verify_archive(path,source) == b'synthetic archive bytes'
    for change in [dict(archive_bytes=1),dict(archive_sha256='0'*64)]:
        with pytest.raises(ValueError):
            builder.verify_archive(path,{**source,**change})
    assert path.read_bytes() == b'synthetic archive bytes'


def test_fresh_output_required_and_bad_input_leaves_no_output(tmp_path):
    output = tmp_path/'qualified'
    output.mkdir()
    keep = output/'keep'
    keep.write_text('original')
    with pytest.raises(FileExistsError):
        builder.build(tmp_path/'missing.tgz',output)
    assert keep.read_text() == 'original'
    archive = tmp_path/'bad.tgz'
    archive.write_bytes(b'wrong source')
    fresh = tmp_path/'fresh'
    with pytest.raises(ValueError):
        builder.build(archive,fresh)
    assert not fresh.exists()


def test_portable_binding_replaces_all_paths_without_changing_reference():
    profile = json.loads(builder.RECIPE.read_text(encoding='utf8'))['reference_profile']
    altered = copy.deepcopy(profile)
    for item in [altered['visual_obj'],altered['texture'],altered['native_ply'],*altered['parts']]:
        item['path'] = '../../../untrusted/absolute/source'
    before = copy.deepcopy(altered)
    assert builder.portable_profile(altered) == profile
    assert altered == before
    assert all(not Path(p['path']).is_absolute() and '..' not in Path(p['path']).parts
               for p in builder.portable_profile(altered)['parts'])


@pytest.mark.parametrize('y,expected',[(.151,'blade'),(.08,'shaft'),(.02,'handle')])
def test_original_roles_use_native_rigid_frame_and_actual_part_extent(y,expected):
    rotation = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    origin = np.array([.3,-.2,.1])
    profile = dict(native_to_tool=dict(rotation=rotation.tolist(),origin_m=origin.tolist()),tip_local_m=[0.,.158,0.])
    native = np.array([[0.,y,0.],[.001,y+.001,.001]]) @ rotation+origin
    assert builder.part_role(native,profile) == expected


def test_retained_analytic_moments_and_plane_intersections():
    vertices = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    volume,center,inertia = builder.solid_moments(vertices,faces,1.)
    assert np.isclose(volume,1/6)
    np.testing.assert_allclose(center,[.25]*3)
    np.testing.assert_allclose(inertia,np.ones((3,3))/80+np.eye(3)/16)
    edges = np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    section = builder.plane_points(vertices,edges,np.array([0.,0.,1.]),.5)
    assert len(section)==3
    np.testing.assert_allclose(section.max(axis=0),[.5,.5,.5])


@pytest.mark.parametrize('actual,expected',[(1.000000000004,True),(1.000000000006,False)])
def test_measurement_binding_respects_exact_existing_xml_precision_boundary(actual,expected):
    compared=builder.compare_measurements({'value':actual},{'value':1.})
    assert compared['all_numeric_xml_serialization_match'] is expected
    assert compared['native_float_equality'] is False


@pytest.mark.parametrize('actual',[1e-100,-0.])
def test_nonmatching_zero_is_rejected_without_absolute_tolerance(actual):
    assert not builder.compare_measurements({'value':actual},{'value':0.})['all_numeric_xml_serialization_match']


def test_reference_binding_preserves_raw_measurements_and_requires_parts_and_metadata():
    reference=json.loads(builder.RECIPE.read_text(encoding='utf8'))['reference_profile']
    measured=copy.deepcopy(reference)
    measured['native_to_tool']['rotation'][0][0]=float(np.nextafter(measured['native_to_tool']['rotation'][0][0],np.inf))
    fresh=copy.deepcopy(measured)
    comparison=builder.compare_measurements(measured,reference)
    assert not comparison['native_float_equality']
    assert comparison['all_numeric_xml_serialization_match']
    assert comparison['max_numeric_abs_difference']>0.
    bound,matched=builder.bind_reference_decimals(measured,reference,comparison,True)
    assert matched and bound==reference and measured==fresh
    assert not builder.bind_reference_decimals(measured,reference,comparison,False)[1]
    for change in [('role','shaft'),('sha256','0'*64)]:
        bad=copy.deepcopy(measured)
        bad['parts'][0][change[0]]=change[1]
        compared=builder.compare_measurements(bad,reference)
        assert not compared['nonnumeric_metadata_exact']
        assert not builder.bind_reference_decimals(bad,reference,compared,True)[1]
    compared=builder.compare_measurements({'physically_calibrated':0},{'physically_calibrated':False})
    assert not compared['nonnumeric_metadata_exact']

"""Rebuild the pinned native YCB044 profile/cache; no simulator or geometry repair."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RECIPE = Path(__file__).with_name('scanned_screwdriver_recipe_v1.json')


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def verify_archive(path, source):
    path = Path(path).resolve()
    if path.stat().st_size != source['archive_bytes']:
        raise ValueError('Pinned archive byte length differs')
    payload = path.read_bytes()
    if len(payload) != source['archive_bytes'] or digest(payload) != source['archive_sha256']:
        raise ValueError('Pinned archive SHA256 differs')
    return payload


def portable_profile(profile):
    result = copy.deepcopy(profile)
    for key,name in [('visual_obj','source/visual.obj'),('texture','source/texture.png'),('native_ply','source/native.ply')]:
        result[key]['path'] = name
    for i,part in enumerate(result['parts']):
        part['path'] = f'parts/part_{i:03d}.obj'
    return result


def compare_measurements(actual, reference):
    """Compare every number using the runtime's existing .12g XML serialization."""
    result = dict(native_float_equality=True,all_numeric_xml_serialization_match=True,
                  nonnumeric_metadata_exact=True,max_numeric_abs_difference=0.,
                  max_numeric_abs_difference_by_field={},numeric_differences=[])
    def visit(a,b,path):
        if isinstance(a,dict) and isinstance(b,dict) and set(a)==set(b):
            for key in a:
                visit(a[key],b[key],path+'/'+key)
        elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
            for i,(x,y) in enumerate(zip(a,b)):
                visit(x,y,path+'/'+str(i))
        elif type(a) in (int,float) and type(b) in (int,float):
            exact = type(a)==type(b) and (a.hex()==b.hex() if isinstance(a,float) else a==b)
            result['native_float_equality'] &= exact
            serialized_a,serialized_b = format(a,'.12g'),format(b,'.12g')
            result['all_numeric_xml_serialization_match'] &= serialized_a==serialized_b
            if not exact:
                error=abs(a-b)
                field=path.split('/')[1]
                result['max_numeric_abs_difference']=max(result['max_numeric_abs_difference'],error)
                by_field=result['max_numeric_abs_difference_by_field']
                by_field[field]=max(by_field.get(field,0.),error)
                result['numeric_differences'].append(dict(path=path,actual=a,reference=b,abs_difference=error,
                    xml_actual=serialized_a,xml_reference=serialized_b))
        elif type(a)!=type(b) or a!=b:
            result['nonnumeric_metadata_exact']=False
            result['native_float_equality']=False
    visit(actual,reference,'')
    return result


def bind_reference_decimals(profile, reference, comparison, ordered_parts_exact):
    bound=copy.deepcopy(profile)
    matched=(ordered_parts_exact and comparison['all_numeric_xml_serialization_match']
             and comparison['nonnumeric_metadata_exact'])
    if matched:
        for key in ('native_to_tool','tip_local_m','blade_bounds_local_m','handle_bounds_local_m',
                    'com_local_m','fullinertia_kg_m2','rack_geoms'):
            bound[key]=copy.deepcopy(reference[key])
    return bound,bool(matched)


def part_role(vertices, profile):
    import numpy as np
    local = (vertices-np.asarray(profile['native_to_tool']['origin_m'])) @ np.asarray(profile['native_to_tool']['rotation']).T
    distal = profile['tip_local_m'][1]
    return 'blade' if local[:,1].max() >= distal-.012 else 'handle' if local[:,1].min() <= distal-.100 else 'shaft'


def plane_points(vertices, edges, normal, offset):
    """Exact edge/plane intersections of the original linear triangles."""
    import numpy as np
    distance = vertices @ normal-offset
    first, second = edges.T
    a, b = distance[first], distance[second]
    crossing = (a < 0) & (b > 0) | (a > 0) & (b < 0)
    t = -a[crossing]/(b[crossing]-a[crossing])
    points = vertices[first[crossing]]+t[:, None]*(vertices[second[crossing]]-vertices[first[crossing]])
    return np.vstack([points, vertices[np.abs(distance) < 1e-12]])

def solid_moments(vertices, faces, mass):
    import numpy as np
    a, b, c = vertices[faces].transpose(1, 0, 2)
    volumes = np.einsum('ij,ij->i', a, np.cross(b, c))/6
    volume = volumes.sum()
    total = a+b+c
    center = np.sum(volumes[:, None]*total, axis=0)/(4*volume)
    second = sum(np.einsum('i,ij,ik->jk', volumes, value, value) for value in (total, a, b, c))/20
    covariance = second/volume-np.outer(center, center)
    inertia = mass*(np.eye(3)*np.trace(covariance)-covariance)
    return float(volume), center, inertia

def measure_profile(vertices, faces, pca, mean, reference):
    """Exact retained native-frame/moment/rack calculations, without plotting."""
    import numpy as np
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    major = pca[0]
    s = (vertices-mean) @ major
    # Fit circle centers in 13 actual sections of the cylindrical shaft, 25–85 mm
    # from the initial PCA tip plane, then fit their 3D centerline.
    shaft_centers = []
    for depth in np.arange(.025, .0851, .005):
        offset = mean @ major+s.min()+depth
        section = plane_points(vertices, edges, major, offset)
        transverse = (section-mean) @ pca[1:].T
        matrix = np.c_[2*transverse, np.ones(len(section))]
        fitted = np.linalg.lstsq(matrix, np.sum(transverse**2, axis=1), rcond=None)[0]
        shaft_centers.append(mean+major*(s.min()+depth)+pca[1:].T @ fitted[:2])
    shaft_centers = np.asarray(shaft_centers)
    shaft_origin = shaft_centers.mean(axis=0)
    _, _, directions = np.linalg.svd(shaft_centers-shaft_origin, full_matrices=False)
    toward_handle = directions[0]
    toward_handle *= np.sign(toward_handle @ major)
    y_axis = -toward_handle
    axial = (vertices-shaft_origin) @ toward_handle
    distance = axial-axial.min()
    blade = vertices[distance <= .012]
    _, _, blade_directions = np.linalg.svd(blade-blade.mean(axis=0), full_matrices=False)
    z_axis = blade_directions[-1]-y_axis*(blade_directions[-1] @ y_axis)
    z_axis /= np.linalg.norm(z_axis)
    z_axis *= np.sign(z_axis[2])
    x_axis = np.cross(y_axis, z_axis)
    rotation = np.stack([x_axis, y_axis, z_axis])
    # Explicit anatomy approximation selected before any physical trial: the
    # handle starts 100 mm behind the fitted-axis distal plane. This cuts at
    # the collar's observed abrupt expansion, not at a fabricated shape.
    handle_front_depth = .100
    handle_center_depth = (handle_front_depth+distance.max())/2
    origin = shaft_origin+toward_handle*(axial.min()+handle_center_depth)
    local = (vertices-origin) @ rotation.T
    y_tip = float(local[:, 1].max())
    def at_depth(depth):
        return (plane_points(vertices, edges, toward_handle,
                             shaft_origin @ toward_handle+axial.min()+depth)-origin) @ rotation.T
    def slab_points(depth, lower=0.):
        return np.vstack([local[(distance >= lower) & (distance <= depth)], at_depth(depth), at_depth(lower)])
    # Tip datum is the center of the actual 1 mm section, translated to the
    # distal support plane. It is a virtual working datum, not a surface claim.
    near_tip = at_depth(.001)
    tip = (near_tip.min(axis=0)+near_tip.max(axis=0))/2
    tip[1] = y_tip
    _, com_native, inertia_native = solid_moments(vertices, faces, .0984)
    com_local = rotation @ (com_native-origin)
    inertia_local = rotation @ inertia_native @ rotation.T
    bounds = lambda points: dict(min=points.min(axis=0).tolist(), max=points.max(axis=0).tolist())
    blade_bounds, handle_bounds = bounds(slab_points(.012)), bounds(local[distance >= handle_front_depth])
    # Two passive rack boxes: shaft at 70 mm and tail 15 mm before the back.
    # Box tops are 0.5 mm below the exact slab underside; their bases are at the
    # existing 140 mm table top. These are untested placement suggestions.
    pickup = [.53, -.13, .245]
    racks = []
    for name, depth in [('shaft', .070), ('tail', float(distance.max()-.015))]:
        points = slab_points(depth+.0015, depth-.0015)
        low, high = points.min(axis=0), points.max(axis=0)
        top, bottom = float(low[2]-.0005), .14-pickup[2]
        racks.append(dict(pos_m=[float((low[0]+high[0])/2), float(y_tip-depth), (top+bottom)/2],
                          half_size_m=[float((high[0]-low[0])/2+.002), .0015, (top-bottom)/2]))
    profile = copy.deepcopy(reference)
    profile.update(native_to_tool=dict(rotation=rotation.tolist(),origin_m=origin.tolist()),
        tip_local_m=tip.tolist(),blade_bounds_local_m=blade_bounds,handle_bounds_local_m=handle_bounds,
        com_local_m=com_local.tolist(),fullinertia_kg_m2=[float(inertia_local[i,j]) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],
        rack_geoms=racks,parts=[])
    return profile


def build(archive, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Build output must be fresh; qualified caches are never overwritten')
    recipe = json.loads(RECIPE.read_text(encoding='utf8'))
    payload = verify_archive(archive,recipe['source'])
    packages = {name:importlib.metadata.version(name) for name in recipe['packages']}
    if packages != recipe['packages']:
        raise ValueError('Use the recorded mesh-package versions')
    os.environ.update(recipe['threads'])
    import numpy as np
    import trimesh
    from dexhand_agent import study_assets
    from tools.prepare_scanned_screwdriver import prepare
    if digest(Path(study_assets.__file__).read_bytes()) != recipe['study_assets_sha256']:
        raise ValueError('Pinned study_assets recipe source differs')
    output.mkdir(parents=True,exist_ok=False)
    pinned = output/'verified_source.tgz'
    pinned.write_bytes(payload)
    study_assets.safe_extract_scan(pinned,output/'raw','044_flat_screwdriver')
    native = output/'raw/044_flat_screwdriver/google_16k'
    reference = recipe['reference_profile']
    files = {'visual_obj':native/'textured.obj','texture':native/'texture_map.png','native_ply':native/'nontextured.ply'}
    for key,path in files.items():
        if digest(path.read_bytes()) != reference[key]['sha256']:
            raise ValueError('Pinned native asset differs: '+key)
    mesh = trimesh.load_mesh(files['native_ply'],process=False)
    inspection = study_assets.inspect_mesh(mesh)
    profile = measure_profile(np.asarray(mesh.vertices),np.asarray(mesh.faces),np.asarray(inspection['pca_axes_native']),
                              np.asarray(inspection['vertex_mean_native_m']),reference)
    for key,path in files.items():
        profile[key] = dict(path=str(path),sha256=digest(path.read_bytes()))
    conversion = study_assets.decompose_scan(files['native_ply'],output/'collision',threshold=.001)
    if conversion['parameters'] != recipe['coacd_parameters']:
        raise ValueError('Collision recipe parameters differ')
    for path in conversion['collision_objs']:
        vertices = np.asarray(trimesh.load_mesh(path,process=False).vertices)
        profile['parts'].append(dict(path=path,sha256=conversion['sha256s'][path],role=part_role(vertices,profile)))
    (output/'recomputed_profile.json').write_text(json.dumps(profile,indent=2,allow_nan=False)+'\n',encoding='utf8')
    normalized = portable_profile(profile)
    comparison = compare_measurements(normalized,reference)
    ordered_parts_exact=[(p['sha256'],p['role']) for p in profile['parts']]==[(p['sha256'],p['role']) for p in reference['parts']]
    profile,bound=bind_reference_decimals(profile,reference,comparison,
        ordered_parts_exact and conversion['geometry_checks']['qualified'])
    working_profile = output/'rebuilt_profile.json'
    working_profile.write_text(json.dumps(profile,indent=2,allow_nan=False)+'\n',encoding='utf8')
    preparation = prepare(working_profile,output/'cache')
    report = dict(schema=recipe['schema'],recipe_version=recipe['recipe_version'],physics_executed=False,
        native_geometry_modified=False,packages=packages,python=sys.version,platform=platform.platform(),
        source_archive_sha256=digest(payload),recipe_sha256=digest(RECIPE.read_bytes()),
        part_count=len(profile['parts']),expected_part_count=len(reference['parts']),
        ordered_part_hashes_match=[p['sha256'] for p in profile['parts']]==[p['sha256'] for p in reference['parts']],
        path_normalized_profile_exact_match=normalized==reference,
        canonical_reference_decimal_binding=bound,ordered_part_hashes_and_roles_exact=ordered_parts_exact,
        measurement_binding_policy=recipe['measurement_metadata_binding'],
        measurement_comparison=comparison,native_float_equality=comparison['native_float_equality'],
        portable_cache_profile_exact_match=portable_profile(profile)==reference,
        original_portable_profile_sha256=recipe['reference_portable_profile_sha256'],
        rebuilt_portable_profile_sha256=preparation['output_profile_sha256'],
        geometry_checks=conversion['geometry_checks'],physically_calibrated=False,
        demonstration_fixture=recipe['demonstration_fixture'],
        evidence_scope='Fresh native/CoACD verification with explicitly checked reference-decimal binding; no raw-float bitidentity, universal determinism or task claim')
    report['reference_reproduced'] = bool(report['ordered_part_hashes_and_roles_exact'] and report['portable_cache_profile_exact_match']
                                         and conversion['geometry_checks']['qualified'])
    (output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True,help='Pinned public YCB044 raw tgz; no download is performed')
    parser.add_argument('--output',type=Path,required=True,help='Fresh build directory, including portable cache/')
    args = parser.parse_args(argv)
    report = build(args.archive,args.output)
    print(json.dumps(report,indent=2))
    return 0 if report['reference_reproduced'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

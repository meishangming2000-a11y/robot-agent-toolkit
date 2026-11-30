"""Prepare private mesh-driven 093 tweezers assets from two hash-pinned STLs.

Run this mesh-processing CLI on the authorized compute workstation. Raw and
conditioned inputs remain unchanged. Output must be a fresh private directory.
The native unit and all material/elastic properties remain unmeasured.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
RAW_SHA='1de9b769bc28b8ca3bd85f16e81f065667d54f94c113f11f6e8af1c2fa53e3f4'
SOURCE_SHA='0479840e8abe0d0b053f33407cffe3f43a0a0df6ed488927d78912780b4c75bb'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def write_stl(path,triangles):
    dtype=np.dtype([('normal','<f4',3),('points','<f4',(3,3)),('attr','<u2')])
    data=np.zeros(len(triangles),dtype=dtype)
    data['points']=triangles
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
    data['normal']=normal
    with path.open('wb') as stream:
        stream.write(b'093 private scan-derived passive leaf approximation'.ljust(80,b' '))
        stream.write(np.asarray([len(data)],dtype='<u4').tobytes());stream.write(data.tobytes())


def hull_triangles(points):
    points=np.unique(points,axis=0)
    from scipy.spatial import ConvexHull
    hull=ConvexHull(points)
    triangles=points[hull.simplices].copy()
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    flip=np.einsum('ij,ij->i',normal,hull.equations[:,:3])<0
    triangles[flip]=triangles[flip][:,[0,2,1]]
    return triangles


# Semantic PCA signs were inspected on the hash-pinned source projections:
# PCA0 increases rear -> tips; PCA1 separates the leaves; PCA2 is flat width.
SEMANTIC_REFERENCE_AXES = np.array([
    [-.7805216384216261, .46198338054725696, .4211381341718518],
    [.4716526081860025, .8773520997546888, -.0883012471450959],
    [-.4102801349650761, .12970986529237727, -.9026879647468845]])


def load_oriented_triangles(source):
    """Bind every processed vertex directly to bytes verified in this call."""
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SOURCE_SHA:
        raise ValueError('Conditioned source SHA-256 does not match 093 scan')
    dtype=np.dtype([('normal','<f4',3),('points','<f4',(3,3)),('attr','<u2')])
    count=int.from_bytes(data[80:84],'little')
    if len(data)!=84+count*dtype.itemsize or count!=150000:
        raise ValueError('Unexpected conditioned binary STL layout')
    triangles=np.frombuffer(data,dtype=dtype,count=count,offset=84)['points'].astype(np.float64)
    points=triangles.reshape(-1,3)
    center=points.mean(axis=0)
    _,axes=np.linalg.eigh(np.cov((points-center).T))
    axes=axes[:,::-1]
    for i in range(3):
        if float(axes[:,i]@SEMANTIC_REFERENCE_AXES[:,i])<0:
            axes[:,i]*=-1
    if np.linalg.det(axes)<0:
        raise ValueError('Unexpected PCA orientation: semantic frame is not right handed')
    return (triangles-center)@axes,center,axes


def run(raw,source,output,length):
    root=Path(output).resolve()
    if root.exists():
        raise FileExistsError('Prepared output must be a fresh private directory')
    if not np.isfinite(length) or not .05<=length<=.25:
        raise ValueError('Explicit nominal length must be between 0.05 and 0.25 m')
    if sha(Path(raw))!=RAW_SHA:
        raise ValueError('Raw source SHA-256 does not match 093 scan')
    p,source_center,source_axes=load_oriented_triangles(Path(source))
    root.mkdir(parents=True,exist_ok=False)
    tip_sign,opening_pc=1,1
    other=3-opening_pc
    # x cross y = z, while y points from the joined rear to the tips.
    mapping=np.zeros((3,3));mapping[0,1]=tip_sign;mapping[opening_pc,2]=1
    mapping[other,0]=1
    if np.linalg.det(mapping)<0:
        mapping[other,0]=-1
    triangles=p@mapping
    bounds=np.array([triangles.reshape(-1,3).min(axis=0),triangles.reshape(-1,3).max(axis=0)])
    native_length=float(bounds[1,1]-bounds[0,1]);scale=length/native_length
    center=(bounds[0]+bounds[1])/2
    center[1]=bounds[0,1]+native_length*.30
    triangles=(triangles-center)*scale
    allpoints=triangles.reshape(-1,3)
    ymin,ymax=allpoints[:,1].min(),allpoints[:,1].max()
    split_y=ymin+length*.18
    # Scan PCA center plane: joined rear triangles stay with the fixed leaf.
    centroid=triangles.mean(axis=1)
    distal=allpoints[allpoints[:,1]>ymin+length*.55]
    limits=np.quantile(distal[:,2],[.01,.99])
    plane=float((limits[0]+limits[1])/2)
    moving=(centroid[:,2]>plane)&(centroid[:,1]>split_y)
    pivot=np.array([0.,split_y,plane])
    leaves={'reference':triangles[~moving].copy(),'moving':triangles[moving].copy()-pivot}
    files={};visuals={};collisions={};tips={};physics={};fidelity={}
    for label,mesh in leaves.items():
        filename=f'093_{label}_scan.stl';write_stl(root/filename,mesh);files[filename]=sha(root/filename);visuals[label]=filename
        points=mesh.reshape(-1,3);local_min,local_max=points[:,1].min(),points[:,1].max()
        # Last ~4 mm is an explicitly named working-tip collision hull.
        edges=np.r_[np.linspace(local_min,local_max-.004,17),local_max]
        segments=[];details=[]
        for i,(low,high) in enumerate(zip(edges[:-1],edges[1:])):
            selected=mesh[(mesh[:,:,1].max(axis=1)>=low)&(mesh[:,:,1].min(axis=1)<=high)].reshape(-1,3)
            selected=selected[(selected[:,1]>=low-.00015)&(selected[:,1]<=high+.00015)]
            if len(selected)<8:
                continue
            hull=hull_triangles(selected)
            name=f'093_{label}_convex_{i:02d}.stl';write_stl(root/name,hull);files[name]=sha(root/name);segments.append(name)
            details.append(dict(file=name,source_selected_points=len(selected),convex_faces=len(hull),
                local_bounds_m=np.array([selected.min(axis=0),selected.max(axis=0)]).tolist()))
        collisions[label]=segments
        end=points[points[:,1]>=local_max-.0015]
        tips[label]=np.median(end,axis=0).tolist()
        mass=.012 if label=='reference' else .008
        extent=np.ptp(points,axis=0);c=points.mean(axis=0)
        inertia=mass/12*np.array([extent[1]**2+extent[2]**2,extent[0]**2+extent[2]**2,extent[0]**2+extent[1]**2])
        physics[label]=dict(mass_kg=mass,center_m=c.tolist(),diaginertia_kg_m2=inertia.tolist())
        fidelity[label]=dict(visual_faces=len(mesh),collision_segments=details,
            collision_rule='17 longitudinal convex hulls of actual selected scan points; no authored box handle')
    reference_points=leaves['reference'].reshape(-1,3)
    moving_points=leaves['moving'].reshape(-1,3)
    reference_tip=reference_points[reference_points[:,1]>=reference_points[:,1].max()-.002]
    moving_tip=moving_points[moving_points[:,1]>=moving_points[:,1].max()-.002]
    # The adjacent bodies are collision-filtered at their joint. Limit closure at
    # the scan-derived tip surfaces so an empty hinge cannot cross the leaves.
    target=float(reference_tip[:,2].max())-.00005
    low,high=-.18,0.
    for _ in range(50):
        angle=(low+high)/2
        minimum=float((np.sin(angle)*moving_tip[:,1]+np.cos(angle)*moving_tip[:,2]+pivot[2]).min())
        if minimum<target:
            low=angle
        else:
            high=angle
    physics.update(stiffness_nm_rad=.045,damping_nms_rad=.00025,hinge_range_rad=[high,.025],
        closure_limit_rule='moving distal scan surface reaches reference distal surface within 50um',
        measurement_status='unmeasured engineering estimates',fixed_leaf_rigidity_approximation=True)
    # Tool local x is vertical on the rack. Each rail top is at the scan minimum x.
    supports=[]
    for y in (ymin+length*.22,ymin+length*.72):
        near=allpoints[np.abs(allpoints[:,1]-y)<.004]
        xmin=float(near[:,0].min())
        top=xmin+.00005;bottom=.14-.242
        supports.append(dict(center_m=[(top+bottom)/2,y,0.],halfsize_m=[(top-bottom)/2,.004,.012]))
    profile=dict(task_id='scanned_tweezers_v1',profile_version=1,private_only=True,
        preparation_algorithm='093_segmented_leaf_v2_fresh_hash_bound_stl_pca',
        physical_calibrated=False,raw_sha256=RAW_SHA,conditioned_sha256=SOURCE_SHA,
        source_item='093 3D-COSI tweezers; exact instrument mapping unverified',
        redistribution_approved=False,source_native_units='unknown',nominal_length_m=length,
        scale_assumption=dict(rule='uniformly scale PCA longitudinal span to explicit nominal length',
            nominal_length_m=length,source_length_native_units=native_length,meters_per_native_unit=scale,
            physical_measured=False),
        transform=dict(pca_axes_columns=source_axes.tolist(),pca_center_native=source_center.tolist(),
            pca_to_tool_columns=mapping.tolist(),tool_center_pca_mapped_native=center.tolist(),
            tip_sign=tip_sign,opening_pc=opening_pc),
        segmentation=dict(rule='joined rear belongs to reference leaf; distal triangles assigned by centroid opening plane',
            joined_boundary_tool_y_m=split_y,opening_plane_tool_z_m=plane,
            passive_joint_approximation=True,elastic_material_identified=False),
        files=files,visual_meshes=visuals,collision_meshes=collisions,tip_centers_m=tips,
        hinge_pivot_m=pivot.tolist(),rack_supports=supports,physics_assumptions=physics,
        scan_bounds_tool_m=np.array([allpoints.min(axis=0),allpoints.max(axis=0)]).tolist(),fidelity=fidelity)
    (root/'profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='prepared_not_physical_validated',visual_faces={k:len(v) for k,v in leaves.items()},
        bounds=profile['scan_bounds_tool_m'],tips=tips,files=len(files))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--conditioned',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,
                        help='Fresh private cache directory, e.g. assets_v2/tweezers')
    parser.add_argument('--nominal-length',type=float,required=True,
                        help='Assumed longitudinal length in metres; not a physical measurement')
    args=parser.parse_args()
    run(args.raw,args.conditioned,args.output,args.nominal_length)

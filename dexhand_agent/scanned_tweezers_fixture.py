"""Direct frozen35 six-box fixture composition; no factory replacement."""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

FIXTURE_VERSION = 'scan_tipdown_cup_v4_open_negative_x01'
REMOVED_GEOM = 'rack_cup26_x-1'
MODEL_NAME = 'scanned_tweezers_v1_passive_leaf_v1_' + FIXTURE_VERSION

def matrix(q):
    w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
        [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
        [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])

def invariant_xml(xml):
    root=ET.fromstring(xml);root.attrib.pop('model',None)
    for name in ('tweezers','tool_rack'):
        body=root.find(f".//body[@name='{name}']")
        if body is None:raise ValueError('Required body absent:'+name)
        for key in ('pos','quat'):body.attrib.pop(key,None)
        if name=='tool_rack':
            for child in list(body):body.remove(child)
    return ET.canonicalize(ET.tostring(root,encoding='unicode'),strip_text=True)

def verify_invariants(base,changed):
    before,after=invariant_xml(base),invariant_xml(changed)
    if before!=after:raise ValueError('Nonfixture scene structure changed')
    return dict(passed=True,canonical_sha256=hashlib.sha256(before.encode()).hexdigest(),
        exclusions=['root model name','tweezers pos/quat','tool_rack pos/quat/children'],
        preserved='all meshes/inertials/hinge/contact pairs/robot/source/object/goal/cameras/options')

def build_cup_scene(base_xml,bounds):
    near=np.asarray(bounds['near_bounds_m'],dtype=float);ymax=float(bounds['y_max_m'])
    if near.shape!=(2,3) or not np.isfinite(near).all() or not math.isfinite(ymax) or np.any(near[1]<near[0]):
        raise ValueError('Invalid near-tip bounds')
    if abs(near[1,1]-ymax)>1e-8 or near[0,1]<ymax-.018-1e-8:
        raise ValueError('Bounds must describe the final18mm at hinge0')
    root=ET.fromstring(base_xml)
    tool=root.find(".//body[@name='tweezers']");rack=root.find(".//body[@name='tool_rack']")
    p=np.fromstring(tool.get('pos'),sep=' ');q=np.fromstring(tool.get('quat'),sep=' ')
    if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or np.linalg.norm(q)==0:
        raise ValueError('Invalid original tool pose')
    q/=np.linalg.norm(q);w,x,y,z=q;s=math.sqrt(.5)
    turned=np.array([s*(w-z),s*(x+y),s*(y-x),s*(z+w)])
    rotation=matrix(turned)
    if rotation[2,1]>-.999999999:raise ValueError('New tool Y must point vertically down')
    top=ymax+.00005;p[2]=.24+top
    vec=lambda values:' '.join(format(float(v),'.17g') for v in values)
    for body in (tool,rack):body.set('pos',vec(p));body.set('quat',vec(turned))
    for child in list(rack):rack.remove(child)
    low=near[0,[0,2]]-.001;high=near[1,[0,2]]+.001
    center=(low+high)/2;half=(high-low)/2;thick=.0015;yc=top-.009
    boxes=[('floor',[center[0],top+.002,center[1]],[half[0]+thick,.002,half[1]+thick])]
    for sign in (-1,1):
        boxes.append(('x'+str(sign),[center[0]+sign*(half[0]+thick/2),yc,center[1]],[thick/2,.009,half[1]+thick]))
        boxes.append(('z'+str(sign),[center[0],yc,center[1]+sign*(half[1]+thick/2)],[half[0],.009,thick/2]))
    for label,pos,size in boxes:
        ET.SubElement(rack,'geom',name='rack_cup26_'+label,type='box',pos=vec(pos),size=vec(size),rgba='.25 .3 .36 1')
    root.set('model','scanned_tweezers_v1_passive_leaf_v1_'+FIXTURE_VERSION)
    xml=ET.tostring(root,encoding='unicode')
    audit=dict(fixture_version='scan_tipdown_cup_v3',tool_position_m=p.tolist(),tool_quat_wxyz=turned.tolist(),
        tool_y_dot_world_z=float(rotation[2,1]),floor_world_top_m=.24,floor_thickness_m=.004,
        guide_height_m=.018,wall_thickness_m=thick,clearance_m=.001,cup_floor_top_local_y_m=top,
        opening_xz_bounds_m=[low.tolist(),high.tolist()],bounds=bounds,
        boxes=[dict(name=n,center_m=c,halfsize_m=h) for n,c,h in boxes],
        invariants=verify_invariants(base_xml,xml))
    return xml,audit

def build_mount_scene(base_xml,bounds):
    cup_xml,geometry=build_cup_scene(base_xml,bounds)
    root=ET.fromstring(cup_xml);rack=root.find(".//body[@name='tool_rack']")
    floor=geometry['boxes'][0]['center_m'];origin_z=geometry['tool_position_m'][2]
    floor_bottom=geometry['floor_world_top_m']-geometry['floor_thickness_m']
    mounts=[('base',.14,.15,.012,.020),('stem',.15,floor_bottom,.003,.006)]
    vec=lambda values:' '.join(format(float(v),'.17g') for v in values)
    for label,bottom,top,half_x,half_z in mounts:
        center=[floor[0],origin_z-(bottom+top)/2,floor[2]]
        half=[half_x,(top-bottom)/2,half_z]
        ET.SubElement(rack,'geom',name='rack_cup26_'+label,type='box',
            pos=vec(center),size=vec(half),rgba='.25 .3 .36 1')
        geometry['boxes'].append(dict(name=label,center_m=center,halfsize_m=half))
    root.set('model','scanned_tweezers_v1_passive_leaf_v1_scan_tipdown_cup_v3_mounted01')
    xml=ET.tostring(root,encoding='unicode')
    geometry.update(fixture_version='scan_tipdown_cup_v3_mounted01',parent_fixture_version='scan_tipdown_cup_v3',
        mount_world_z_m=dict(base_bottom=.14,base_top=.15,stem_bottom=.15,stem_top=floor_bottom),
        invariants=verify_invariants(base_xml,xml))
    return xml,geometry

def canonical(xml):return ET.canonicalize(xml,strip_text=True)

def verify_delta(parent_xml,changed_xml):
    parent=ET.fromstring(parent_xml);changed=ET.fromstring(changed_xml)
    rack=parent.find(".//body[@name='tool_rack']")
    matches=[child for child in rack if child.tag=='geom' and child.get('name')==REMOVED_GEOM]
    if len(matches)!=1:raise ValueError('Expected exactly one parent negative-X wall')
    rack.remove(matches[0]);parent.set('model',MODEL_NAME)
    expected=canonical(ET.tostring(parent,encoding='unicode'));actual=canonical(changed_xml)
    if expected!=actual:raise ValueError('Change beyond one negative-X wall and model name')
    return dict(passed=True,removed_geom=REMOVED_GEOM,only_other_change='root model name',
        canonical_after_allowed_change_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        parent_xml_sha256=hashlib.sha256(parent_xml.encode()).hexdigest(),
        changed_xml_sha256=hashlib.sha256(changed_xml.encode()).hexdigest())

def build_scene(base_xml,bounds):
    parent_xml,geometry=build_mount_scene(base_xml,bounds)
    root=ET.fromstring(parent_xml);rack=root.find(".//body[@name='tool_rack']")
    matches=[child for child in rack if child.tag=='geom' and child.get('name')==REMOVED_GEOM]
    if len(matches)!=1 or sum(box['name']=='x-1' for box in geometry['boxes'])!=1:
        raise ValueError('Frozen27 negative-X wall identity differs')
    rack.remove(matches[0]);root.set('model',MODEL_NAME)
    xml=ET.tostring(root,encoding='unicode')
    geometry.update(parent_fixture_version=geometry['fixture_version'],fixture_version=FIXTURE_VERSION,
        removed_geom=REMOVED_GEOM,boxes=[box for box in geometry['boxes'] if box['name']!='x-1'],
        parent27_only_one_wall_delta=verify_delta(parent_xml,xml))
    if len(geometry['boxes'])!=6:raise ValueError('Expected the original remaining six fixture boxes')
    return xml,geometry

def scan_bounds(profile):
    clouds=[];counts={};pins={}
    dtype=np.dtype([('normal','<f4',3),('points','<f4',(3,3)),('attr','<u2')])
    for label in ('reference','moving'):
        name=profile['visual_meshes'][label];path=Path(profile['resolved_files'][name])
        raw=path.read_bytes();pins[label]=hashlib.sha256(raw).hexdigest()
        if pins[label]!=profile['files'][name]:raise ValueError('Pinned visual differs:'+label)
        faces=int.from_bytes(raw[80:84],'little')
        if len(raw)!=84+faces*50:raise ValueError('Unexpected binary STL layout')
        points=np.frombuffer(raw,dtype=dtype,offset=84,count=faces)['points'].reshape(-1,3).astype(float)
        if label=='moving':points+=np.asarray(profile['hinge_pivot_m'])
        if not np.isfinite(points).all():raise ValueError('Nonfinite scan vertices')
        clouds.append(points);counts[label]=len(points)
    points=np.concatenate(clouds);ymax=float(points[:,1].max());near=points[points[:,1]>=ymax-.018]
    return dict(y_max_m=ymax,near_bounds_m=[near.min(axis=0).tolist(),near.max(axis=0).tolist()],
        visual_sha256=pins,vertex_counts=counts,near_vertex_count=len(near),hinge_rad=0.,
        scope='exactvisualverticesatpassivehinge0;movingpivotadded;noquantization/repair/geometrychange')

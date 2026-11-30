"""Public scan study scenes. Geometry is never rescaled to rescue a task.

The object mass is a published YCB reference. COM/inertia use a declared uniform
bounding-box approximation; friction and fixtures are simulation assumptions.
"""
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import scene
from .runtime import HandRuntime, _quaternion


TASK_ASSETS = {'spoon_scoop_transfer':'031_spoon','spatula_lift_transfer':'033_spatula',
               'fork_hook_transfer':'030_fork','mug_pour_transfer':'025_mug',
               'marker_button_press':'040_large_marker'}
GOAL = np.array([.48,.15,.17])
SOURCE = np.array([.43,.035,.19])
MANIFEST = Path(__file__).resolve().parents[1]/'runs/public_scan_assets/manifest.json'
MUG_UNQUALIFIED = 'Mug task unqualified: validated containment volume and interior surface profile are missing'


def _numbers(value):
    return ' '.join(f'{x:.12g}' for x in np.asarray(value).ravel())


def _vertices(path):
    return np.asarray([[float(x) for x in line.split()[1:4]]
        for line in Path(path).read_text(encoding='utf8').splitlines() if line.startswith('v ')])


def contact_normal_from_tool(frame,tool_side,rotation):
    """MuJoCo normal is geom1 -> geom2; return tool-outward body-local normal."""
    return rotation.T@(np.asarray(frame[:3])*(1 if tool_side==0 else -1))


def canonical_frame(vertices, object_id):
    """One rigid frame only. Positive X denotes the broader working end."""
    center=(vertices.min(0)+vertices.max(0))/2
    if object_id=='025_mug':
        return center,np.eye(3)  # Google scans stand upright on native +Z.
    _,_,axes=np.linalg.svd(vertices-vertices.mean(0),full_matrices=False)
    x=axes[0].copy()
    z=axes[2].copy()
    if z[2]<0:z=-z
    y=np.cross(z,x);y/=np.linalg.norm(y)
    z=np.cross(x,y)
    rotation=np.array([x,y,z])
    points=(vertices-center)@rotation.T
    low,high=np.quantile(points[:,0],[.2,.8])
    a=np.ptp(points[points[:,0]<=low,1]);b=np.ptp(points[points[:,0]>=high,1])
    if a>b:rotation[:2]*=-1
    return center,rotation


def read_asset_spec(manifest_path, task_id):
    """Resolve generated cache paths without importing mesh-processing packages."""
    path=Path(manifest_path).resolve()
    spec=dict(json.loads(path.read_text(encoding='utf8'))['assets'][TASK_ASSETS[task_id]])
    if not spec.get('visual_obj'):
        raise ValueError('Use a generated runtime cache manifest, not the public source catalog')
    for key in ('visual_obj','texture_png','collision_source_ply'):
        if spec.get(key):spec[key]=str((path.parent/Path(spec[key])).resolve())
    spec['collision_objs']=[str((path.parent/Path(value)).resolve()) for value in spec.get('collision_objs',[])]
    return spec


def asset_for(task_id, asset_spec=None):
    if task_id not in TASK_ASSETS:raise ValueError('Unknown study task')
    return asset_spec or read_asset_spec(os.environ.get('ROBOT_AGENT_STUDY_MANIFEST',MANIFEST),task_id)


def geometry_metadata(spec):
    vertices=_vertices(spec['visual_obj'])
    center,rotation=canonical_frame(vertices,spec['object_id'])
    points=(vertices-center)@rotation.T
    lower,upper=points.min(0),points.max(0)
    hull_vertices=[_vertices(path) for path in spec.get('collision_objs',[])]
    collision_points=((np.concatenate(hull_vertices)-center)@rotation.T) if hull_vertices else points
    work=np.array([upper[0]-.006,0.,0.])
    if spec['object_id']=='025_mug':work=np.array([0.,0.,upper[2]])
    if spec['object_id']=='040_large_marker':work=np.array([upper[0],0.,0.])
    fraction={'031_spoon':.65,'033_spatula':.66,'030_fork':.75}.get(spec['object_id'],0.)
    working_min_x=upper[0]-.0025 if spec['object_id']=='040_large_marker' else lower[0]+fraction*(upper[0]-lower[0])
    return {'center':center,'rotation':rotation,'lower':lower,'upper':upper,'work':work,
            'work_definition':('Approximate positive-X end-plane approach anchor; center can be recessed. Actual contact is measured separately.'
                if spec['object_id']=='040_large_marker' else 'Approximate working-area approach anchor; actual contact is measured separately.'),
            'collision_lower':collision_points.min(0),'collision_upper':collision_points.max(0),
            'working_min_x':float(working_min_x)}


def _compose(task_id,spec,seed,allow_unqualified):
    if not allow_unqualified and not spec.get('qualified'):
        raise ValueError('A qualified collision/working-feature asset is required')
    if spec.get('source_units')!='m' or not spec.get('mass_kg',0)>0:
        raise ValueError('Metric geometry and a positive declared mass are required')
    meta=geometry_metadata(spec)
    root=ET.fromstring(scene.scene_xml(0));root.set('model','public_scan_'+task_id)
    world=root.find('worldbody')
    for element in list(world):
        name=element.get('name','')
        if name.startswith(('rack_','hammer','button')):world.remove(element)
    camera=np.array([.90,.50,.65]);look=np.array([.50,0.,.23])
    camera_z=camera-look;camera_z/=np.linalg.norm(camera_z)
    camera_x=np.cross([0.,0.,1.],camera_z);camera_x/=np.linalg.norm(camera_x)
    camera_y=np.cross(camera_z,camera_x)
    ET.SubElement(world,'camera',name='work_closeup',pos=_numbers(camera),
                  xyaxes=_numbers(np.r_[camera_x,camera_y]),fovy='45')
    root.find('option').set('iterations','100')
    extra={}
    asset=root.find('asset')
    offset=np.random.default_rng(seed).uniform(-.005,.005,2) if seed else np.zeros(2)
    tool_position=np.array([.53+offset[0],-.12+offset[1],.255])
    lower,upper=meta['lower'],meta['upper'];dimensions=upper-lower
    center,rotation=meta['center'],meta['rotation']
    # The native scan is kept verbatim; geom transforms apply its rigid change.
    geom_position=-rotation@center;quat=_quaternion(rotation)
    hulls=spec.get('collision_objs') or ([spec['visual_obj']] if allow_unqualified else [])
    body=ET.SubElement(world,'body',name='study_tool',pos=_numbers(tool_position))
    ET.SubElement(body,'freejoint',name='study_tool_free')
    inertia=float(spec['mass_kg'])/12*np.array([dimensions[1]**2+dimensions[2]**2,
        dimensions[0]**2+dimensions[2]**2,dimensions[0]**2+dimensions[1]**2])
    ET.SubElement(body,'inertial',pos=_numbers((lower+upper)/2),mass=str(spec['mass_kg']),
                  diaginertia=_numbers(np.maximum(inertia,1e-9)))
    extra['study_visual.obj']=Path(spec['visual_obj']).read_bytes()
    ET.SubElement(asset,'mesh',name='study_visual_mesh',file='study_visual.obj')
    visual=dict(name='study_visual',type='mesh',mesh='study_visual_mesh',pos=_numbers(geom_position),
        quat=_numbers(quat),contype='0',conaffinity='0',mass='0',group='1',rgba='.72 .72 .72 1')
    texture=spec.get('texture_png')
    if texture:
        extra['study_texture.png']=Path(texture).read_bytes()
        ET.SubElement(asset,'texture',name='study_texture',type='2d',file='study_texture.png')
        ET.SubElement(asset,'material',name='study_material',texture='study_texture',specular='.15')
        visual['material']='study_material';visual['rgba']='1 1 1 1'
    ET.SubElement(body,'geom',**visual)
    for i,path in enumerate(hulls):
        key=f'study_hull_{i}.obj';extra[key]=Path(path).read_bytes()
        ET.SubElement(asset,'mesh',name=f'study_hull_{i}',file=key)
        ET.SubElement(body,'geom',name=f'tool_collision_{i}',type='mesh',mesh=f'study_hull_{i}',
            pos=_numbers(geom_position),quat=_numbers(quat),mass='0',group='3',
            friction='.6 .005 .0001',rgba='.8 .3 .1 .25',solref='.004 1')
    ET.SubElement(body,'site',name='study_work',pos=_numbers(meta['work']),size='.004',rgba='0 1 0 .6')
    # Narrow supports leave the grasp region exposed; they do not attach the tool.
    for i,fraction in enumerate((-.25,.25)):
        support_x=tool_position[0]+fraction*dimensions[0]
        top=tool_position[2]+lower[2]-.0002
        ET.SubElement(world,'geom',name=f'acq_rack_{i}',type='box',
            pos=_numbers([support_x,tool_position[1],(.14+top)/2]),
            size=_numbers([.006,max(.018,dimensions[1]/2+.006),(top-.14)/2]),
            rgba='.24 .3 .34 1',friction='.6 .005 .0001')
    # An ordinary flat receiver. Walls are separate geoms, leaving the interior.
    ET.SubElement(world,'geom',name='goal_floor',type='box',pos=_numbers([*GOAL[:2],.16]),
                  size='.055 .055 .01',rgba='.12 .3 .65 1')
    for i,(dx,dy,sx,sy) in enumerate(((-.057,0,.002,.057),(.057,0,.002,.057),(0,-.057,.057,.002),(0,.057,.057,.002))):
        ET.SubElement(world,'geom',name=f'goal_wall_{i}',type='box',
                      pos=_numbers([GOAL[0]+dx,GOAL[1]+dy,.18]),size=_numbers([sx,sy,.01]),rgba='.12 .3 .65 1')
    if task_id=='marker_button_press':
        ET.SubElement(world,'geom',name='task_button_base',type='cylinder',pos='.45 .12 .18',size='.04 .04',rgba='.2 .3 .35 1')
        button=ET.SubElement(world,'body',name='task_button',pos='.45 .12 .24',gravcomp='1')
        ET.SubElement(button,'joint',name='study_button_slide',type='slide',axis='0 0 1',
                      range='-.012 0',stiffness='200',damping='.5')
        ET.SubElement(button,'geom',name='task_button_cap',type='cylinder',size='.025 .008',mass='.025',rgba='.1 .7 .3 1')
    else:
        targets=3 if task_id=='mug_pour_transfer' else 1
        if task_id!='mug_pour_transfer':
            ET.SubElement(world,'geom',name='source_platform',type='box',pos='.43 .035 .16',size='.04 .035 .02',rgba='.42 .44 .46 1')
        for i in range(targets):
            position=SOURCE.copy()
            if task_id=='mug_pour_transfer':
                # Native mug horizontal center is checked visually before freeze.
                position=tool_position+np.array([-.012+(i-1)*.011,0.,lower[2]+.017])
            target=ET.SubElement(world,'body',name=f'target_{i}',pos=_numbers(position))
            ET.SubElement(target,'freejoint',name=f'target_free_{i}')
            if task_id=='spatula_lift_transfer':
                ET.SubElement(target,'geom',name=f'target_geom_{i}',type='box',size='.019 .014 .003',mass='.01',rgba='1 .65 .1 1')
            elif task_id=='fork_hook_transfer':
                for j in range(16):
                    a,b=2*math.pi*j/16,2*math.pi*(j+1)/16
                    ends=[.016*math.cos(a),.016*math.sin(a),0,.016*math.cos(b),.016*math.sin(b),0]
                    ET.SubElement(target,'geom',name=f'target_geom_{i}_{j}',type='capsule',fromto=_numbers(ends),size='.0025',mass=str(.005/16),rgba='1 .65 .1 1')
            else:ET.SubElement(target,'geom',name=f'target_geom_{i}',type='sphere',size='.0045',mass='.001',rgba='1 .65 .1 1')
    return ET.tostring(root,encoding='unicode'),extra,meta


def make_study_model(task_id,asset_spec=None,seed=0,allow_unqualified=False):
    if task_id=='mug_pour_transfer' and not allow_unqualified:
        raise ValueError(MUG_UNQUALIFIED)
    spec=asset_for(task_id,asset_spec)
    xml,extra,_=_compose(task_id,spec,seed,allow_unqualified)
    assets={}
    for folder in ('franka_emika_panda','shadow_hand'):
        for path in (scene.ROOT/'assets/vendor'/folder/'assets').iterdir():
            assets[f'{folder}_{path.name}']=path.read_bytes()
    assets.update(extra)
    model=mujoco.MjModel.from_xml_string(xml,assets=assets);data=mujoco.MjData(model)
    for i,value in enumerate(scene.PANDA_HOME,1):data.joint(f'joint{i}').qpos[0]=value
    mujoco.mj_forward(model,data);data.ctrl[:]=data.actuator_length
    return model,data


class StudyRuntime(HandRuntime):
    def __init__(self,task_id,asset_spec=None,seed=0,allow_unqualified=False):
        if task_id=='mug_pour_transfer' and not allow_unqualified:
            raise ValueError(MUG_UNQUALIFIED)
        self.task_id=task_id;self.asset_spec=asset_for(task_id,asset_spec)
        self.geometry=geometry_metadata(self.asset_spec)
        super().__init__(seed,lambda n:make_study_model(task_id,self.asset_spec,n,allow_unqualified),'study_tool')

    def _working_surface(self,point,normal):
        """Classify actual contact points and tool-outward normals in body axes."""
        point,normal=np.asarray(point),np.asarray(normal)
        if self.task_id=='marker_button_press':
            if abs(point[0]-self.geometry['upper'][0])<=.0025 and normal[0]>=.8:
                return 'flat_end'
            return None
        if self.task_id!='mug_pour_transfer':
            return 'working_end' if point[0]>=self.geometry['working_min_x'] else None
        # Static cavity point probes do not validate an interior surface mask.
        return None

    def _inside_mug(self,point):
        """No validated whole-bead containment volume exists for this candidate."""
        return False

    def physical_sample(self):
        model,data=self.model,self.data;tool=model.body('study_tool').id
        position=data.body(tool).xpos;rotation=data.body(tool).xmat.reshape(3,3)
        groups=set();support=set();robotfixture=False;robottarget=False;handrack=False;armrack=False
        peak=depth=0.;workingbutton=otherbutton=False;armtool=False
        count=0 if self.task_id=='marker_button_press' else (3 if self.task_id=='mug_pour_transfer' else 1)
        info=[{'working':set(),'source':set(),'goal':False,'other':False} for _ in range(count)]
        for cid,c in enumerate(data.contact):
            f=np.zeros(6);mujoco.mj_contactForce(model,data,cid,f)
            peak=max(peak,float(f[0]));depth=max(depth,-float(c.dist))
            if f[0]<=.00001:continue
            g=[int(c.geom1),int(c.geom2)];b=[int(model.geom_bodyid[x]) for x in g]
            names=[model.geom(x).name or '' for x in g];bodies=[model.body(x).name or '' for x in b]
            local=rotation.T@(c.pos-position)
            for side in (0,1):
                other=1-side;robot=bodies[side].startswith(('rh_','link'))
                if robot and names[other].startswith('target_'):robottarget=True
                if robot and names[other].startswith(('goal_','source_platform','task_button')):robotfixture=True
                if robot and names[other].startswith('acq_rack'):
                    if bodies[side].startswith('rh_'):handrack=True
                    else:armrack=True
                if b[side]==tool:
                    normal=contact_normal_from_tool(c.frame,side,rotation)
                    working=self._working_surface(local,normal)
                    label=None
                    for prefix,group in [('rh_th','thumb'),('rh_ff','index'),('rh_mf','middle'),('rh_rf','ring'),('rh_lf','little'),('rh_palm','palm')]:
                        if bodies[other].startswith(prefix):label=group
                    if label:groups.add(label)
                    elif bodies[other].startswith(('link','rh_')):armtool=True
                    if b[other]==0:support.add(names[other])
                    if names[other]=='task_button_cap':
                        if working:workingbutton=True
                        else:otherbutton=True
                if bodies[side].startswith('target_'):
                    index=int(bodies[side].split('_')[1]);entry=info[index]
                    if b[other]==0 and names[other]!='goal_floor':entry['source'].add(names[other])
                    if names[other]=='goal_floor':entry['goal']=True
                    if b[other]==tool:
                        normal=contact_normal_from_tool(c.frame,other,rotation)
                        working=self._working_surface(local,normal)
                        if working:entry['working'].add(working)
                        else:entry['other']=True
        palm=data.site('palm_frame');palm_r=palm.xmat.reshape(3,3)
        targets=[];work=data.site('study_work').xpos
        for i,entry in enumerate(info):
            target=data.body(f'target_{i}');local=rotation.T@(target.xpos-position)
            inside=self._inside_mug(local) if self.task_id=='mug_pour_transfer' else False
            # A bounding region encloses every declared working surface. Its
            # separation is a conservative lower bound, never overstated as
            # the exact distance to the scanned surface.
            work_lower=self.geometry['collision_lower'].copy()
            work_upper=self.geometry['collision_upper']
            if self.task_id!='mug_pour_transfer':work_lower[0]=self.geometry['working_min_x']
            delta=np.maximum(work_lower-local,0)+np.maximum(local-work_upper,0)
            target_radius=(.024 if self.task_id=='spatula_lift_transfer' else
                           .019 if self.task_id=='fork_hook_transfer' else .0045)
            clearance=max(0.,float(np.linalg.norm(delta))-target_radius)
            targets.append({'id':f'target_{i}','pos_m':target.xpos.tolist(),
                'speed_m_s':float(np.linalg.norm(target.cvel[3:])),
                'source_support_contacts':sorted(entry['source']),'goal_support':entry['goal'],
                'working_end_contacts':sorted(entry['working']),'other_tool_contact':entry['other'],
                'goal_distance_xy_m':float(np.linalg.norm(target.xpos[:2]-GOAL[:2])),
                'working_end_clearance_m':clearance, 'inside_tool':inside})
        sample={'time_s':float(data.time),'tool_pos_m':position.tolist(),'tool_quat_wxyz':data.body(tool).xquat.tolist(),
            'tool_palm_relative_pos_m':(palm_r.T@(position-palm.xpos)).tolist(),
            'tool_palm_relative_quat_wxyz':_quaternion(palm_r.T@rotation).tolist(),
            'hand_tool_contacts':sorted(groups),'tool_support_contacts':sorted(support),
            'hand_rack_contact':handrack,'arm_rack_contact':armrack,'arm_tool_contact':armtool,'robot_fixture_contact':robotfixture,
            'robot_target_contact':robottarget,'max_contact_force_n':peak,'max_penetration_m':max(0.,depth),
            'unauthorized_state_write':False,'applied_object_force':bool(np.any(data.qfrc_applied) or np.any(data.xfrc_applied)),
            'grasp_attachment':bool(model.neq),'targets':targets}
        if self.task_id=='mug_pour_transfer':sample['mug_tilt_rad']=float(math.acos(np.clip(rotation[2,2],-1,1)))
        if self.task_id=='mug_pour_transfer':sample['task_qualification_error']=MUG_UNQUALIFIED
        if self.task_id=='marker_button_press':
            joint=data.joint('study_button_slide')
            button_local=rotation.T@(data.geom('task_button_cap').xpos-position)
            work_lower=self.geometry['collision_lower'].copy();work_lower[0]=self.geometry['working_min_x']
            delta=np.maximum(work_lower-button_local,0)+np.maximum(button_local-self.geometry['collision_upper'],0)
            button_clearance=max(0.,float(np.linalg.norm(delta))-math.hypot(.025,.008))
            sample.update(button_displacement_m=max(0.,-float(joint.qpos[0])),button_speed_m_s=abs(float(joint.qvel[0])),
                working_end_button_contact=workingbutton,other_tool_button_contact=otherbutton,
                button_working_end_clearance_m=button_clearance)
        return sample

    def observe(self):
        sample=self.physical_sample()
        return {'mode':'state_assisted_simulator','task_id':self.task_id,'time_s':float(self.data.time),
            'robot':self.robot_observation(),'tool':{'object_id':self.asset_spec['object_id'],
             'position_m':sample['tool_pos_m'],'quat_wxyz':sample['tool_quat_wxyz'],
             'working_end_m':self.data.site('study_work').xpos.tolist(),
              'working_end_definition':self.geometry['work_definition'],
             'bbox_local_m':[self.geometry['lower'].tolist(),self.geometry['upper'].tolist()],
             'working_region_min_local_x_m':self.geometry['working_min_x'],
              'working_contact_definition':('Contact within 2.5 mm of positive-X end plane and tool-outward normal X >= 0.8.'
                  if self.task_id=='marker_button_press' else
                  MUG_UNQUALIFIED+'; no interior contact or containment labels emitted.'
                  if self.task_id=='mug_pour_transfer' else 'Contact in declared positive-X working region.'),
             'initial_height_m':self.initial_height_m,'mass_kg':self.asset_spec['mass_kg'],
             'physics_basis':'published mass; uniform bounding-box COM/inertia estimate; friction .6 assumed'},
            'goal_m':GOAL.tolist(),'contacts':sample,'last_action':self.last_result}

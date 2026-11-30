"""Frozen OPEN scratch guards and complete compiled-support witnesses."""
import hashlib
import itertools
import numpy as np
import mujoco

def separation_certificate(points_a,points_b,axes=np.eye(3),required_gap_m=.001):
    a=np.asarray(points_a,dtype=np.float64)
    b=np.asarray(points_b,dtype=np.float64)
    directions=np.asarray(axes,dtype=np.float64)
    margin=float(required_gap_m)
    for name,array in (('points_a',a),('points_b',b),('axes',directions)):
        if array.ndim!=2 or array.shape[1]!=3 or not len(array) or not np.isfinite(array).all():
            raise ValueError(name+' must be a nonempty finite[N,3] array')
    if not np.isfinite(margin) or margin<0:
        raise ValueError('Required gap must be finite and nonnegative')
    scales=np.abs(directions).max(axis=1)
    if np.any(scales==0):
        raise ValueError('Separation axes must be nonzero')
    scaled=directions/scales[:,None]
    normalized=scaled/np.linalg.norm(scaled,axis=1)[:,None]
    best=None
    with np.errstate(over='ignore',invalid='ignore'):
        for index,axis in enumerate(normalized):
            pa=a@axis;pb=b@axis
            if not np.isfinite(pa).all() or not np.isfinite(pb).all():
                return None
            forward=float(pb.min()-pa.max());backward=float(pa.min()-pb.max())
            gap=max(forward,backward)
            if not np.isfinite(gap):
                return None
            if gap>0 and (best is None or gap>best[0]):
                if backward>forward:
                    axis=-axis;pa=-pa;pb=-pb
                best=(gap,index,axis,pa,pb)
        if best is None:
            return None
        gap,index,axis,pa,pb=best
        # Each three-term dot product is bounded by its sum of absolute
        # products. 16 epsilon conservatively covers both interval endpoints.
        scale_a=float((np.abs(a)@np.abs(axis)).max())
        scale_b=float((np.abs(b)@np.abs(axis)).max())
        eps=np.finfo(np.float64).eps
        projection_guard=16*eps*max(1.,scale_a+scale_b)
        # The represented normalized axis need not have length exactly one.
        norm_upper=np.nextafter(float(np.linalg.norm(axis))*(1+8*eps),np.inf)
        lower=float(np.nextafter((gap-projection_guard)/norm_upper,-np.inf))
    if not np.isfinite(lower) or lower<=margin:
        return None
    return dict(axis_world=axis.tolist(),axis_index=index,raw_gap_m=gap,
        lower_bound_m=lower,roundoff_guard_m=float(gap-lower),required_gap_m=margin,
        intervals_m=dict(a=[float(pa.min()),float(pa.max())],b=[float(pb.min()),float(pb.max())]),
        extreme_indices=dict(a_min=int(pa.argmin()),a_max=int(pa.argmax()),b_min=int(pb.argmin()),b_max=int(pb.argmax())),
        counts=dict(a=len(a),b=len(b),axes=len(directions)))

def _local_support(model,gid):
    kind=int(model.geom_type[gid]);metadata={'geom_id':int(gid),'geom_type':kind}
    if kind==7:
        mesh=int(model.geom_dataid[gid])
        if mesh<0 or mesh>=len(model.mesh_vertadr): raise ValueError('Invalid compiled mesh index')
        start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
        if start<0 or count<=0 or start+count>len(model.mesh_vert): raise ValueError('Incomplete compiled mesh support')
        points=np.array(model.mesh_vert[start:start+count],copy=True)
        metadata.update(mesh_id=mesh,mesh_vertex_adr=start,mesh_vertex_count=count)
        if count<=0 or len(points)!=count: raise ValueError('Incomplete compiled mesh support')
    elif kind==6:
        size=np.asarray(model.geom_size[gid],dtype=float)
        if size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<=0):
            raise ValueError('Invalid compiled box half extents')
        points=np.array(list(itertools.product((-1.,1.),repeat=3)))*size
        metadata['box_half_extents_m']=size.tolist()
    else:
        return None
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Invalid complete compiled support')
    metadata.update(point_count=len(points),dtype=str(points.dtype),
        local_points_sha256=hashlib.sha256(points.tobytes(order='C')).hexdigest(),
        archive_key='geom_'+str(gid)+'_local_points')
    return points,metadata

def _world(points,data,gid):
    rotation=np.array(data.geom_xmat[gid],dtype=float,copy=True).reshape(3,3)
    position=np.array(data.geom_xpos[gid],dtype=float,copy=True)
    if not np.isfinite(rotation).all() or not np.isfinite(position).all():
        raise ValueError('Invalid compiled geometry world frame')
    return points@rotation.T+position,rotation,position

def support_points(model,data,gid):
    support=_local_support(model,gid)
    if support is None: return None
    points,metadata=support
    return _world(points,data,gid)[0],metadata

def _raw_gaps(a,b,axes):
    axes=np.asarray(axes,dtype=float);axes=axes/np.linalg.norm(axes,axis=1)[:,None]
    pa,pb=a@axes.T,b@axes.T
    return np.maximum(pb.min(axis=0)-pa.max(axis=0),pa.min(axis=0)-pb.max(axis=0)).tolist()

class CompiledZeroCertificate:
    def __init__(self):
        self.supports={};self.queries=[]

    def __call__(self,model,data,a,b):
        for gid in (a,b):
            if gid not in self.supports:
                result=_local_support(model,gid)
                if result is None:
                    self.queries.append(dict(geom_ids=[a,b],unsupported_geom_id=gid,certificate=None))
                    return None
                points,metadata=result
                self.supports[gid]=dict(metadata,local_points=points)
        pa,ra,xa=_world(self.supports[a]['local_points'],data,a)
        pb,rb,xb=_world(self.supports[b]['local_points'],data,b)
        axes=np.eye(3);certificate=separation_certificate(pa,pb,axes)
        query=dict(geom_ids=[a,b],world_xyz_raw_gaps_m=_raw_gaps(pa,pb,axes),
            geom_axes_raw_gaps_m=None,geom_positions_world_m=[xa.tolist(),xb.tolist()],
            geom_rotations_world=[ra.tolist(),rb.tolist()],
            support_keys=[self.supports[g]['archive_key'] for g in (a,b)])
        family='world_xyz'
        if certificate is None:
            axes=np.vstack((ra.T,rb.T))
            query['geom_axes_raw_gaps_m']=_raw_gaps(pa,pb,axes)
            certificate=separation_certificate(pa,pb,axes)
            family='geom_axes'
        if certificate is not None:
            certificate=dict(certificate,axis_family=family,
                compiled_point_counts=[len(pa),len(pb)],support_keys=query['support_keys'])
        query['certificate']=certificate
        self.queries.append(query)
        return certificate

def path_clearances(runtime,arm_qpos_sequence,hand_qpos=None,cap=.03,zero_certificate=None):
    path=np.asarray(arm_qpos_sequence,dtype=float)
    cap=float(cap)
    if path.ndim!=2 or path.shape[1]!=7 or not len(path) or not np.isfinite(path).all():
        raise ValueError('Arm path must be a nonempty finite[N,7] array')
    if not np.isfinite(cap) or cap<=0:
        raise ValueError('Distance cap must be finite and positive')
    model,data=runtime.model,runtime.data
    hand_addresses={}
    for name,value in (hand_qpos or {}).items():
        if not name.startswith('rh_') or not np.isfinite(float(value)):
            raise ValueError('Overrides must be finite named hand-joint qpos')
        hand_addresses[int(model.joint(name).qposadr[0])]=float(value)
    before={name:np.array(getattr(data,name),copy=True) for name in ('qpos','qvel','ctrl')}
    time_s=float(data.time)
    bodies=[model.body(int(model.geom_bodyid[i])).name for i in range(model.ngeom)]
    active=[i for i in range(model.ngeom) if model.geom_contype[i]]
    hand=[i for i in active if bodies[i].startswith('rh_')]
    rack=[i for i in active if bodies[i]=='tool_rack']
    tool=[i for i in active if bodies[i] in ('tweezers','tweezer_leaf')]
    groups=dict(hand_rack=[(a,b) for a in hand for b in rack],
        hand_tool=[(a,b) for a in hand for b in tool],
        rf_tool=[(a,b) for a in hand if bodies[a].startswith('rh_rf') for b in tool],
        lf_tool=[(a,b) for a in hand if bodies[a].startswith('rh_lf') for b in tool],
        rf_proximal_palm=[(a,b) for a in hand if bodies[a]=='rh_rfproximal'
                          for b in hand if bodies[b]=='rh_palm'])
    pairs=list(dict.fromkeys(pair for group in groups.values() for pair in group))
    minima={name:None for name in groups}
    samples=[];zero_queries=[];native_queries=culled_pairs=0
    try:
        scratch=mujoco.MjData(model)
        for index,arm in enumerate(path):
            scratch.qpos[:]=data.qpos
            scratch.qpos[runtime.arm_qadr]=arm
            for address,value in hand_addresses.items():
                scratch.qpos[address]=value
            mujoco.mj_kinematics(model,scratch)
            distances={}
            for a,b in pairs:
                certificate=None
                radius_a,radius_b=float(model.geom_rbound[a]),float(model.geom_rbound[b])
                bound=float(np.linalg.norm(scratch.geom_xpos[a]-scratch.geom_xpos[b]))-radius_a-radius_b
                if radius_a>0 and radius_b>0 and np.isfinite(bound) and bound>cap:
                    native,distance,queried=cap,cap,False
                    culled_pairs+=1
                else:
                    endpoints=np.full(6,np.nan) if zero_certificate is not None else None
                    native=float(mujoco.mj_geomDistance(model,scratch,a,b,cap,endpoints))
                    if not np.isfinite(native):
                        raise ValueError('Native geometry distance must be finite')
                    distance,queried=min(native,cap),True
                    native_queries+=1
                    if native==0. and zero_certificate is not None:
                        certificate=zero_certificate(model,scratch,a,b)
                        if certificate is not None:
                            lower=float(certificate['lower_bound_m'])
                            if not np.isfinite(lower) or lower<=.001:
                                raise ValueError('Zero certificate must prove a lower bound strictly greater than 1mm')
                            distance=min(lower,cap)
                        zero_queries.append(dict(sample=index,geom_ids=[a,b],native_distance_m=native,
                            native_fromto=endpoints.tolist() if np.isfinite(endpoints).all() else None,
                            distance_m=distance,clearance_certificate=certificate))
                distances[a,b]=(distance,queried,native,certificate)
            clearances={}
            for name,group in groups.items():
                if not group:
                    clearances[name]=None
                    continue
                a,b=min(group,key=lambda pair:distances[pair][0])
                distance,queried,native,certificate=distances[a,b]
                item=dict(distance_m=distance,capped=distance>=cap,narrowphase_queried=queried,
                    geom_ids=[a,b],geom_names=[model.geom(g).name for g in (a,b)],
                    bodies=[bodies[a],bodies[b]])
                if zero_certificate is not None:
                    item.update(native_distance_m=native,clearance_certificate=certificate)
                clearances[name]=item
                if minima[name] is None or distance<minima[name]['distance_m']:
                    minima[name]=dict(item,sample=index)
            samples.append(dict(sample=index,arm_qpos=arm.tolist(),clearances=clearances))
        return dict(cap_m=cap,hand_pose_source='actual_runtime' if hand_qpos is None else 'provided_joint_qpos',
            pair_counts={name:len(group) for name,group in groups.items()},samples=samples,minimum=minima,
            native_queries=native_queries,culled_pairs=culled_pairs,exact_zero_queries=zero_queries,
            actual_runtime_unchanged=True)
    finally:
        if float(data.time)!=time_s or any(not np.array_equal(getattr(data,name),value) for name,value in before.items()):
            raise RuntimeError('Scratch path query changed actual runtime state')

def finger_pose(controls,curves,split='empirical',legacy=None):
    pose={name.replace('rh_A_','rh_'):float(value) for name,value in controls.items() if not name.endswith('J0')}
    for finger in ('FF','MF','RF','LF'):
        channel=f'rh_A_{finger}J0'
        if channel not in controls:
            continue
        total=controls[channel]
        if finger in ('RF','LF') or split=='half':
            q2=total/2
        elif split=='legacy_fk01':
            q2=float(np.interp(total,legacy['curve_sum'],legacy['curve_q2']))
        else:
            q2=float(np.interp(total,*curves[finger]))
        q2=float(np.clip(q2,max(0.,total-1.5708),min(total,1.5708)))
        pose[f'rh_{finger}J2']=q2
        pose[f'rh_{finger}J1']=total-q2
    return pose

def static_preflight(runtime,grasp,nominal_hand,measured_hand,certificates):
    data=runtime.data
    before={name:np.array(getattr(data,name),copy=True) for name in ('qpos','qvel','ctrl')}
    time_s=float(data.time)
    report=dict(passed=False,qualified=False,physics_steps=0,assumptions=[],
        continuous_path_clearance_proved=False,
        assumption='17fixedpalmIKposes each; nominal or old measured24hand/wrist scalars in scratch only; fresh tool/object/reset untouched')
    try:
        palm=np.asarray(data.body('tweezers').xpos)+np.asarray(grasp['palm_offset_world_m'])
        for label,hand in (('nominal',nominal_hand),('measured10',measured_hand)):
            branch=dict(name=label,passed=False,hand_qpos=dict(hand));report['assumptions'].append(branch)
            command=data.ctrl.copy()
            for name,value in grasp['pregrasp_actuators'].items(): command[runtime.actuator_ids[name]]=value
            for name in ('rh_WRJ1','rh_WRJ2'):
                command[runtime.actuator_ids[name.replace('rh_','rh_A_',1)]]=hand[name]
            path=[];seed=None
            for height in np.linspace(.08,0,17):
                seed=runtime._ik(palm+[0,0,height],grasp['palm_quat_wxyz'],command,seed=seed)
                path.append(seed.copy())
            certificate=CompiledZeroCertificate();certificates['preflight_'+label]=certificate
            geometry=path_clearances(runtime,np.asarray(path),hand,zero_certificate=certificate)
            zeros=geometry['exact_zero_queries']
            if len(zeros)!=len(certificate.queries): raise RuntimeError('Preflight zero witness accounting differs')
            for zero,query in zip(zeros,certificate.queries): zero['compiled_support_query']=query
            limits=dict(hand_tool=.001,hand_rack=.001,rf_proximal_palm=.00025)
            passed=all(geometry['minimum'][name] is not None and geometry['minimum'][name]['distance_m']>=limit
                       for name,limit in limits.items())
            branch.update(passed=passed,wrist_ik_controls={name:hand[name] for name in ('rh_WRJ1','rh_WRJ2')},
                thresholds_m=limits,minimum=geometry['minimum'],arm_path_qpos=np.asarray(path).tolist(),geometry=geometry)
        report['passed']=all(branch['passed'] for branch in report['assumptions'])
    except Exception as exc:
        report.update(error=f'{type(exc).__name__}: {exc}')
    finally:
        unchanged=float(data.time)==time_s and all(np.array_equal(getattr(data,name),value) for name,value in before.items())
        report['actual_runtime_unchanged']=unchanged
        if not unchanged: raise RuntimeError('Translated preflight changed actual runtime state')
    return report

def check_open_action(runtime,reference,action,*,zero_certificate=None):
    if reference.phase>2 or action['targets']:
        return dict(checked=False,stage=action['memory'],phase=reference.phase,
            reason='joint-changing approach or intentional grasp; physical quality guards remain active')
    data=runtime.data
    before={name:np.array(getattr(data,name),copy=True) for name in ('qpos','qvel','ctrl')}
    time_s=float(data.time)
    try:
        _,_,target=runtime._validate(action)
        start=data.qpos[runtime.arm_qadr].copy()
        destination=target[runtime.arm_aids]
        arm_path=start+np.linspace(0,1,11)[:,None]*(destination-start)
        # None deliberately keeps EVERY measured hand joint, including wrist
        # sag and tendon redistribution, rather than the nominal target pose.
        geometry=path_clearances(runtime,arm_path,hand_qpos=None,zero_certificate=zero_certificate)
        thresholds=dict(hand_tool=.001,hand_rack=.001,rf_proximal_palm=.00025)
        passed=all(geometry['minimum'][name] is not None
                   and geometry['minimum'][name]['distance_m']>=limit for name,limit in thresholds.items())
        return dict(checked=True,passed=passed,time_s=time_s,stage=action['memory'],phase=reference.phase,
            measured_hand_used=True,thresholds_m=thresholds,minimum=geometry['minimum'],
            samples=geometry['samples'],exact_zero_queries=geometry['exact_zero_queries'],actual_runtime_unchanged=True,
            path_assumption='11 linear measured-arm-q to validated IK actuator-target samples; dynamic response and control-ramp timing are not proved',
            continuous_physical_clearance_proved=False)
    finally:
        if float(data.time)!=time_s or any(not np.array_equal(getattr(data,name),value) for name,value in before.items()):
            raise RuntimeError('OPEN approach geometry guard changed actual runtime state')

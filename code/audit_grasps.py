"""CPU audit of material-point retention, opposing jaws, joint limits and table clearance.

Uses the supplied MJCF and recorded hand poses (or offline FK if unavailable).
Reports geometric evidence separately from actual force/friction verification.
Does not load Genesis, create a GPU context, move objects or change simulation files.
"""
from __future__ import annotations
import argparse, ast, itertools, json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
DEFAULT_SETUP = (("left", (-.60,-.28,.75),55.,None), ("right",(.30,.24,.75),-125.,None))
SIGNS = np.array(list(itertools.product([-1.,1.],repeat=3)))


def source_setup(run):
    source=run/'source/ipc_probe.py'
    if source.exists():
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='setup' for t in node.targets):
                try:return ast.literal_eval(node.value),str(source)
                except (ValueError,TypeError):pass
    return DEFAULT_SETUP,'documented default independent reconstruction'


def transform_points(points, matrix):
    return np.asarray(points)@matrix[:3,:3].T+matrix[:3,3]


def make_transform(p,R):
    out=np.eye(4);out[:3,:3]=R;out[:3,3]=p;return out


def collision_vertices(model,g):
    """Local collision vertices; primitives are exact for boxes, sampled otherwise."""
    typ=model.geom_type[g];size=model.geom_size[g]
    if typ==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh]
        return model.mesh_vert[a:a+n].copy()
    if typ==mujoco.mjtGeom.mjGEOM_BOX:return SIGNS*size
    if typ==mujoco.mjtGeom.mjGEOM_SPHERE:return np.vstack([np.eye(3),-np.eye(3)])*size[0]
    if typ in (mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_CAPSULE):
        angle=np.linspace(0,2*np.pi,32,endpoint=False);h=size[1];r=size[0]
        ring=np.c_[r*np.cos(angle),r*np.sin(angle),np.zeros(32)]
        points=np.vstack([ring+[0,0,h],ring-[0,0,h]])
        if typ==mujoco.mjtGeom.mjGEOM_CAPSULE:points=np.vstack([points,[0,0,h+r],[0,0,-h-r]])
        return points
    return None


def reconstruct(data,model,setup,table):
    times=data['time'];q=data['qpos'];T,A=q.shape[:2];md=mujoco.MjData(model)
    hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'hand')
    fids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ('left_finger','right_finger')]
    geoms=[g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    vertices={g:collision_vertices(model,g) for g in geoms};vertices={g:v for g,v in vertices.items() if v is not None}
    pads=[g for g in geoms if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX and model.geom_bodyid[g] in fids]
    mainpads=[max([g for g in pads if model.geom_bodyid[g]==f],key=lambda g:np.prod(model.geom_size[g])) for f in fids]
    def local_geom_vertices(g):
        R=Rotation.from_quat(model.geom_quat[g][[1,2,3,0]]).as_matrix()
        return vertices[g]@R.T+model.geom_pos[g]
    padvertices=[np.concatenate([local_geom_vertices(g) for g in pads if model.geom_bodyid[g]==f]) for f in fids]
    fingervertices=[np.concatenate([local_geom_vertices(g) for g in vertices if model.geom_bodyid[g]==f]) for f in fids]
    padface=[]
    for g in mainpads:
        # Local mesh for inner pad rectangle and outward normal, in the finger frame.
        R=Rotation.from_quat(model.geom_quat[g][[1,2,3,0]]).as_matrix()
        p=model.geom_pos[g]+R@np.array([0,-model.geom_size[g,1],0])
        padface.append((p,R[:,1],R[:,0],R[:,2],float(model.geom_size[g,0]),float(model.geom_size[g,2])))
    htf=np.zeros((T,A,4,4));ftf=np.zeros((T,A,2,4,4));fkhand=np.zeros_like(htf)
    clear=np.full((T,A),np.inf);pclear=np.full((T,A),np.inf);wgeom=np.full((T,A),-1,int)
    recorded='hand_pose' in data
    for i in range(T):
        for arm in range(A):
            md.qpos[:]=q[i,arm];mujoco.mj_forward(model,md)
            base=np.asarray(setup[arm][1]);Rb=Rotation.from_euler('z',setup[arm][2],degrees=True).as_matrix()
            fk=make_transform(Rb@md.xpos[hand]+base,Rb@md.xmat[hand].reshape(3,3));fkhand[i,arm]=fk
            if recorded:
                h=data['hand_pose'][i,arm];htf[i,arm]=make_transform(h[:3],Rotation.from_quat(h[3:][[1,2,3,0]]).as_matrix())
            else:htf[i,arm]=fk
            for j,f in enumerate(fids):
                Tlocal=np.linalg.inv(make_transform(md.xpos[hand],md.xmat[hand].reshape(3,3)))@make_transform(md.xpos[f],md.xmat[f].reshape(3,3))
                ftf[i,arm,j]=htf[i,arm]@Tlocal
            for g,v in vertices.items():
                vg=(v@md.geom_xmat[g].reshape(3,3).T+md.geom_xpos[g])@Rb.T+base
                footprint=(np.abs(vg[:,0]-table['xy'][0])<=table['size_xy'][0]/2)&(np.abs(vg[:,1]-table['xy'][1])<=table['size_xy'][1]/2)
                if not footprint.any():continue
                c=vg[footprint,2].min()-table['z']
                if c<clear[i,arm]:clear[i,arm]=c;wgeom[i,arm]=g
                if g in pads:pclear[i,arm]=min(pclear[i,arm],c)
    diff=np.linalg.norm(htf[...,:3,3]-fkhand[...,:3,3],axis=-1)
    return dict(hand=htf,fingers=ftf,padface=padface,pad_vertices=padvertices,finger_vertices=fingervertices,clearance=clear,pad_clearance=pclear,worst_geom=wgeom,
                hand_source='recorded hand_pose' if recorded else 'offline MuJoCo FK',max_hand_fk_difference_m=float(diff.max()),
                collision_geom_count=len(vertices),primitive_sampling=any(model.geom_type[g] not in [mujoco.mjtGeom.mjGEOM_MESH,mujoco.mjtGeom.mjGEOM_BOX] for g in vertices))


def map_proxy_fingers(data,expected):
    if not all(k in data for k in ['ipc_transforms','rigid_target_transforms']):return None,{'status':'unavailable','reason':'No IPC/target transforms recorded.'}
    targets=np.asarray(data['rigid_target_transforms']);ipc=np.asarray(data['ipc_transforms'])
    if targets.ndim==5:targets=targets[:,0];ipc=ipc[:,0]
    valid=np.arange(1,min(len(targets),25))
    if not len(valid):return None,{'status':'unavailable','reason':'No valid noninitial transforms.'}
    expected=expected.reshape(len(expected),-1,4,4);K=expected.shape[1];M=targets.shape[1]
    cost=np.zeros((K,M))
    for a in range(K):
        distance=np.linalg.norm(targets[valid,:,:3,3]-expected[valid,a,None,:3,3],axis=-1)
        angle=np.linalg.norm(targets[valid,:,:3,:3]-expected[valid,a,None,:3,:3],axis=(-1,-2))
        cost[a]=np.median(distance+.02*angle,axis=0)
    rows,cols=linear_sum_assignment(cost)
    if len(rows)!=K or cost[rows,cols].max()>.025:return None,{'status':'unavailable','reason':'Cannot reliably identify finger proxy transform slots.','best_costs':cost[rows,cols].tolist()}
    order=np.zeros(K,int);order[rows]=cols
    mapped=ipc[:,order].reshape(len(expected),K//2,2,4,4)
    return mapped,{'status':'matched','slots_left_finger_right_finger_per_arm':order.reshape(-1,2).tolist(),'median_match_cost_m_equivalent':cost[rows,cols].tolist(),'note':'Matched by position and rotation to early recorded hand/FK finger poses; not assumed from array order.'}


def enclosure(points,transforms,padface,tolerance=.001):
    tests=[];centers=[];normals=[]
    for T,face in zip(transforms,padface):
        # IPC ABD matrices can include strain: use inverse-transpose normals and
        # local coordinates rather than treating every 3x3 matrix as a rotation.
        p,n,x,z,hx,hz=face;c=transform_points(p,T);inv=np.linalg.inv(T[:3,:3])
        local=(points-T[:3,3])@inv.T-p
        scales=np.linalg.norm(inv.T@np.stack([n,x,z],axis=1),axis=0)
        tests.append((local@n<=tolerance*scales[0])&(abs(local@x)<=hx+tolerance*scales[1])&(abs(local@z)<=hz+tolerance*scales[2]))
        centers.append(c);normals.append((inv.T@n)/scales[0])
    opposing=float(-np.dot(normals[0],normals[1]));gap=float(np.dot(centers[0]-centers[1],normals[0]))
    inside=tests[0]&tests[1]
    return int(inside.sum()),gap,opposing,np.mean(centers,axis=0)


def proxy_geometry_discrepancy(data,frames,proxy,mapping,times,stages):
    """Compare raw affine proxy surface vertices with both aim and visible rigid poses."""
    if proxy is None:return {'status':'unavailable'},{}
    targets=np.asarray(data['rigid_target_transforms'])
    if targets.ndim==5:targets=targets[:,0]
    order=np.asarray(mapping['slots_left_finger_right_finger_per_arm'])
    targets=targets[:,order]
    valid=np.asarray(data['coupling_diagnostics_valid'],bool) if 'coupling_diagnostics_valid' in data else np.arange(len(times))>0
    if not valid.any():return {'status':'unavailable','reason':'No valid dynamics frames'},{}
    report={'status':'available','method':'Maximum Euclidean discrepancy of the supplied collision pad box corners and complete finger collision vertices, transformed by the raw IPC affine matrix versus recorded rigid target and visible hand/FK finger matrices. No rotation-only approximation. Initial invalid coupling diagnostics excluded.','per_arm':{}}
    metrics={};arrays={}
    for label,rigid in [('target',targets),('visible',frames['fingers'])]:
        arrays[f'{label}_origin']=np.linalg.norm(proxy[...,:3,3]-rigid[...,:3,3],axis=-1)
        arrays[f'{label}_linear_frobenius']=np.linalg.norm(proxy[...,:3,:3]-rigid[...,:3,:3],axis=(-1,-2))
        for meshkey,vertices in [('pad_corners',frames['pad_vertices']),('finger_collision_vertices',frames['finger_vertices'])]:
            out=np.zeros(proxy.shape[:3])
            for a in range(out.shape[1]):
                for f,v in enumerate(vertices):
                    delta=proxy[:,a,f]-rigid[:,a,f]
                    error=np.einsum('tij,vj->tvi',delta[:,:3,:3],v)+delta[:,:3,3][:,None,:]
                    out[:,a,f]=np.linalg.norm(error,axis=-1).max(1)
            arrays[f'{label}_{meshkey}']=out
    for key,v in arrays.items():metrics['proxy_discrepancy_'+key]=v
    for a,name in enumerate(['left','right']):
        arm={}
        for key,v in arrays.items():
            x=v[:,a].max(1);ids=np.flatnonzero(valid);worst=ids[np.argmax(x[valid])]
            arm[key]={'maximum':float(x[valid].max()),'p95_frame_maximum':float(np.percentile(x[valid],95)),
                      'worst_time':float(times[worst]),'worst_stage':str(stages[worst]),
                      'unit':'dimensionless' if 'frobenius' in key else 'm',
                      'per_phase_maximum':{str(s):float(x[(stages==s)&valid].max()) for s in dict.fromkeys(stages[valid].tolist())}}
        report['per_arm'][name]=arm
    return report,metrics


def patch_samples(vertices,faces,group):
    adjacent=np.any(np.isin(faces,group),axis=1)
    return np.concatenate([vertices[:,group],vertices[:,faces[adjacent]].mean(2)],axis=1)


def phase_summaries(times,stages,values,limits,labels,tolerance):
    out={}
    for s in dict.fromkeys(stages.tolist()):
        mask=stages==s;v=values[mask]
        low=limits[:,0];high=limits[:,1]
        violation=(v<low-tolerance)|(v>high+tolerance)
        out[str(s)]={'status':'fail' if violation.any() or not np.isfinite(v).all() else 'pass','samples':int(mask.sum()),
                     'minimum_per_arm_dof':v.min(0).tolist(),'maximum_per_arm_dof':v.max(0).tolist(),
                     'maximum_limit_violation':float(np.maximum(low-v,v-high).max().clip(min=0)),
                     'violating_samples':int(violation.reshape(len(v),-1).any(1).sum())}
    return out


def audit(path,assets,output=None):
    path=Path(path);run=path.parent;data=np.load(path,allow_pickle=False);groups=np.load(assets/'flat_two_panel_bag_offset40_coarse.npz')
    model=mujoco.MjModel.from_xml_path(str((assets/'panda_tactile.xml').resolve()))
    setup,setup_source=source_setup(run);table={'xy':[0.,0.],'size_xy':[1.7,1.2],'z':float(data['table_z']) if 'table_z' in data else .74}
    frames=reconstruct(data,model,setup,table);times=data['time'];stages=data['stages'];T=len(times)
    proxy,pmap=map_proxy_fingers(data,frames['fingers'])
    report={'source':str(path.resolve()),'method':'Sampled CPU geometry audit; no dynamics replay. Enclosure and retention are necessary evidence, not proof of normal force/friction cone or continuous collision freedom.',
            'setup_source':setup_source,'table':table,'hand_pose_source':frames['hand_source'],'max_recorded_hand_vs_fk_translation_m':frames['max_hand_fk_difference_m'],
            'proxy_mapping':pmap,'joint_limit_tolerance_m_or_rad':.0001,'table_penetration_tolerance_m':.0005,'pad_enclosure_tolerance_m':.001}
    limits=model.jnt_range[:data['qpos'].shape[-1]]
    report['joint_limits']={'limits':limits.tolist(),'per_phase':phase_summaries(times,stages,data['qpos'],limits,None,.0001)}
    report['table_clearance']={}
    for a,name in enumerate(['left','right']):
        c=frames['clearance'][:,a];pc=frames['pad_clearance'][:,a];i=int(c.argmin());bad=c<-.0005
        report['table_clearance'][name]={'status':'fail' if bad.any() else 'pass_sampled_vertices','minimum_all_collision_geometry_clearance_m':float(c.min()),'minimum_pad_clearance_m':float(pc.min()),'worst_time':float(times[i]),'worst_stage':str(stages[i]),'worst_mujoco_geom_id':int(frames['worst_geom'][i,a]),'violating_frames':int(bad.sum()),'per_phase_min_clearance_m':{str(s):float(c[stages==s].min()) for s in dict.fromkeys(stages.tolist())}}
    report['table_clearance']['limitations']='Tests collision mesh/box vertices over tabletop footprint; does not test triangle-edge crossings of table boundaries. Primitive round shapes, if any, are sampled. Uses offline FK and reports its discrepancy against recorded hand poses.'
    discrepancy,metrics=proxy_geometry_discrepancy(data,frames,proxy,pmap,times,stages)
    report['proxy_geometry_discrepancy']=discrepancy
    report['grasps']={};faces=np.asarray(data['bag_faces'] if 'bag_faces' in data else groups['faces'])
    specifications=[('first_handle',0,'grasp_front_x_minus40','test_first_handle_lift'),('second_handle',1,'grasp_back_x_plus','verify_second_handle')]
    for name,arm,gkey,verify_stage in specifications:
        index_key=name+'_indices'
        if index_key in data and data[index_key].size:
            indices=np.asarray(data[index_key],int);group_source='trajectory:'+index_key
        else:indices=np.asarray(groups[gkey],int);group_source='asset:'+gkey
        if indices.ndim!=1 or indices.min()<0 or indices.max()>=data['bag'].shape[1]:
            raise ValueError(f'Invalid {name} material indices from {group_source}')
        samples=patch_samples(data['bag'],faces,indices);center=data['bag'][:,indices].mean(1)
        sources={'rigid':frames['fingers'][:,arm]}
        if proxy is not None:sources['ipc_proxy']=proxy[:,arm]
        local_report={'material_group':group_source,'material_indices':indices.tolist(),'arm_index':arm,'selected_vertex_count':len(indices),'geometric_sample_count':samples.shape[1]}
        for label,tf in sources.items():
            count=np.zeros(T,int);gap=np.zeros(T);opposition=np.zeros(T);distance=np.zeros(T)
            for i in range(T):
                count[i],gap[i],opposition[i],padcenter=enclosure(samples[i],tf[i],frames['padface'])
                distance[i]=np.linalg.norm(center[i]-padcenter)
            positive_gap=gap>=-.0001;valid=(count>=1)&(opposition>.866)&(distance<.025)&positive_gap
            verify=np.flatnonzero(stages==verify_stage)
            if len(verify):
                # The latter half of the lift verification is the earliest claimed stable grasp.
                start=verify[len(verify)//2];active=np.arange(T)>=start;loss=np.flatnonzero(active&~valid)
                persistent=np.flatnonzero(active[:-2]&~valid[:-2]&~valid[1:-1]&~valid[2:]) if T>=3 else []
                if not valid[-1] or len(persistent):
                    status='fail_retention_or_enclosure'
                elif active.sum()<3:
                    status='insufficient_samples_for_retention'
                else:
                    status='pass_sampled_geometric_retention'
            else:start=None;loss=[];persistent=[];status='not_reached'
            local_report[label]={'status':status,'evaluated_since_time':float(times[start]) if start is not None else None,'first_invalid_sample_time':float(times[loss[0]]) if len(loss) else None,'first_three_consecutive_invalid_samples_time':float(times[persistent[0]]) if len(persistent) else None,'final_patch_to_pad_center_m':float(distance[-1]),'final_enclosed_sample_count':int(count[-1]),'final_pad_gap_m':float(gap[-1]),'final_normals_opposition_cosine':float(opposition[-1]),'final_geometric_enclosure':bool(valid[-1]),'per_phase':{str(s):{'max_patch_distance_m':float(distance[stages==s].max()),'min_enclosed_count':int(count[stages==s].min()),'min_pad_gap_m':float(gap[stages==s].min()),'geometric_valid_fraction':float(valid[stages==s].mean())}for s in dict.fromkeys(stages.tolist())}}
            for key,v in [('enclosed_count',count),('gap',gap),('normal_opposition',opposition),('patch_distance',distance),('geometric_valid',valid)]:metrics[f'{name}_{label}_{key}']=v
        report['grasps'][name]=local_report
    report['limitations']=['Gripper geometry alone does not prove force closure; direct contact normals/forces are needed.','Rendered rigid and IPC proxy enclosure are reported separately because compliant coupling can separate their poses.','All q-limit violations are reported, even if a soft simulator limit permits them.','A positive patch-height change is not accepted as evidence of retention.','Sampled checks cannot establish behavior between saved frames.']
    out=output or run/'grasps_audit.json';out.write_text(json.dumps(report,indent=2,allow_nan=False));np.savez_compressed(out.with_name(out.stem+'_metrics.npz'),time=times,stages=stages,table_clearance=frames['clearance'],pad_table_clearance=frames['pad_clearance'],**metrics)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('trajectory',type=Path);p.add_argument('--assets',type=Path,default=ROOT/'assets');p.add_argument('--output',type=Path);args=p.parse_args()
    r=audit(args.trajectory,args.assets,args.output)
    proxy=r['proxy_geometry_discrepancy']
    compact={'source':r['source'],'proxy_mapping':r['proxy_mapping'],
             'proxy_geometry_discrepancy':{a:{k:{x:y for x,y in v.items() if x!='per_phase_maximum'} for k,v in vals.items()} for a,vals in proxy.get('per_arm',{}).items()},
             'table_clearance':{k:v for k,v in r['table_clearance'].items() if k!='limitations'},'grasps':{k:{s:{a:b for a,b in z.items() if a!='per_phase'} for s,z in v.items() if isinstance(z,dict)}for k,v in r['grasps'].items()}}
    print(json.dumps(compact,indent=2))

if __name__=='__main__':main()

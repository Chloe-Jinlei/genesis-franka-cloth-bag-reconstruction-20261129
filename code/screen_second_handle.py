"""CPU path screening for the free second handle after actual teddy release.

Does not edit a controller, create attachments, or run dynamics. A dry run using
predicted release geometry never exports an executable selected_candidate.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from screen_regrasp import Screen,TCP,dual_model
from audit_grasps import collision_vertices
from manipulation_geometry import second_handle_candidates,model_data,matrix_wxyz
from verify_trajectory import triangle_crossings,jsonable,mouth_geometry,winding_inside

ROOT=Path(__file__).resolve().parent

def collision_meshes(model):
    result=[]
    for g in range(model.ngeom):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g]))
        if not name.startswith('right') or not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
        v=collision_vertices(model,g)
        if v is None:continue
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=int(model.geom_dataid[g]);a=int(model.mesh_faceadr[mesh]);n=int(model.mesh_facenum[mesh]);f=model.mesh_face[a:a+n].copy()
        else:f=ConvexHull(v).simplices
        result.append((g,name,v,f))
    return result

class GeometryScreen:
    def __init__(self,bag,bear,left_q,asset,clearance=.002):
        self.bag=bag;self.faces=asset['faces'];self.left_q=left_q;self.clearance=clearance
        self.model=dual_model(bear);self.state=mujoco.MjData(self.model)
        self.toy=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'audit_held_toy_geom')
        self.meshes=collision_meshes(self.model)
        self.geom_ids=[(g,mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,int(self.model.geom_bodyid[g]))) for g in range(self.model.ngeom) if g!=self.toy and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
        self.bag_min=bag.min(0);self.bag_max=bag.max(0)
    def check(self,row,finger_q,cloth_faces):
        d=self.state;m=self.model;d.qpos[:9]=self.left_q;d.qpos[9:16]=row['q'];d.qpos[16:]=finger_q
        d.mocap_pos[0]=[0,0,0];d.mocap_quat[0]=[1,0,0,0];mujoco.mj_forward(m,d)
        distances=[(float(mujoco.mj_geomDistance(m,d,g,self.toy,.3,None)),name) for g,name in self.geom_ids]
        gap,nearest=min(distances)
        crossing=[]
        for g,name,v,f in self.meshes:
            w=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            if np.any(w.min(0)>self.bag_max) or np.any(w.max(0)<self.bag_min):continue
            tested_faces=cloth_faces if name in {'right_left_finger','right_right_finger'} else self.faces
            count=triangle_crossings(self.bag,tested_faces,w,f)['strict_crossing_pairs']
            if count:crossing.append(dict(body=name,geom=g,crossing_pairs=count))
        return dict(bear_convex_clearance_m=gap,nearest_bear_body=nearest,right_robot_cloth_crossings=crossing,
                    geometry_pass=gap>=self.clearance and not crossing)

def run(args):
    start=time.monotonic();data=np.load(args.trajectory);i=args.frame;bag=data['bag'][i].copy();bear=data['bear'][i].copy();qinitial=data['qpos'][i].copy();asset=model_data()[0]
    dry=args.dry_run or args.dry_run_plan is not None or args.initial_robot_path is not None
    report=dict(source_trajectory=str(args.trajectory.resolve()),source_time_s=float(data['time'][i]),source_frame=i,
      source_bag_sha256=hashlib.sha256(np.ascontiguousarray(bag).tobytes()).hexdigest(),
      selected_candidate=None,dry_run=dry,safe_for_execution=False,candidate_reports=[],
      minimum_required_joint_margin_rad=args.minimum_joint_margin,
      limitations=['Sampled CPU kinematics/collision screening; actual friction, cloth motion and retention must still be simulated.',
                   'Free teddy convex hull is fixed at the actual saved released pose. Hull overlap is conservatively rejected and may exclude a narrow but feasible concavity.',
                   'Only the selected strap patch is excluded from cloth intersection tests during closing and test lift; all cloth remains tested during open approach.',
                   'Use only with the same measured bag/robot/bear state; the controller must reject a changed material-point target.'])
    if args.dry_run_plan is not None:
        previous=json.loads(args.dry_run_plan.read_text());plan=previous.get('selected_plan',previous.get('best_plan'))
        if plan is None:raise ValueError('Dry-run plan requires selected_plan or best_plan.')
        bear=(bear-np.asarray(plan['fitted_current_body_reference_world']))@np.asarray(plan['observed_to_desired_rotation']).T+np.asarray(plan['path'][-1]['body_reference_world'])
        qinitial[1,:7]=previous['samples'][-1]['q'];qinitial[1,7:]=args.open_q
        s=Screen(qinitial[0]);s.fingers[:]=args.open_q;q=qinitial[1,:7];tcp,R=s.pose(q)
        retreat=plan['post_release_retreat'];rr=Rotation.from_quat(np.asarray(retreat['hand_quat_wxyz'])[[1,2,3,0]]);target=np.asarray(retreat['hand_position_world'])+rr.apply(TCP)
        q,rows=s.segment(q,tcp,R,target,rr,'predicted_post_release_retreat',30)
        if not rows[-1]['passes']:raise RuntimeError('Dry-run retreat is not kinematically clear.')
        qinitial[1,:7]=q;report['dry_run_assumption']='Teddy rigidly transformed to predicted release, right arm to predicted retreat; not an actual released state.'
    if args.initial_robot_path is not None:
        future=json.loads(args.initial_robot_path.read_text())
        future_rows=future.get('samples')
        if future_rows is None:future_rows=future['candidates'][0]['samples']
        qinitial[1,:7]=future_rows[-1]['q'];qinitial[1,7:]=future_rows[-1].get('finger_q',args.open_q)
        report['dry_run_assumption']='Measured bag and released teddy are frozen; only the initial right-arm pose is the CPU-predicted retreat endpoint. Requires verification from the actual withdrawn state.'
        report['predicted_initial_robot_path']=str(args.initial_robot_path.resolve())
    rim=np.r_[asset['panel_front_grid'][-1],asset['panel_back_grid'][-1][-2:0:-1]]
    mouth=mouth_geometry(bag[rim]);contained=False
    if mouth['cap'] is not None:
        cavity=np.concatenate((asset['faces'][asset['body_face_indices']],rim[mouth['cap']]))
        points=np.r_[bear,bear[data['bear_faces']].mean(1)]
        inside,_=winding_inside(points,bag,cavity);contained=bool(inside.all())
        report['source_teddy_surface_containment_fraction']=float(inside.mean())
    report['source_teddy_fully_contained']=contained
    report['source_right_fingers_open']=bool(np.min(qinitial[1,7:])>=.035)
    if args.candidates_file is None:
        candidates=second_handle_candidates(bag,open_q=args.open_q)
        report['candidate_source']='original second_handle_candidates helper'
    else:
        candidates=json.loads(args.candidates_file.read_text());report['candidate_source']=str(args.candidates_file.resolve())
    report['geometric_candidates_count']=len(candidates['candidates'])
    print('geometric_candidates',report['geometric_candidates_count'],flush=True)
    geometry=GeometryScreen(bag,bear,qinitial[0],asset,args.bear_clearance)
    s=Screen(qinitial[0]);s.fingers[:]=args.open_q
    passing=[]
    for number,c in enumerate(candidates['candidates']):
        if args.max_candidates and number>=args.max_candidates:break
        q=qinitial[1,:7].copy();s.fingers[:]=args.open_q;tcp,R=s.pose(q);targetR=Rotation.from_quat(np.asarray(c['hand_quat_wxyz'])[[1,2,3,0]])
        pre=np.asarray(c['pregrasp_hand_position_world'])+targetR.apply(TCP);pinch=np.asarray(c['pinch_center_world'])
        row_id=int(c['handle_grid_row']);grid=asset['handle_back_grid'];patch=np.unique(grid[max(0,row_id-2):min(len(grid),row_id+3)])
        nonpatch=asset['faces'][~np.any(np.isin(asset['faces'],patch),axis=1)]
        samples=[];failed=None
        phases=[(f'staging_{j}',np.asarray(target),R) for j,target in enumerate(args.staging_tcp)]
        if args.orient_at_staging and args.staging_tcp:
            phases.append(('staging_reorient',np.asarray(args.staging_tcp[-1]),targetR))
        phases += [('prepare',pre+[0,0,.10],targetR),('approach',pre,targetR),('pinch',pinch,targetR),('test_lift',pinch+[0,0,.025],targetR)]
        route_waypoints=[dict(stage=stage,tcp=target,hand_quat_wxyz=goalR.as_quat()[[3,0,1,2]]) for stage,target,goalR in phases]
        for stage,target,goalR in phases:
            if stage=='test_lift':
                # Check intermediate closure positions; contact with the selected
                # material patch is intentionally permitted, not prescribed.
                for fq in np.linspace(args.open_q,args.closed_q,9)[1:]:
                    s.fingers[:]=fq;q,row=s.solve(q,tcp,R);row.update(stage='close',finger_q=float(fq));row.update(geometry.check(row,float(fq),nonpatch));samples.append(row)
                    if not row['passes'] or not row['geometry_pass'] or row['minimum_joint_margin_rad']<args.minimum_joint_margin:failed='close';break
                if failed:break
                s.fingers[:]=args.closed_q
            n=max(5,int(np.ceil(np.linalg.norm(target-tcp)/args.sample_distance)),int(np.ceil((R.inv()*goalR).magnitude()/np.deg2rad(5))))
            q,part=s.segment(q,tcp,R,target,goalR,stage,n)
            for row in part:
                row['finger_q']=float(s.fingers.mean());row.update(geometry.check(row,row['finger_q'],nonpatch if stage=='test_lift' else asset['faces']));samples.append(row)
                if not row['passes'] or not row['geometry_pass'] or row['minimum_joint_margin_rad']<args.minimum_joint_margin:failed=stage;break
            if failed:break
            tcp=target;R=goalR
        passes=failed is None
        entry=dict(candidate_index=number,handle_grid_row=row_id,wrist_roll_deg=c['wrist_roll_about_jaw_axis_deg'],passes=passes,failed_stage=failed,samples=samples,route_waypoints=route_waypoints,
                   minimum_bear_hull_clearance_m=min(x['bear_convex_clearance_m'] for x in samples),minimum_joint_margin_rad=min(x['minimum_joint_margin_rad'] for x in samples))
        report['candidate_reports'].append(entry)
        print('candidate',number,'row',row_id,'roll',entry['wrist_roll_deg'],'passes',passes,'failure',failed,'bear_gap',entry['minimum_bear_hull_clearance_m'],flush=True)
        if passes:
            passing.append((entry,c,samples))
            if len(passing)>=args.collect_passes:break
    if passing:
        entry,c,samples=max(passing,key=lambda item:(item[0]['minimum_joint_margin_rad'],item[0]['minimum_bear_hull_clearance_m']))
        c=dict(c)
        c['route_waypoints']=[dict(tcp_world=wp['tcp'],hand_quat_wxyz=wp['hand_quat_wxyz'],duration_s=args.staging_duration) for wp in entry['route_waypoints'] if wp['stage'].startswith('staging_')]
        executable=not dry and contained and report['source_right_fingers_open']
        report['selected_candidate']=c if executable else None;report['dry_run_selected_candidate']=None if executable else c
        report['safe_for_execution']=executable;report['selected_path_samples']=samples
        report['selected_material_center_world']=bag[np.asarray(c['material_indices'])].mean(0)
        report['selection_policy']='Among the collected fully passing candidates, maximize the minimum continuous joint margin, then minimum teddy hull clearance.'
        report['selected_candidate_index']=entry['candidate_index']
        report['selected_route_waypoints']=entry['route_waypoints']
    report['fully_passing_candidates_count']=len(passing)
    report['elapsed_wall_s']=time.monotonic()-start
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(jsonable(report),indent=2))
    print('completed',report['elapsed_wall_s'],'selected',report['selected_candidate'] is not None,'dry_selected',report.get('dry_run_selected_candidate') is not None,flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('--frame',type=int,default=-1);p.add_argument('--output',type=Path,required=True);p.add_argument('--dry-run-plan',type=Path);p.add_argument('--initial-robot-path',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--candidates-file',type=Path);p.add_argument('--open-q',type=float,default=.0395);p.add_argument('--closed-q',type=float,default=.0006);p.add_argument('--sample-distance',type=float,default=.01);p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--bear-clearance',type=float,default=.002);p.add_argument('--minimum-joint-margin',type=float,default=.03);p.add_argument('--collect-passes',type=int,default=1);p.add_argument('--staging-tcp',type=float,nargs=3,action='append',default=[]);p.add_argument('--orient-at-staging',action='store_true');p.add_argument('--staging-duration',type=float,default=4.0);run(p.parse_args())

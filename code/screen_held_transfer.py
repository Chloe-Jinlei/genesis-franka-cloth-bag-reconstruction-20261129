"""Screen a measured held teddy's insertion route using CPU kinematics only.

Full dynamics, frictional retention, and cloth response must still be simulated.
Outputs include complete world-space hand poses for an independent cloth sweep.
"""
from pathlib import Path
import argparse,json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from screen_regrasp import Screen,TCP,dual_model
from manipulation_geometry import choose_observed_entry,plan_observed_head_entry,jsonable

ROOT=Path(__file__).resolve().parent

def toy_arm_clearance(data,index,samples):
    """Conservative held-teddy convex envelope against non-grasp robot links."""
    hand=data['hand_pose'][index,1];initialR=Rotation.from_quat(hand[3:][[1,2,3,0]])
    local=(data['bear'][index]-hand[:3])@initialR.as_matrix()
    model=dual_model(local);state=mujoco.MjData(model)
    toy=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'audit_held_toy_geom')
    excluded={'right_hand','right_left_finger','right_right_finger'}
    geoms=[]
    for g in range(model.ngeom):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g]))
        if g!=toy and name not in excluded and (model.geom_contype[g] or model.geom_conaffinity[g]):geoms.append((g,name))
    rows=[]
    for i,row in enumerate(samples):
        R=Rotation.from_quat(np.asarray(row['hand_quat_wxyz'])[[1,2,3,0]])
        state.qpos[:9]=data['qpos'][index,0];state.qpos[9:16]=row['q'];state.qpos[16:]=data['qpos'][index,1,7:9]
        state.mocap_pos[0]=np.asarray(row['tcp'])-R.apply(TCP);state.mocap_quat[0]=row['hand_quat_wxyz'];mujoco.mj_forward(model,state)
        distances=[(float(mujoco.mj_geomDistance(model,state,g,toy,.2,None)),name) for g,name in geoms]
        distance,name=min(distances)
        rows.append(dict(sample=i,stage=row['stage'],minimum_hull_clearance_m=distance,nearest_body=name))
    return dict(minimum_conservative_clearance_m=min(r['minimum_hull_clearance_m'] for r in rows),
                all_samples_clear=all(r['minimum_hull_clearance_m']>.002 for r in rows),
                samples=rows,method='Rigid convex envelope of actual measured teddy surface, held in the measured hand-relative transform, against supplied robot collision geometry; excludes only the holding right hand/fingers. A negative hull gap is a conservative warning, not proof of actual soft-surface penetration.')

def released_toy_clearance(data,index,plan,samples):
    """Hold the predicted released object fixed while the opened hand withdraws."""
    vertices=(data['bear'][index]-np.asarray(plan['fitted_current_body_reference_world']))@np.asarray(plan['observed_to_desired_rotation']).T+np.asarray(plan['path'][-1]['body_reference_world'])
    model=dual_model(vertices);state=mujoco.MjData(model)
    toy=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'audit_held_toy_geom')
    geoms=[(g,mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g]))) for g in range(model.ngeom) if g!=toy and (model.geom_contype[g] or model.geom_conaffinity[g])]
    rows=[]
    for i,row in enumerate(samples):
        state.qpos[:9]=data['qpos'][index,0];state.qpos[9:16]=row['q'];state.qpos[16:]=row['finger_q']
        state.mocap_pos[0]=[0,0,0];state.mocap_quat[0]=[1,0,0,0];mujoco.mj_forward(model,state)
        distance,name=min((float(mujoco.mj_geomDistance(model,state,g,toy,.2,None)),name) for g,name in geoms)
        rows.append(dict(sample=i,stage=row['stage'],minimum_hull_clearance_m=distance,nearest_body=name))
    return dict(minimum_conservative_clearance_m=min(r['minimum_hull_clearance_m'] for r in rows),all_samples_clear=all(r['minimum_hull_clearance_m']>.002 for r in rows),samples=rows,
                method='Fixed rigid convex envelope at the predicted release pose against all robot links including opened hand/fingers. Actual falling and deforming teddy must be measured after release.')

def run(args):
    data=np.load(args.trajectory);i=args.frame;h=data['hand_pose'][i,1]
    inputs=(data['bag'][i],data['bear_initial'],data['bear_nodes'][i],h[:3],h[3:],[.275,-.255,.774])
    kwargs=dict(current_bear_surface=data['bear'][i],bear_faces=data['bear_faces'],finger_q=float(data['qpos'][i,1,7:9].mean()),entry_plane_offset=(args.offset_u,args.offset_v))
    if args.orientation=='auto':
        choice=choose_observed_entry(*inputs,**kwargs);plan=choice['selected_plan']
    else:
        plan=plan_observed_head_entry(*inputs,**kwargs,orientation=args.orientation);choice=None
        if not plan['geometric_candidate_available']:plan=None
    out=dict(source=str(args.trajectory),source_frame=i,source_time_s=float(data['time'][i]),entry_choice=choice,selected_plan=plan,kinematic_path_available=False,limitations=['This uses the actual measured held configuration.','Sampled CPU IK, supplied robot collision geometry, and table checks do not prove dynamic retention or deformable collision safety.','The full predicted rigid held-object sweep must also be checked against the measured bag before executing this route.'])
    if plan is not None:
        s=Screen(data['qpos'][i,0]);s.fingers=data['qpos'][i,1,7:9].copy();q=data['qpos'][i,1,:7].copy()
        tcp,R=s.pose(q);goalR=Rotation.from_quat(np.asarray(plan['path'][0]['hand_quat_wxyz'])[[1,2,3,0]])
        outside=np.asarray(plan['path'][0]['hand_position_world'])+goalR.apply(TCP)
        raised=tcp if args.already_reoriented else tcp+[0,0,args.rise]
        route_z=max(args.route_z,float(raised[2]),float(outside[2]))
        if args.already_aligned:
            waypoints=[(wp['name'],np.asarray(wp['hand_position_world'])+goalR.apply(TCP)) for wp in plan['path'][1:]]
        else:
            waypoints=[] if args.already_reoriented else [('lift_reorient',raised)]
            waypoints += [('bypass_rise',np.array([tcp[0],tcp[1],route_z])),('bypass_side_x',np.array([args.route_x,tcp[1],route_z])),('bypass_far_y',np.array([args.route_x,args.route_y,route_z])),('bypass_lateral',np.array([outside[0],args.route_y,route_z]))]
            waypoints += [(wp['name'],np.asarray(wp['hand_position_world'])+goalR.apply(TCP)) for wp in plan['path']]
        rows=[];out['route_waypoints']=[dict(stage=name,tcp=target,hand_quat_wxyz=goalR.as_quat()[[3,0,1,2]]) for name,target in waypoints]
        for name,target in waypoints:
            angular=float((R.inv()*goalR).magnitude());n=max(5,int(np.ceil(np.linalg.norm(target-tcp)/args.sample_distance)),int(np.ceil(angular/np.deg2rad(5))))
            q,part=s.segment(q,tcp,R,target,goalR,name,n);rows+=part
            if not part[-1]['passes']:break
            tcp=target;R=goalR
        insertion_pass=rows[-1]['passes'] and rows[-1]['stage']=='release_candidate'
        held_rows=list(rows);retreat_rows=[]
        for row in held_rows:row.update(finger_q=float(s.fingers.mean()),teddy_mode='held')
        if args.include_retreat and insertion_pass:
            s.fingers[:]=.04;retreat=plan['post_release_retreat'];retreatR=Rotation.from_quat(np.asarray(retreat['hand_quat_wxyz'])[[1,2,3,0]])
            target=np.asarray(retreat['hand_position_world'])+retreatR.apply(TCP)
            n=max(5,int(np.ceil(np.linalg.norm(target-tcp)/args.sample_distance)),int(np.ceil((R.inv()*retreatR).magnitude()/np.deg2rad(5))))
            q,retreat_rows=s.segment(q,tcp,R,target,retreatR,'post_release_retreat',n)
            for row in retreat_rows:row.update(finger_q=.04,teddy_mode='released_fixed')
            rows+=retreat_rows
            out['route_waypoints'].append(dict(stage='post_release_retreat',tcp=target,hand_quat_wxyz=retreatR.as_quat()[[3,0,1,2]],finger_q=.04))
            out['released_teddy_robot_clearance']=released_toy_clearance(data,i,plan,retreat_rows)
            out['released_teddy_vertices']=(data['bear'][i]-np.asarray(plan['fitted_current_body_reference_world']))@np.asarray(plan['observed_to_desired_rotation']).T+np.asarray(plan['path'][-1]['body_reference_world'])
        out['samples']=rows;out['insertion_kinematic_path_available']=insertion_pass
        out['kinematic_path_available']=insertion_pass and (not args.include_retreat or bool(retreat_rows and retreat_rows[-1]['passes']))
        out['maximum_position_error_m']=max(x['position_error_m'] for x in rows);out['maximum_rotation_error_deg']=max(x['rotation_error_deg'] for x in rows);out['minimum_joint_margin_rad']=min(x['minimum_joint_margin_rad'] for x in rows)
        out['total_samples']=len(rows)
        out['held_teddy_robot_clearance']=toy_arm_clearance(data,i,held_rows)
        out['combined_rigid_geometry_pass']=out['kinematic_path_available'] and out['held_teddy_robot_clearance']['all_samples_clear'] and out.get('released_teddy_robot_clearance',{'all_samples_clear':True})['all_samples_clear']
        out['minimum_held_teddy_robot_clearance_m']=out['held_teddy_robot_clearance']['minimum_conservative_clearance_m']
        print(json.dumps(jsonable({k:v for k,v in out.items() if k not in ['samples','selected_plan','entry_choice','route_waypoints','held_teddy_robot_clearance','released_teddy_robot_clearance','released_teddy_vertices']})),flush=True)
        print('last_sample',json.dumps(jsonable(rows[-1])),flush=True)
    else:print('No geometrically eligible entry plan.',flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(jsonable(out),indent=2));return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('--frame',type=int,default=-1);p.add_argument('--output',type=Path,required=True);p.add_argument('--orientation',choices=['auto','feet_first','across_mouth'],default='auto');p.add_argument('--offset-u',type=float,default=0.);p.add_argument('--offset-v',type=float,default=-.02);p.add_argument('--route-x',type=float,default=.1);p.add_argument('--route-y',type=float,default=.35);p.add_argument('--route-z',type=float,default=1.10);p.add_argument('--rise',type=float,default=.14);p.add_argument('--sample-distance',type=float,default=.01);p.add_argument('--already-reoriented',action='store_true');p.add_argument('--already-aligned',action='store_true');p.add_argument('--include-retreat',action='store_true');run(p.parse_args())

"""CPU sampled joint-route search to an observed free-handle grasp; no dynamics."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from screen_regrasp import Screen,TCP,BASE,BASE_R
from screen_second_handle import GeometryScreen
from manipulation_geometry import model_data
from verify_trajectory import jsonable,mouth_geometry,winding_inside


def exact_q(s,q):
    tcp,R=s.pose(q);mujoco.mj_forward(s.m,s.d)
    clearance=1.
    for g,v in s.geoms.items():
        w=BASE_R.apply(v@s.d.geom_xmat[g].reshape(3,3).T+s.d.geom_xpos[g])+BASE
        over=(abs(w[:,0])<=.85)&(abs(w[:,1])<=.6)
        if over.any():clearance=min(clearance,float(w[over,2].min()-.74))
    s.dd.qpos[:9]=s.left_q;s.dd.qpos[9:16]=q;s.dd.qpos[16:]=s.fingers;mujoco.mj_forward(s.dm,s.dd)
    contacts=[]
    for c in s.dd.contact:
        a=mujoco.mj_id2name(s.dm,mujoco.mjtObj.mjOBJ_BODY,int(s.dm.geom_bodyid[c.geom1]));b=mujoco.mj_id2name(s.dm,mujoco.mjtObj.mjOBJ_BODY,int(s.dm.geom_bodyid[c.geom2]))
        if c.dist<-.0005 and (a.startswith('right') or b.startswith('right')):contacts.append(dict(a=a,b=b,depth_m=float(c.dist)))
    margin=float(np.minimum(q-s.limits[:,0],s.limits[:,1]-q).min())
    return dict(q=q,tcp=tcp,hand_quat_wxyz=R.as_quat()[[3,0,1,2]],position_error_m=0.,rotation_error_deg=0.,table_clearance_m=clearance,minimum_joint_margin_rad=margin,contacts=contacts,passes=clearance>=0 and not contacts)


def run(a):
    t=time.monotonic();d=np.load(a.trajectory);asset=model_data()[0];bag=d['bag'][-1];bear=d['bear'][-1];q0=d['qpos'][-1].copy();fq=float(q0[1,7:].mean());s=Screen(q0[0]);s.fingers[:]=fq;g=GeometryScreen(bag,bear,q0[0],asset)
    candidates=json.loads(a.candidates.read_text())['candidates'];priority={(28,120):0,(28,105):1,(27,105):2,(29,105):3}
    candidates.sort(key=lambda c:priority.get((c['handle_grid_row'],c['wrist_roll_about_jaw_axis_deg']),10))
    old=json.loads(Path('results/run28/second_handle_margin_ranked_dry_run_cpu.json').read_text());seeds={}
    for c in old['candidate_reports']:
        if c['passes']:seeds[c['handle_grid_row'],c['wrist_roll_deg']]=np.array([r for r in c['samples'] if r['stage']=='prepare'][-1]['q'])
    fallback=[np.array([.5885,-.5733,-1.9973,-2.9356,2.1278,1.7225,-2.6434]),np.array([0,-.4,0,-2,0,1.8,0])]
    report=dict(source_trajectory=str(a.trajectory.resolve()),source_time_s=float(d['time'][-1]),source_bag_sha256=hashlib.sha256(np.ascontiguousarray(bag).tobytes()).hexdigest(),selected_candidate=None,safe_for_execution=False,candidate_reports=[],joint_step_rad=.035,tcp_step_m=.0075,minimum_required_joint_margin_rad=.03,limitations=['CPU sampled joint interpolation and Cartesian IK collision screening against the actual saved cloth and teddy. Physical grasp retention still requires simulation.','Only selected strap patch is excluded from finger-cloth collision during closure/test lift; palm and all other robot links remain checked.'])
    def enrich(row,stage,faces):
        row.update(stage=stage,finger_q=float(s.fingers.mean()));row.update(g.check(row,row['finger_q'],faces));row['accepted']=row['passes'] and row['geometry_pass'] and row['minimum_joint_margin_rad']>=.03;return row
    def joint_segment(qa,qb,name):
        samples=[]
        for u in np.linspace(0,1,max(5,int(np.ceil(np.abs(qb-qa).max()/.035)))+1)[1:]:
            r=enrich(exact_q(s,qa+(qb-qa)*u),name,asset['faces']);samples.append(r)
            if not r['accepted']:return False,samples
        return True,samples
    def tcp_segment(q,ta,Ra,tb,Rb,name,faces):
        n=max(5,int(np.ceil(np.linalg.norm(tb-ta)/.0075)),int(np.ceil((Ra.inv()*Rb).magnitude()/np.deg2rad(4))))
        q,rows=s.segment(q,ta,Ra,tb,Rb,name,n)
        for r in rows:
            enrich(r,name,faces)
            if not r['accepted']:return False,q,rows
        return True,q,rows
    qstart=q0[1,:7];initial_tcp,initial_R=s.pose(qstart)
    # Shared departure moves the open hand outside the bag before any wrist-branch change.
    outside=np.array([initial_tcp[0],.35,initial_tcp[2]])
    ok,qoutside,outrows=tcp_segment(qstart,initial_tcp,initial_R,outside,initial_R,'outside_departure',asset['faces'])
    report['outside_departure_pass']=ok
    if not ok:report['outside_departure_samples']=outrows
    for c in candidates:
        s.fingers[:]=fq;row=int(c['handle_grid_row']);roll=c['wrist_roll_about_jaw_axis_deg'];R=Rotation.from_quat(np.array(c['hand_quat_wxyz'])[[1,2,3,0]])
        pre=np.array(c['pregrasp_hand_position_world'])+R.apply(TCP);prepare=pre+[0,0,.10];pinch=np.array(c['pinch_center_world']);grid=asset['handle_back_grid'];patch=np.unique(grid[max(0,row-2):min(len(grid),row+3)]);nonpatch=asset['faces'][~np.any(np.isin(asset['faces'],patch),axis=1)]
        for seedid,seed in enumerate([seeds.get((row,roll),fallback[0])]+fallback[1:]):
            s.fingers[:]=fq;qprep,rr=s.solve(seed,prepare,R);enrich(rr,'prepare_endpoint',asset['faces'])
            trial=dict(row=row,roll=roll,seed_id=seedid,prepare_endpoint=rr,passes=False);report['candidate_reports'].append(trial)
            if not rr['accepted']:continue
            terminal=[];q=qprep.copy();tcp=prepare.copy();failed=None
            for stage,target in [('approach',pre),('pinch',pinch),('test_lift',pinch+[0,0,.025])]:
                if stage=='test_lift':
                    for jaw in np.linspace(fq,.0006,9)[1:]:
                        s.fingers[:]=jaw;cr=enrich(exact_q(s,q),'closure',nonpatch);terminal.append(cr)
                        if not cr['accepted']:failed='closure';break
                    if failed:break
                good,q,part=tcp_segment(q,tcp,R,target,R,stage,nonpatch if stage=='test_lift' else asset['faces']);terminal+=part
                if not good:failed=stage;break
                tcp=target
            trial['terminal_failure']=failed;trial['terminal_samples']=terminal
            if failed:print('terminal_reject',row,roll,seedid,failed,flush=True);continue
            s.fingers[:]=fq
            routes=[('direct',qstart,[],[])]
            if ok:routes.append(('outside',qoutside,outrows,[dict(tcp_world=outside,hand_quat_wxyz=initial_R.as_quat()[[3,0,1,2]],duration_s=4.)]))
            found=None
            for label,qs,prior,wps in routes:
                good,part=joint_segment(qs,qprep,label+'_joint_to_prepare')
                if good:found=(prior+part,wps+[dict(joint_positions=qprep,duration_s=max(3.,float(np.abs(qprep-qs).max())/.28))]);break
            if found is None and ok:
                # Target wrist orientation on the open side, reached with a continuous joint move.
                for loc in [np.array([.10,.35,1.02]),np.array([-.10,.35,1.02]),np.array([.10,.30,1.15])]:
                    qm,mr=s.solve(seed,loc,R);enrich(mr,'outside_joint_endpoint',asset['faces'])
                    if not mr['accepted']:continue
                    good,p1=joint_segment(qoutside,qm,'outside_joint_reorient')
                    if not good:continue
                    good,p2=joint_segment(qm,qprep,'outside_joint_to_prepare')
                    if not good:continue
                    found=(outrows+p1+p2,[dict(tcp_world=outside,hand_quat_wxyz=initial_R.as_quat()[[3,0,1,2]],duration_s=4.),dict(joint_positions=qm,duration_s=max(3.,float(np.abs(qm-qoutside).max())/.28)),dict(joint_positions=qprep,duration_s=max(3.,float(np.abs(qprep-qm).max())/.28))]);break
            if found is None:trial['route_failure']=True;print('route_reject',row,roll,seedid,flush=True);continue
            samples,waypoints=found;trial['passes']=True;trial['route_samples']=samples
            c=dict(c);c['route_waypoints']=waypoints
            report.update(selected_candidate=c,safe_for_execution=True,selected_path_samples=samples+terminal,minimum_joint_margin_rad=min(r['minimum_joint_margin_rad'] for r in samples+terminal),minimum_bear_hull_clearance_m=min(r['bear_convex_clearance_m'] for r in samples+terminal))
            print('SELECTED',row,roll,seedid,report['minimum_joint_margin_rad'],report['minimum_bear_hull_clearance_m'],flush=True);break
        if report['selected_candidate'] is not None:break
    rim=np.r_[asset['panel_front_grid'][-1],asset['panel_back_grid'][-1][-2:0:-1]];mouth=mouth_geometry(bag[rim]);contained=False
    if mouth['cap'] is not None:
        cavity=np.r_[asset['faces'][asset['body_face_indices']],rim[mouth['cap']]];inside,_=winding_inside(np.r_[bear,bear[d['bear_faces']].mean(1)],bag,cavity);contained=bool(inside.all())
    report['source_teddy_fully_contained']=contained;report['elapsed_wall_s']=time.monotonic()-t
    if not contained:report['safe_for_execution']=False;report['selected_candidate']=None
    a.output.write_text(json.dumps(jsonable(report),indent=2));print('done',report['elapsed_wall_s'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('trajectory',type=Path);p.add_argument('candidates',type=Path);p.add_argument('--output',type=Path,required=True);run(p.parse_args())

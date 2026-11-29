"""CPU IK screen of finger-axis extraction after a planned release.

Actual toy/cloth mesh checks are separate; no dynamics or controller mutation.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from screen_regrasp import Screen,TCP
from manipulation_geometry import jsonable

def run(args):
    data=np.load(args.trajectory);geometry=None
    if args.actual_drop:
        from screen_second_handle import GeometryScreen
        from manipulation_geometry import model_data
        hand=data['hand_pose'][-1,1];last={'hand_quat_wxyz':hand[3:]};R=Rotation.from_quat(hand[3:][[1,2,3,0]])
        start=hand[:3]+R.apply(TCP);final=None;original={'q':data['qpos'][-1,1,:7]}
        asset=model_data()[0];geometry=GeometryScreen(data['bag'][-1],data['bear'][-1],data['qpos'][-1,0],asset)
        args.axis_only=True
    else:
        if args.plan is None:raise ValueError('Predicted release requires a plan file; use --actual-drop for a saved released state.')
        source=json.loads(args.plan.read_text());plan=source['selected_plan'];last=plan['path'][-1]
        R=Rotation.from_quat(np.asarray(last['hand_quat_wxyz'])[[1,2,3,0]])
        start=np.asarray(last['hand_position_world'])+R.apply(TCP)
        final=np.asarray(plan['post_release_retreat']['hand_position_world'])+R.apply(TCP)
        original=next(s for s in reversed(source['samples']) if s['stage']=='release_candidate')
    open_q=float(data['qpos'][-1,1,7:9].mean()) if args.open_q is None and args.actual_drop else (.0395 if args.open_q is None else args.open_q)
    result=dict(source_trajectory=str(args.trajectory.resolve()),source_time_s=float(data['time'][-1]),plan_source=None if args.plan is None else str(args.plan.resolve()),actual_drop=args.actual_drop,screened_finger_q_m=open_q,candidates=[],limitations=['CPU sampled IK, rigid self/interarm/table checks. Actual-drop mode additionally checks all right robot collision surfaces against saved cloth and all robot links against the fixed bear convex hull. Deformable motion must still be simulated.'])
    for distance in args.distances:
        s=Screen(data['qpos'][-1,0]);s.fingers[:]=open_q;q=np.asarray(original['q']);tcp=start.copy();rows=[]
        delta=np.array([0,0,distance]) if args.axis=='world_z' else -R.apply([0,0,distance])
        waypoints=[dict(stage='extract_along_'+args.axis,tcp=start+delta,hand_quat_wxyz=last['hand_quat_wxyz'])]
        if not args.axis_only:waypoints.append(dict(stage='withdraw_to_old_target',tcp=final,hand_quat_wxyz=last['hand_quat_wxyz']))
        for wp in waypoints:
            target=np.asarray(wp['tcp']);n=max(5,int(np.ceil(np.linalg.norm(target-tcp)/.0025)))
            q,part=s.segment(q,tcp,R,target,R,wp['stage'],n)
            for row in part:
                row.update(finger_q=open_q,teddy_mode='released_fixed')
                if geometry is not None:row.update(geometry.check(row,open_q,asset['faces']))
            rows+=part
            if not part[-1]['passes']:break
            tcp=target
        candidate=dict(extraction_distance_m=distance,axis=args.axis,kinematic_pass=rows[-1]['passes'] and rows[-1]['stage']==waypoints[-1]['stage'],waypoints=waypoints,samples=rows,minimum_joint_margin_rad=min(r['minimum_joint_margin_rad'] for r in rows))
        candidate['passes']=candidate['kinematic_pass'] and all(r.get('geometry_pass',True) for r in rows)
        result['candidates'].append(candidate);print(distance,candidate['passes'],candidate['minimum_joint_margin_rad'],flush=True)
    args.output.write_text(json.dumps(jsonable(result),indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('plan',type=Path,nargs='?');p.add_argument('--output',type=Path,required=True);p.add_argument('--distances',type=float,nargs='+',default=[.04,.06,.08,.12]);p.add_argument('--axis-only',action='store_true');p.add_argument('--actual-drop',action='store_true');p.add_argument('--open-q',type=float);p.add_argument('--axis',choices=['fingers','world_z'],default='fingers');run(p.parse_args())

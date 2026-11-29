"""CPU-only frozen-cloth screen for jaw opening and post-release withdrawal."""
from pathlib import Path
import argparse,json
import numpy as np
from manipulation_geometry import model_data,gripper_meshes,matrix_wxyz
from verify_trajectory import triangle_crossings,jsonable


def run(trajectory,plan_file,output,frame=-1):
    d=np.load(trajectory);bag=d['bag'][frame];bf=d['bag_faces']
    source=json.loads(Path(plan_file).read_text())
    plan=source.get('best_plan',source.get('selected_plan',source))
    last=plan['path'][-1];retreat=plan['post_release_retreat']
    bear=(d['bear'][frame]-np.asarray(plan['fitted_current_body_reference_world']))@np.asarray(plan['observed_to_desired_rotation']).T+np.asarray(last['body_reference_world'])
    rotation=matrix_wxyz(last['hand_quat_wxyz']);position=np.array(last['hand_position_world'])
    q=float(d['qpos'][frame,1,7:9].mean());model=model_data();stages={}
    for stage,samples in [
        ('jaw_open',[(position,x) for x in np.linspace(q,.04,17)]),
        ('withdraw_open',[(position*(1-f)+np.array(retreat['hand_position_world'])*f,.04) for f in np.linspace(0,1,61)])]:
        rows=[]
        for hand,jaw in samples:
            row={'hand_position_world':hand,'finger_q_m':jaw,'crossing_pairs':{},'teddy_crossing_pairs':{},'table_clearance_m':{}}
            for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(hand,rotation,jaw,model)):
                cr=triangle_crossings(bag,bf,v,f)
                row['crossing_pairs'][name]=cr['strict_crossing_pairs']
                row['teddy_crossing_pairs'][name]=triangle_crossings(bear,d['bear_faces'],v,f)['strict_crossing_pairs']
                row['table_clearance_m'][name]=float(v[:,2].min()-.74)
            rows.append(row)
        stages[stage]={
            'samples':len(rows),'crossing_samples':sum(any(r['crossing_pairs'].values()) for r in rows),
            'max_pairs':{k:max(r['crossing_pairs'][k] for r in rows) for k in ['palm','left_finger','right_finger']},
            'teddy_crossing_samples':sum(any(r['teddy_crossing_pairs'].values()) for r in rows),
            'maximum_teddy_crossing_pairs':{k:max(r['teddy_crossing_pairs'][k] for r in rows) for k in ['palm','left_finger','right_finger']},
            'first_teddy_crossing_sample':next((i for i,r in enumerate(rows) if any(r['teddy_crossing_pairs'].values())),None),
            'minimum_table_clearance_m':{k:min(r['table_clearance_m'][k] for r in rows) for k in ['palm','left_finger','right_finger']},
            'records':rows}
    report={'source':str(Path(trajectory).resolve()),'time_s':float(d['time'][frame]),
        'plan_source':str(Path(plan_file).resolve()),'full_task_verified':False,
        'scope':'Frozen geometry at predicted release only. Teddy fall/deformation and bag response are not simulated. Opening and withdrawal gripper-to-cloth triangle crossings are sampled; this is not a continuous minimum-distance proof.',
        'per_stage':stages}
    Path(output).write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print(json.dumps({k:{kk:vv for kk,vv in val.items() if kk!='records'} for k,val in stages.items()},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path);p.add_argument('plan',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frame',type=int,default=-1)
    a=p.parse_args();run(a.trajectory,a.plan,a.output,a.frame)

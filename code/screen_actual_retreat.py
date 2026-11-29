"""CPU screen of open-gripper retreats from an actual saved released state."""
from pathlib import Path
import argparse,json
import numpy as np
from manipulation_geometry import model_data,gripper_meshes,matrix_wxyz,current_mouth_frame,PAD_OFFSET
from verify_trajectory import triangle_crossings,jsonable


def run(trajectory,output,frame=-1,distance=.15,spacing=.0025):
    d=np.load(trajectory);bag=d['bag'][frame];bear=d['bear'][frame]
    h=d['hand_pose'][frame,1];rotation=matrix_wxyz(h[3:]);position=h[:3]
    jaw=float(d['qpos'][frame,1,7:9].mean());model=model_data()
    _,mouth=current_mouth_frame(bag)
    directions={'world_up':np.array([0.,0.,1.]),'finger_back':-rotation[:,2],
                'mouth_normal':np.asarray(mouth['outward_normal_world'])}
    results={}
    for label,direction in directions.items():
        direction/=np.linalg.norm(direction);records=[]
        for travel in np.linspace(0,distance,int(np.ceil(distance/spacing))+1):
            hp=position+direction*travel
            row={'distance_m':float(travel),'hand_position_world':hp,
                 'tcp_world':hp+rotation[:,2]*PAD_OFFSET,'bag':{},'teddy':{},'table_clearance_m':{}}
            for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(hp,rotation,jaw,model)):
                row['bag'][name]=triangle_crossings(bag,d['bag_faces'],v,f)['strict_crossing_pairs']
                row['teddy'][name]=triangle_crossings(bear,d['bear_faces'],v,f)['strict_crossing_pairs']
                row['table_clearance_m'][name]=float(v[:,2].min()-.74)
            records.append(row)
        results[label]={'direction_world':direction,'hand_quat_wxyz':h[3:],'finger_q_m':jaw,
            'target_hand_world':position+direction*distance,
            'target_tcp_world':position+direction*distance+rotation[:,2]*PAD_OFFSET,
            'samples':len(records),'maximum_spacing_m':spacing,
            'cloth_crossing_samples':sum(any(r['bag'].values()) for r in records),
            'teddy_crossing_samples':sum(any(r['teddy'].values()) for r in records),
            'first_cloth_crossing':next((r for r in records if any(r['bag'].values())),None),
            'first_teddy_crossing':next((r for r in records if any(r['teddy'].values())),None),
            'minimum_table_clearance_m':min(min(r['table_clearance_m'].values()) for r in records),
            'records':records}
    report={'source':str(Path(trajectory).resolve()),'time_s':float(d['time'][frame]),
        'scope':'The actual released teddy and cloth are frozen for geometric prediction; future settling and collision response remain dynamic.',
        'full_task_verified':False,'candidates':results}
    Path(output).write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print(json.dumps(jsonable({k:{kk:vv for kk,vv in v.items() if kk!='records'} for k,v in results.items()}),indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frame',type=int,default=-1)
    a=p.parse_args();run(a.trajectory,a.output,a.frame)

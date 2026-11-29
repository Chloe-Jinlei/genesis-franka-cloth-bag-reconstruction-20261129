"""Recheck exact meshes after the symmetric jaws exchange orientation by 180 deg."""
from pathlib import Path
import argparse,json
import numpy as np
from manipulation_geometry import model_data,gripper_meshes,matrix_wxyz,quat_wxyz
from verify_trajectory import triangle_crossings,jsonable


def run(trajectory,candidates_file,output,rows=None,rolls=None):
    d=np.load(trajectory);bag=d['bag'][-1];source=json.loads(Path(candidates_file).read_text())
    model=model_data();asset=model[0];grid=asset['handle_back_grid']
    q=source.get('open_finger_q_m',float(d['qpos'][-1,1,7:9].mean()))
    out=[];rejected=[]
    for original in source['candidates']:
        row=original['handle_grid_row'];roll=original['wrist_roll_about_jaw_axis_deg']
        if rows is not None and row not in rows:continue
        if rolls is not None and roll not in rolls:continue
        rotation=matrix_wxyz(original['hand_quat_wxyz'])@np.diag([-1.,-1.,1.])
        hand=np.asarray(original['hand_position_world']);approach=rotation[:,2]
        patch=np.unique(grid[max(0,row-2):min(len(grid),row+3)])
        patchfaces=np.any(np.isin(asset['faces'],patch),axis=1)
        nonpatch=asset['faces'][~patchfaces]
        opening=[];closure=[];minimum_height=float('inf');failed=None
        for distance in np.linspace(.04,0.,9):
            for v,f in gripper_meshes(hand-approach*distance,rotation,q,model):
                minimum_height=min(minimum_height,float(v[:,2].min()-.74))
                opening.append(triangle_crossings(bag,asset['faces'],v,f)['strict_crossing_pairs'])
            if sum(opening) or minimum_height<.008:failed='open_approach';break
        if not failed:
            for jaw in np.linspace(q,.0006,9):
                for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(hand,rotation,jaw,model)):
                    obstacles=asset['faces'] if name=='palm' else nonpatch
                    closure.append(triangle_crossings(bag,obstacles,v,f)['strict_crossing_pairs'])
                if sum(closure):failed='closure_nonpatch';break
        if failed:
            rejected.append(dict(handle_grid_row=row,wrist_roll_deg=roll,reason=failed));continue
        candidate=dict(original)
        candidate.update(hand_quat_wxyz=quat_wxyz(rotation),jaw_normal_world=rotation[:,1],
                         equivalent_jaw_swap=True,table_clearance_m=minimum_height,
                         open_approach_crossing_pairs=opening,closed_gripper_nonpatch_crossing_pairs=closure)
        out.append(candidate)
    report={'source':str(Path(trajectory).resolve()),'source_time_s':float(d['time'][-1]),
            'original_candidates':str(Path(candidates_file).resolve()),'open_finger_q_m':q,
            'candidates':out,'rejected':rejected,'full_task_verified':False,
            'scope':'Same material patch, approach axis and palm position; exact supplied meshes rechecked after swapping symmetric jaws. Whole-arm continuous IK and transfer collision checks still required.'}
    Path(output).write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print('accepted',[(c['handle_grid_row'],c['wrist_roll_about_jaw_axis_deg']) for c in out],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('candidates',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=int,nargs='+');p.add_argument('--rolls',type=float,nargs='+')
    a=p.parse_args();run(a.trajectory,a.candidates,a.output,a.rows,a.rolls)

"""CPU-only second-strap poses screened against actual surfaces, not a mouth plane.

The fitted mouth plane is a descriptive quantity: a nonplanar open bag can have
an accessible exterior strap below that plane. No actual triangle collision test
is relaxed. A candidate is only a local approach hypothesis, never a grasp or
full-arm/path success claim. Recompute after the real teddy release.
"""
from pathlib import Path
import argparse,json
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from manipulation_geometry import model_data,current_mouth_frame,gripper_meshes,quat_wxyz,PAD_OFFSET,ASSETS
from verify_trajectory import triangle_crossings,jsonable


def second_handle_surface_candidates(bag,table_z=.74,open_q=.04,assets=ASSETS,
                                     roll_step=15,approach_length=.04,spacing=.005,
                                     bear=None,bear_faces=None):
    bag=np.asarray(bag);model=model_data(assets);data=model[0]
    if (bear is None)!=(bear_faces is None):
        raise ValueError('Supply both actual teddy vertices and faces, or neither.')
    if bear is not None:
        bear=np.asarray(bear);bear_faces=np.asarray(bear_faces)
    grid=data['handle_back_grid'];centers=bag[grid].mean(1)
    mouth,frame=current_mouth_frame(bag,assets);normal=frame['outward_normal_world']
    out=[];counts=Counter();rejections=[]
    for row in range(2,len(grid)-2):
        pinch=centers[row];x=bag[grid[row,-1]]-bag[grid[row,0]]
        x/=max(np.linalg.norm(x),1e-15)
        z=centers[row+1]-centers[row-1];z-=x*np.dot(x,z)
        z/=max(np.linalg.norm(z),1e-15)
        if z[2]>0:z*=-1
        y=np.cross(z,x);y/=max(np.linalg.norm(y),1e-15);x=np.cross(y,z)
        initial_rotation=np.column_stack((x,y,z))
        height=float(pinch[2]-table_z)
        patch_nodes=np.unique(grid[max(0,row-2):min(len(grid),row+3)])
        patch_faces=np.any(np.isin(data['faces'],patch_nodes),axis=1)
        nonpatch_faces=data['faces'][~patch_faces]
        for angle in range(-180,180,roll_step):
            counts['total_poses']+=1
            rotation=initial_rotation@Rotation.from_euler('y',angle,degrees=True).as_matrix()
            approach=rotation[:,2];hand=pinch-approach*PAD_OFFSET
            outside=float(np.dot(hand-mouth['center'],normal))
            min_height=float('inf');crossing=[];teddy_crossing=[];failure=None
            # Check final pose first to quickly reject impossible candidates,
            # then the complete local approach at at most 5 mm intervals.
            distances=np.r_[0.,np.linspace(approach_length,0.,int(np.ceil(approach_length/spacing))+1)[:-1]]
            for distance in distances:
                for name,(vertices,faces) in zip(['palm','left_finger','right_finger'],gripper_meshes(hand-approach*distance,rotation,open_q,model)):
                    min_height=min(min_height,float(vertices[:,2].min()-table_z))
                    if min_height<.008:
                        failure='open_table';break
                    cross=triangle_crossings(bag,data['faces'],vertices,faces)['strict_crossing_pairs']
                    crossing.append(cross)
                    if cross:
                        failure='open_cloth';break
                    if bear is not None:
                        toy_cross=triangle_crossings(bear,bear_faces,vertices,faces)['strict_crossing_pairs']
                        teddy_crossing.append(toy_cross)
                        if toy_cross:
                            failure='open_teddy';break
                if failure:break
            if failure:
                counts[failure]+=1
                rejections.append(dict(row=row,roll_deg=angle,reason=failure,palm_plane_distance_m=outside))
                continue
            closure_cross=[];closure_teddy_cross=[];patch_contacts=[]
            for jaw_q in np.linspace(open_q,.0006,9):
                for name,(vertices,faces) in zip(['palm','left_finger','right_finger'],gripper_meshes(hand,rotation,jaw_q,model)):
                    min_height=min(min_height,float(vertices[:,2].min()-table_z))
                    if min_height<.008:
                        failure='closed_table';break
                    # Palm is never exempt. Only the two fingers may contact
                    # the selected local strap patch during gradual closure.
                    obstacles=data['faces'] if name=='palm' else nonpatch_faces
                    cr=triangle_crossings(bag,obstacles,vertices,faces)['strict_crossing_pairs']
                    closure_cross.append(cr)
                    if bear is not None:
                        toy_cross=triangle_crossings(bear,bear_faces,vertices,faces)['strict_crossing_pairs']
                        closure_teddy_cross.append(toy_cross)
                        if toy_cross:
                            failure='closed_teddy';break
                    if jaw_q==.0006:
                        patch_contacts.append(triangle_crossings(bag,data['faces'][patch_faces],vertices,faces)['strict_crossing_pairs'])
                if sum(closure_cross) or failure:break
            if failure:
                counts[failure]+=1;continue
            if sum(closure_cross):
                counts['closed_nonpatch_cloth']+=1;continue
            counts['accepted']+=1
            if outside<.012:counts['accepted_below_old_plane_gate']+=1
            score=abs(height-.05)+.025*abs(y[2])+.00005*abs(angle)
            out.append(dict(handle_grid_row=row,wrist_roll_about_jaw_axis_deg=angle,
                material_indices=grid[row],pinch_center_world=pinch,hand_position_world=hand,
                pregrasp_hand_position_world=hand-approach*approach_length,
                hand_quat_wxyz=quat_wxyz(rotation),jaw_normal_world=y,
                finger_direction_world=approach,table_clearance_m=min_height,
                palm_outward_distance_from_mouth_plane_m=outside,
                open_approach_crossing_pairs=crossing,closed_gripper_nonpatch_crossing_pairs=closure_cross,
                open_approach_teddy_crossing_pairs=teddy_crossing,closed_gripper_teddy_crossing_pairs=closure_teddy_cross,
                hypothetical_closed_local_patch_crossing_pairs=patch_contacts,
                closure_jaw_samples=9,
                approach_length_m=approach_length,maximum_approach_sample_spacing_m=spacing,
                score=score))
    out.sort(key=lambda item:item['score'])
    return dict(candidates=out,gate_counts=dict(counts),rejections=rejections,open_finger_q_m=float(open_q),
        actual_teddy_surface_checked=bool(bear is not None),full_task_verified=False,notes=[
          'The fitted mouth plane and cloth-normal tilt are descriptive only; actual surface/table tests decide accessibility.',
          'Supplied full palm and both finger collision meshes are tested at every local approach sample.',
          'The palm has no cloth exemption, including at hypothetical closure.',
          'Only the selected five-row strap patch is exempt for finger closure; real closure must be contact-driven and verified at the pads.',
          'If actual_teddy_surface_checked is true, actual teddy triangles are tested at every local approach and closure pose without exemptions; the whole-arm audit additionally requires positive convex teddy clearance.',
          'Local approach sampling does not certify continuous distance or a distant transfer trajectory.',
          'Robot joints, whole-arm collisions, continuous separation, first-hand retention, and force-driven grasp verification are separate requirements.',
          'Frozen pre-release geometry is preliminary; recompute on the actual post-release state.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path);p.add_argument('--frame',type=int,default=-1)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--roll-step',type=int,default=15)
    p.add_argument('--open-q',type=float,default=None,help='Single jaw opening; default uses actual saved mean q.')
    a=p.parse_args();d=np.load(a.trajectory)
    jaw=float(d['qpos'][a.frame,1,7:9].mean()) if a.open_q is None else a.open_q
    report=second_handle_surface_candidates(d['bag'][a.frame],roll_step=a.roll_step,open_q=jaw,
        bear=d['bear'][a.frame],bear_faces=d['bear_faces'])
    report.update(source=str(a.trajectory.resolve()),source_time_s=float(d['time'][a.frame]))
    a.output.write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print(json.dumps(report['gate_counts'],indent=2))
    print('Top candidates:',[(c['handle_grid_row'],c['wrist_roll_about_jaw_axis_deg'],c['palm_outward_distance_from_mouth_plane_m']) for c in report['candidates'][:12]])

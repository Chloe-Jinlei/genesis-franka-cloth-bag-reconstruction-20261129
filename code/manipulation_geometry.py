"""CPU-only geometric suggestions from current simulated state, never an object controller.

These helpers only return candidate gripper poses. Apply those poses through robot
actuation, contact limits, and fresh state feedback. They never move cloth/teddy
vertices. All coordinates are metres and quaternions are w,x,y,z.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from verify_trajectory import mouth_geometry, load_obj, triangle_crossings, jsonable, winding_inside

ASSETS=Path(__file__).resolve().parent/'assets'
PAD_OFFSET=.1029

def quat_wxyz(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(),1)

def matrix_wxyz(quaternion):
    return Rotation.from_quat(np.roll(np.asarray(quaternion,dtype=float),-1)).as_matrix()

def load_stl(path):
    raw=Path(path).read_bytes()
    dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')])
    vertices=np.frombuffer(raw[84:],dtype=dtype)['v'].reshape(-1,3).astype(float)
    return vertices,np.arange(len(vertices)).reshape(-1,3)

def model_data(assets=ASSETS):
    data=np.load(Path(assets)/'flat_two_panel_bag_offset40_coarse.npz')
    bear,bear_faces=load_obj(Path(assets)/'bear_uniform_coarse_s663.obj')
    hand,hand_faces=load_stl(Path(assets)/'franka_meshes/hand.stl')
    finger,finger_faces=load_obj(Path(assets)/'franka_meshes/finger_0.obj')
    # Exact five pad boxes from supplied panda_tactile.xml, in finger body frame.
    signs=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    boxfaces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    pads=[((.0085,.0055,.0085),(0,.0055,.0445)),((.003,.0015,.003),(.0055,.002,.05)),((.003,.0015,.003),(-.0055,.002,.05)),((.003,.0015,.0035),(.0055,.002,.0395)),((.003,.0015,.0035),(-.0055,.002,.0395))]
    for half,center in pads:
        pad=signs*np.asarray(half)+np.asarray(center)
        finger_faces=np.r_[finger_faces,boxfaces+len(finger)];finger=np.r_[finger,pad]
    return data,bear,bear_faces,hand,hand_faces,finger,finger_faces

def current_mouth_frame(bag,assets=ASSETS):
    data=np.load(Path(assets)/'flat_two_panel_bag_offset40_coarse.npz')
    front,back=data['panel_front_grid'][-1],data['panel_back_grid'][-1]
    rim=np.r_[front,back[-2:0:-1]]
    mouth=mouth_geometry(np.asarray(bag)[rim])
    if mouth['basis'][0,0]<0:
        mouth['basis']*=-1
        mouth['projected']*=-1
        if mouth['metrics']['inscribed_circle_center_plane_m'] is not None:
            mouth['metrics']['inscribed_circle_center_plane_m']=(-np.asarray(mouth['metrics']['inscribed_circle_center_plane_m'])).tolist()
    n=mouth['normal']
    # SVD axes can exchange when aperture width and height become similar.
    # Preserve the supplied bag's material seam direction for manipulation;
    # retain the PCA basis separately for triangulation/aperture measurements.
    vertices=np.asarray(bag)
    width=(vertices[front[-1]]+vertices[back[-1]]-vertices[front[0]]-vertices[back[0]])*.5
    width=width-n*np.dot(width,n)
    width_source='projected material seam endpoints'
    if np.linalg.norm(width)<1e-8:
        width=mouth['basis'][:,int(np.argmax(abs(mouth['basis'][0])))]
        width_source='PCA fallback: material seam width degenerate'
    u=width/np.linalg.norm(width)
    if u[0]<0:u=-u
    v=np.cross(n,u);v/=np.linalg.norm(v)
    offset=mouth['metrics']['inscribed_circle_center_plane_m']
    safe_center=mouth['center'] if offset is None else mouth['center']+mouth['basis']@np.asarray(offset)
    return mouth,dict(center_world=mouth['center'],entry_center_world=safe_center,
                      major_axis_world=u,outward_normal_world=n,second_plane_axis_world=v,
                      plane_basis_world=np.column_stack((u,v)),width_axis_source=width_source,
                      bear_orientation_matrix=np.column_stack((u,n,-v)),mouth_metrics=mouth['metrics'])

def gripper_meshes(hand_position,hand_rotation,q,model):
    _,_,_,hand,hf,finger,ff=model
    hand_world=hand@hand_rotation.T+hand_position
    left=(finger+[0,q,PAD_OFFSET-.0445])@hand_rotation.T+hand_position
    right=(finger@np.diag([-1,-1,1])+[0,-q,PAD_OFFSET-.0445])@hand_rotation.T+hand_position
    return [(hand_world,hf),(left,ff),(right,ff)]

def plan_head_entry(bag,head_grasp_local=(0,.065,.034),body_reference_local=(0,0,.032),
                    initial_hand_quat=(0,2**-.5,2**-.5,0),finger_q=.025,table_z=.74,
                    table_margin=.015,depth_step=.005,assets=ASSETS):
    """Feet-first approach through actual mouth, retaining initially top-grasped head.

    Default initial hand closes across world X and points down. If controller uses
    another initial hand orientation, pass its actual quaternion. The initial bear
    local axes are asset X/Y/Z. Planned orientation rotates bear head +Y to the
    mouth's outward normal, so feet enter first and the face remains upward.
    Geometry screening includes supplied hand collision mesh and finger meshes,
    includes all five finger pad boxes but excludes the rest of the arm. Use a margin, not exact limits.
    """
    bag=np.asarray(bag);model=model_data(assets);data,bear,bearf,*_=model
    mouth,frame=current_mouth_frame(bag,assets);R=frame['bear_orientation_matrix']
    handR=R@matrix_wxyz(initial_hand_quat)
    center=frame['entry_center_world'];normal=frame['outward_normal_world']
    ref=np.asarray(body_reference_local);head=np.asarray(head_grasp_local)
    def waypoint(depth):
        body=center-normal*depth
        pinch=body+R@(head-ref)
        hand_position=pinch-handR[:,2]*PAD_OFFSET
        return dict(insertion_depth_m=float(depth),body_reference_world=body,pinch_center_world=pinch,hand_position_world=hand_position,hand_quat_wxyz=quat_wxyz(handR),bear_quat_wxyz=quat_wxyz(R))
    scans=[];last_clear=None;first_blocked=None
    for depth in np.arange(0,.1201,depth_step):
        wp=waypoint(depth);transformed=(bear-ref)@R.T+wp['body_reference_world']
        gap=float(transformed[:,2].min()-table_z)
        teddy_cross=triangle_crossings(bag,data['faces'],transformed,bearf)['strict_crossing_pairs']
        hand_cross=[]
        for vertices,faces in gripper_meshes(wp['hand_position_world'],handR,finger_q,model):
            hand_cross.append(triangle_crossings(bag,data['faces'],vertices,faces)['strict_crossing_pairs'])
        clear=gap>=table_margin and teddy_cross==0 and sum(hand_cross)==0
        scans.append(dict(depth_m=float(depth),teddy_table_clearance_m=gap,teddy_bag_crossing_pairs=teddy_cross,hand_and_finger_bag_crossing_pairs=hand_cross,clear=clear))
        if clear and first_blocked is None:last_clear=float(depth)
        else:first_blocked=float(depth);break
    release_depth=max(0.,(last_clear or 0.)-depth_step)
    allowed=bool(mouth['metrics']['planar_aperture_reliable'] and last_clear is not None)
    path=[dict(name=name,**waypoint(depth)) for name,depth in [('outside',-.15),('approach',-.08),('mouth',0),('release_candidate',release_depth)]]
    retreat=waypoint(release_depth-.12)
    return dict(geometric_candidate_available=allowed,frame=frame,path=path,post_release_retreat=retreat,last_clear_sample_depth_m=last_clear,first_blocked_sample_depth_m=first_blocked,depth_screening=scans,
        instructions=['Lift and reorient teddy above obstacles before approaching the outside waypoint.',
          'Apply every waypoint only through robot actuation, with actual contact-force and collision monitoring.',
          'Release before the palm enters the raised upper panel; retract outward along mouth normal before rising.',
          'The teddy may still be partly outside at release. Let actual dynamics settle it and verify containment; do not claim insertion from this plan.',
          'Recompute on fresh bag geometry. This static screen omits the robot arm, clearance distances, and dynamic cloth deformation.'])

def second_handle_candidates(bag,table_z=.74,open_q=.025,assets=ASSETS):
    """Search elevated free-strap sections and wrist roll around the jaw normal.

    The closed-jaw axis remains normal to the cloth. Rolling the wrist moves the
    palm to the side of the strap so it can avoid the first lifted handle.
    Full collision meshes are checked at three open-jaw approach poses. At closure
    only contact with the selected local material patch is exempted; other cloth
    including the first handle remains an obstacle.
    """
    bag=np.asarray(bag);model=model_data(assets);data=model[0]
    grid=data['handle_back_grid'];centers=bag[grid].mean(1)
    mouth,frame=current_mouth_frame(bag,assets);normal=frame['outward_normal_world'];out=[]
    angles=[0,30,-30,50,-50,70,-70,90,-90,110,-110,130,-130,150,-150,180]
    for row in range(2,len(grid)-2):
        pinch=centers[row]
        x=bag[grid[row,-1]]-bag[grid[row,0]];x/=max(np.linalg.norm(x),1e-15)
        z=centers[row+1]-centers[row-1];z-=x*np.dot(x,z);z/=max(np.linalg.norm(z),1e-15)
        if z[2]>0:z*=-1
        y=np.cross(z,x);y/=max(np.linalg.norm(y),1e-15);x=np.cross(y,z)
        initial_rotation=np.column_stack((x,y,z))
        height=float(pinch[2]-table_z)
        if height<.025 or abs(y[2])>.6:continue
        patch_nodes=np.unique(grid[max(0,row-2):min(len(grid),row+3)])
        patch_faces=np.any(np.isin(data['faces'],patch_nodes),axis=1)
        nonpatch_faces=data['faces'][~patch_faces]
        for angle in angles:
            rotation=initial_rotation@Rotation.from_euler('y',angle,degrees=True).as_matrix()
            approach=rotation[:,2];tcp=pinch-approach*PAD_OFFSET
            outside=float(np.dot(tcp-mouth['center'],normal))
            if outside<.012:continue
            all_clear=True;min_height=1e9;crossing=[]
            for distance in [.04,.02,0]:
                for vertices,faces in gripper_meshes(tcp-approach*distance,rotation,open_q,model):
                    cross=triangle_crossings(bag,data['faces'],vertices,faces)['strict_crossing_pairs']
                    min_height=min(min_height,float(vertices[:,2].min()-table_z))
                    crossing.append(cross)
                    if cross or min_height<.008:all_clear=False;break
                if not all_clear:break
            if not all_clear:continue
            closure_cross=[]
            for vertices,faces in gripper_meshes(tcp,rotation,.0006,model):
                cross=triangle_crossings(bag,nonpatch_faces,vertices,faces)['strict_crossing_pairs']
                closure_cross.append(cross)
            if sum(closure_cross):continue
            score=abs(height-.05)+.025*abs(y[2])+.00005*abs(angle)
            out.append(dict(handle_grid_row=row,wrist_roll_about_jaw_axis_deg=angle,material_indices=grid[row],pinch_center_world=pinch,hand_position_world=tcp,pregrasp_hand_position_world=tcp-approach*.04,hand_quat_wxyz=quat_wxyz(rotation),jaw_normal_world=y,finger_direction_world=approach,table_clearance_m=min_height,palm_outward_distance_from_mouth_plane_m=outside,open_approach_crossing_pairs=crossing,closed_gripper_nonpatch_crossing_pairs=closure_cross,score=score))
    out.sort(key=lambda item:item['score'])
    return dict(candidates=out,notes=['Recompute after teddy release; the strap can move substantially.',
      'Use the returned side approach, not a vertical descent with the same jaw axis.',
      'Close gradually, and use a small 20–30 mm test lift to confirm retention.',
      'The gripper collision mesh and approach are checked against both cloth handles and body, and against the tabletop.',
      'Only the selected local strap patch is exempted during the closed-jaw collision screen.',
      'If no elevated candidate exists, lift the first held handle slowly until a free leg becomes accessible.',
      'Whole-arm, teddy, first-gripper collision checks and frictional force verification remain necessary.'])

def kabsch_pose(rest_points, current_points, weights=None):
    """Least-squares rigid motion from matching material nodes; report deformation error."""
    x=np.asarray(rest_points,dtype=float);y=np.asarray(current_points,dtype=float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3:raise ValueError('Matching Nx3 material-node arrays required.')
    w=np.ones(len(x)) if weights is None else np.asarray(weights,dtype=float)
    w=w/w.sum();cx=np.sum(x*w[:,None],axis=0);cy=np.sum(y*w[:,None],axis=0)
    u,_,vt=np.linalg.svd((x-cx).T@((y-cy)*w[:,None]))
    rotation=vt.T@u.T
    if np.linalg.det(rotation)<0:vt[-1]*=-1;rotation=vt.T@u.T
    translation=cy-rotation@cx
    residual=np.linalg.norm(x@rotation.T+translation-y,axis=1)
    return dict(rotation=rotation,translation=translation,rms_deformation_residual_m=float(np.sqrt(np.sum(w*residual**2))),maximum_residual_m=float(residual.max()))

def plan_observed_head_entry(bag,bear_rest_nodes,bear_current_nodes,current_hand_position,
                            current_hand_quat,rest_body_reference,current_bear_surface=None,
                            bear_faces=None,table_z=.74,table_margin=.010,finger_q=.025,
                            entry_plane_offset=(0,0),assets=ASSETS,orientation='feet_first'):
    """Use observed hanging teddy pose, preserving actual current TCP-to-toy transform.

    Rest/current nodes must refer to the SAME material node IDs. rest_body_reference
    is in the coordinates of rest_nodes (typically initial toy origin+[0,0,.032]).
    current_bear_surface and bear_faces must have matching indexing if supplied.
    With no supplied surface faces, teddy/bag crossing is explicitly untested.
    Recompute after reorientation: plush is deformable, Kabsch is only an estimate.
    orientation='feet_first' preserves the original head-along-outward-normal
    plan. 'across_mouth' places the head/feet axis across the mouth width and the
    face outward, so insertion thickness is the toy's front/back thickness.
    The latter needs a wider short-axis aperture; all collision/table screens
    still apply and a failed screen returns geometric_candidate_available=False.
    """
    bag=np.asarray(bag);nodes=np.asarray(bear_current_nodes);model=model_data(assets);data=model[0]
    mouth,frame=current_mouth_frame(bag,assets)
    if orientation=='feet_first':
        desired_rotation=frame['bear_orientation_matrix']
    elif orientation=='across_mouth':
        desired_rotation=np.column_stack((-frame['second_plane_axis_world'],
                                         frame['major_axis_world'],
                                         frame['outward_normal_world']))
    else:
        raise ValueError("orientation must be 'feet_first' or 'across_mouth'")
    pose=kabsch_pose(bear_rest_nodes,nodes)
    delta=desired_rotation@pose['rotation'].T
    reference=pose['rotation']@np.asarray(rest_body_reference)+pose['translation']
    hand_now=np.asarray(current_hand_position);handR=delta@matrix_wxyz(current_hand_quat)
    center=frame['entry_center_world']+frame['plane_basis_world']@np.asarray(entry_plane_offset)
    normal=frame['outward_normal_world'];surface=nodes if current_bear_surface is None else np.asarray(current_bear_surface)
    def waypoint(depth):
        body=center-normal*depth
        tcp=body+delta@(hand_now-reference)
        return dict(insertion_depth_m=float(depth),body_reference_world=body,hand_position_world=tcp,hand_quat_wxyz=quat_wxyz(handR),predicted_pinch_center_world=tcp+handR[:,2]*PAD_OFFSET)
    scans=[];last_clear=None;first_blocked=None
    for depth in np.arange(0,.1801,.005):
        wp=waypoint(depth);vv=(surface-reference)@delta.T+wp['body_reference_world']
        gap=float(vv[:,2].min()-table_z)
        teddy_cross=None if bear_faces is None else triangle_crossings(bag,data['faces'],vv,np.asarray(bear_faces))['strict_crossing_pairs']
        gripper_cross=[]
        for gv,gf in gripper_meshes(wp['hand_position_world'],handR,finger_q,model):
            gripper_cross.append(triangle_crossings(bag,data['faces'],gv,gf)['strict_crossing_pairs'])
        clear=gap>=table_margin and teddy_cross in (None,0) and sum(gripper_cross)==0
        scans.append(dict(depth_m=float(depth),table_clearance_m=gap,teddy_bag_crossings=teddy_cross,gripper_bag_crossings=gripper_cross,clear=clear))
        if clear:last_clear=float(depth)
        else:first_blocked=float(depth);break
    release_depth=max(0.,(last_clear or 0.)-.005)
    return dict(geometric_candidate_available=mouth['metrics']['planar_aperture_reliable'] and last_clear is not None,
      orientation=orientation,
      kabsch=pose,fitted_current_body_reference_world=reference,observed_to_desired_rotation=delta,
      desired_bear_orientation_matrix=desired_rotation,frame=frame,
      path=[dict(name=name,**waypoint(depth)) for name,depth in [('outside',-.15),('approach',-.08),('mouth',0),('release_candidate',release_depth)]],
      post_release_retreat=waypoint(release_depth-.15),last_clear_sample_depth_m=last_clear,
      first_blocked_sample_depth_m=first_blocked,depth_screening=scans,
      limitations=['Global Kabsch estimates average pose of a deformable toy; RMS residual quantifies failure of rigid assumption.',
      'Reorient while safely lifted, then recompute this helper on new observed state before entering mouth.',
      'The current-to-target rigid transform preserves observed TCP-to-toy geometry; it does not command or teleport object nodes.',
      'No full-arm collision check, contact-force prediction or continuous collision proof is included.',
      'A geometrically reachable release is not proof of completed insertion; verify actual containment after settling.'])

def choose_observed_entry(bag,bear_rest_nodes,bear_current_nodes,current_hand_position,
                          current_hand_quat,rest_body_reference,current_bear_surface=None,
                          bear_faces=None,table_z=.74,table_margin=.010,finger_q=.025,
                          entry_plane_offset=(0,-.02),assets=ASSETS):
    """Compare two contact-preserving entry poses using the current measured state.

    Returns {'selected_plan': plan or None, 'alternatives': summaries, ...}.
    Only plans passing the existing static toy, gripper, and table screens are
    eligible. Rank by predicted surface containment at the clear release pose,
    then smaller observed-to-desired rotation. This prediction assumes a rigid
    transform of the CURRENT deformed surface, not future cloth/soft-body motion.
    It is not an instruction to force a blocked path or evidence of actual entry.
    """
    bag=np.asarray(bag)
    model=model_data(assets);asset=model[0]
    mouth,_=current_mouth_frame(bag,assets)
    rim=np.r_[asset['panel_front_grid'][-1],asset['panel_back_grid'][-1][-2:0:-1]]
    cavity_faces=None if mouth['cap'] is None else np.concatenate((
        asset['faces'][asset['body_face_indices']],rim[mouth['cap']]))
    surface=np.asarray(bear_current_nodes if current_bear_surface is None else current_bear_surface)
    if current_bear_surface is None and bear_faces is not None:
        # With FEM node input, interior nodes must not inflate a surface fraction.
        surface=surface[np.unique(np.asarray(bear_faces,dtype=int))]
    kw=dict(bag=bag,bear_rest_nodes=bear_rest_nodes,bear_current_nodes=bear_current_nodes,
            current_hand_position=current_hand_position,current_hand_quat=current_hand_quat,
            rest_body_reference=rest_body_reference,current_bear_surface=current_bear_surface,
            bear_faces=bear_faces,table_z=table_z,table_margin=table_margin,
            finger_q=finger_q,entry_plane_offset=entry_plane_offset,assets=assets)
    alternatives=[];eligible=[]
    for orientation in ('feet_first','across_mouth'):
        plan=plan_observed_head_entry(**kw,orientation=orientation)
        angle=float(np.degrees(np.arccos(np.clip((np.trace(plan['observed_to_desired_rotation'])-1)/2,-1,1))))
        summary=dict(orientation=orientation,
                     geometric_candidate_available=bool(plan['geometric_candidate_available']),
                     rotation_from_observed_pose_deg=angle,
                     last_clear_sample_depth_m=plan['last_clear_sample_depth_m'],
                     release_depth_m=plan['path'][-1]['insertion_depth_m'],
                     predicted_surface_containment_fraction=None,
                     predicted_surface_fully_contained=False,
                     first_blocked_screen=next((s for s in plan['depth_screening'] if not s['clear']),None))
        if plan['geometric_candidate_available'] and cavity_faces is not None and bear_faces is not None:
            release=plan['path'][-1]
            predicted=(surface-plan['fitted_current_body_reference_world'])@plan['observed_to_desired_rotation'].T+release['body_reference_world']
            inside,winding=winding_inside(predicted,bag,cavity_faces)
            fraction=float(inside.mean())
            summary.update(predicted_surface_containment_fraction=fraction,
                           predicted_surface_fully_contained=bool(fraction>=.995),
                           predicted_surface_points_checked=len(predicted),
                           maximum_predicted_outward_distance_from_mouth_plane_m=float(((predicted-mouth['center'])@mouth['normal']).max()))
            plan['predicted_release_containment']=summary.copy()
            eligible.append((fraction,-angle,plan))
        elif bear_faces is None:
            summary['ineligible_reason']='Toy surface faces are required for collision-screened automatic selection.'
        alternatives.append(summary)
    eligible.sort(key=lambda item:(item[0],item[1]),reverse=True)
    return dict(selected_plan=eligible[0][2] if eligible else None,
                valid_candidate_count=len(eligible),alternatives=alternatives,
                entry_plane_offset=np.asarray(entry_plane_offset),
                ranking='Passing static geometry first; higher predicted surface containment, then smaller rotation.',
                limitations=['Predicted containment is evaluated in the measured bag with a temporary mouth cap; actual settling can differ.',
                             'No eligible plan means stop or enlarge/reposition the mouth and remeasure; blocked paths are never selected.',
                             'A selected plan can still have incomplete predicted containment; inspect the returned fraction and verify the actual result.'])

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory',type=Path)
    parser.add_argument('--frame',type=int,default=-1)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();data=np.load(args.trajectory);bag=data['bag'][args.frame]
    report=dict(source=str(args.trajectory),frame=args.frame,time_s=float(data['time'][args.frame]),head_entry=plan_head_entry(bag),second_handle=second_handle_candidates(bag))
    text=json.dumps(jsonable(report),indent=2)
    if args.output:args.output.write_text(text)
    else:print(text)

if __name__=='__main__':main()

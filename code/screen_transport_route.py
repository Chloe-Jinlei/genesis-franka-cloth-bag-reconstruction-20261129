"""CPU screening of translational teddy/gripper routes against observed cloth.

This proposes TCP waypoints, never modifies simulated objects. Held teddy shape,
gripper rotation and cloth are frozen at the measured input frame. Fresh GPU
feedback and whole-arm IK/collision checks are separately required.
"""
from pathlib import Path
import argparse, json
import numpy as np
from scipy.spatial import cKDTree
from manipulation_geometry import model_data, gripper_meshes, matrix_wxyz, quat_wxyz, PAD_OFFSET
from verify_trajectory import triangle_crossings, jsonable


def screen_route(bag, bag_faces, meshes, source_tcp, waypoints, spacing=.005):
    """Check every <=spacing translation increment, including every waypoint."""
    points=[];segment_labels=[]
    for segment,(start,end) in enumerate(zip(waypoints[:-1],waypoints[1:])):
        count=max(1,int(np.ceil(np.linalg.norm(np.asarray(end)-start)/spacing)))
        for j in range(count+1):
            if segment and j==0:continue
            points.append(np.asarray(start)+(np.asarray(end)-start)*(j/count))
            segment_labels.append(segment)
    records=[];first=None;maxcross={name:0 for name,_,_ in meshes}
    bagtree=cKDTree(bag)
    bt=bag[bag_faces];bc=bt.mean(1);br=np.linalg.norm(bt-bc[:,None,:],axis=2).max(1)
    center_tree=cKDTree(bc)
    mesh_spheres={name:(v[f].mean(1),np.linalg.norm(v[f]-v[f].mean(1)[:,None,:],axis=2).max(1)) for name,v,f in meshes}
    minimum_lower_bound={name:float('inf') for name,_,_ in meshes}
    for i,tcp in enumerate(points):
        shift=tcp-source_tcp;row={'sample':i,'segment':segment_labels[i],'tcp_world':tcp,'meshes':{}}
        for name,v,f in meshes:
            vv=v+shift
            crossing=triangle_crossings(bag,bag_faces,vv,f)
            nearest_vertex=float(bagtree.query(vv)[0].min())
            centers,radii=mesh_spheres[name]
            sphere_lower=float(np.min(center_tree.query(centers+shift)[0]-radii)-br.max())
            minimum_lower_bound[name]=min(minimum_lower_bound[name],sphere_lower)
            row['meshes'][name]={'strict_crossing_pairs':crossing['strict_crossing_pairs'],
                'example_face_pairs':crossing['example_face_pairs'],
                'triangle_sphere_separation_lower_bound_m':sphere_lower,
                'nearest_vertex_distance_m_not_surface_clearance':nearest_vertex,
                'table_clearance_m':float(vv[:,2].min()-.74)}
            maxcross[name]=max(maxcross[name],crossing['strict_crossing_pairs'])
            if crossing['strict_crossing_pairs'] and first is None:first={'sample':i,'segment':segment_labels[i],'tcp_world':tcp,'mesh':name,'crossing':crossing}
        records.append(row)
    return {'sampled_crossing_free':first is None,'first_crossing':first,'maximum_crossing_pairs_by_mesh':maxcross,
            'sample_count':len(points),'maximum_translation_increment_m':spacing,
            'conservative_static_continuous_separation_lower_bound_m':{name:value-spacing/2 for name,value in minimum_lower_bound.items()},
            'separation_bound_method':'Each surface triangle lies in its centroid bounding sphere. Minimum nearest-centroid distance minus moving triangle radius and maximum cloth triangle radius is a lower bound on surface distance. Subtract half sampling spacing for the intervening pure translations; fixed geometry and orientation only.',
            'path_length_m':float(sum(np.linalg.norm(np.asarray(b)-a) for a,b in zip(waypoints[:-1],waypoints[1:]))),
            'waypoints_tcp_world':waypoints,'records':records}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path);p.add_argument('--time',type=float,default=32.32)
    p.add_argument('--target',type=float,nargs=3,default=[-.2498146135644519,.27530790023607904,1.1003451473987234])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--spacing',type=float,default=.005)
    p.add_argument('--symmetric-grasp',action='store_true',help='Rotate only gripper 180 degrees around local Z; retain observed teddy shape as a symmetric regrasp prediction')
    a=p.parse_args();d=np.load(a.trajectory);i=int(np.argmin(abs(d['time']-a.time)))
    model=model_data();asset=model[0];bag=d['bag'][i];hand=d['hand_pose'][i,1]
    R=matrix_wxyz(hand[3:]);tcp=hand[:3]+R[:,2]*PAD_OFFSET;q=float(d['qpos'][i,1,7:9].mean())
    if a.symmetric_grasp:R=R@np.diag([-1.,-1.,1.])
    mesh=[('teddy',d['bear'][i],d['bear_faces'])]+[(name,v,f) for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(hand[:3],R,q,model))]
    target=np.asarray(a.target)
    candidates={'direct':[tcp,target]}
    for y,z in [( .35,1.10),(.40,1.10),(.40,1.14),(.42,1.14),(.45,1.14)]:
        candidates[f'far_y_{y:.2f}_z_{z:.2f}']=[tcp,np.array([tcp[0],tcp[1],z]),np.array([tcp[0],y,z]),np.array([target[0],y,z]),target]
    report={'source':str(a.trajectory.resolve()),'source_frame':i,'source_time_s':float(d['time'][i]),
        'hand_quaternion_wxyz':quat_wxyz(R),'symmetric_regrasp_prediction':a.symmetric_grasp,'initial_tcp_world':tcp,'finger_aperture_m':2*q,
        'candidates':{},'limitations':['All cloth and observed deformed teddy geometry are frozen at the source frame; this is a transport geometry screen, not dynamics.',
        'Samples are separated by at most the stated TCP translation distance. This is not a continuous collision certificate.',
        'Vertex distance is an upper bound on actual surface distance and must not be interpreted as guaranteed clearance.',
        'Whole-arm reachability, arm/arm collision, force/friction retention and cloth motion require separate checks.']}
    for name,path in candidates.items():
        report['candidates'][name]=screen_route(bag,d['bag_faces'],mesh,tcp,path,a.spacing)
        print(name,report['candidates'][name]['sampled_crossing_free'],report['candidates'][name]['maximum_crossing_pairs_by_mesh'],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(jsonable(report),indent=2)+'\n')


if __name__=='__main__':main()

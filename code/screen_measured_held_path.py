"""CPU cloth sweep for an IK route, preserving measured teddy-to-hand geometry.

The observed teddy is carried as a rigid prediction for screening only. Nothing
is imposed on deformable simulation nodes. Actual reorientation must be followed
by another measured-state check before executing the insertion path.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree
from manipulation_geometry import model_data,gripper_meshes,matrix_wxyz,PAD_OFFSET
from verify_trajectory import triangle_crossings,jsonable


def run(trajectory,route_file,output,frame=-1,spacing=.005,angle_deg=2.):
    d=np.load(trajectory);h=d['hand_pose'][frame,1];R0=matrix_wxyz(h[3:]);tcp0=h[:3]+R0[:,2]*PAD_OFFSET
    bag=d['bag'][frame];bf=d['bag_faces'];bear_local=(d['bear'][frame]-tcp0)@R0
    route=json.loads(Path(route_file).read_text());samples=route['samples']
    model=model_data();q=float(d['qpos'][frame,1,7:9].mean());bt=bag[bf];bc=bt.mean(1)
    br=np.linalg.norm(bt-bc[:,None,:],axis=2).max(1);tree=cKDTree(bc)
    report={'source':str(Path(trajectory).resolve()),'source_time_s':float(d['time'][frame]),'route':str(Path(route_file).resolve()),
        'full_task_verified':False,'per_stage':{},'records':[],
        'limitations':['Cloth is frozen and the measured deformed teddy is transported rigidly with the hand for geometric screening only.',
        'Maximum TCP step and angular step bound sampling; strict crossings are reported. A positive triangle-sphere separation lower bound minus half neighboring surface displacement also certifies no geometric crossing on that fixed-shape segment.',
        'This does not predict dynamic deformation, frictional retention, arm/teddy collision, or successful insertion.']}
    previous={'tcp':tcp0,'hand_quat_wxyz':h[3:],'finger_q':q};maxsurface=0.
    previous_bounds={}
    initial_meshes=[('teddy',d['bear'][frame],d['bear_faces'])]+[(name,v,f) for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(h[:3],R0,q,model))]
    for name,v,f in initial_meshes:
        tri=v[f];centers=tri.mean(1);radii=np.linalg.norm(tri-centers[:,None,:],axis=2).max(1)
        previous_bounds[name]=float(np.min(tree.query(centers)[0]-radii)-br.max())
    for sample in samples:
        stage=sample['stage'];p0=np.asarray(previous['tcp']);p1=np.asarray(sample['tcp'])
        q0=float(np.asarray(previous.get('finger_q',q)).mean());q1=float(np.asarray(sample.get('finger_q',q0)).mean())
        released=sample.get('teddy_mode')=='released_fixed'
        if released and 'released_teddy_vertices' not in route:
            raise ValueError('released_fixed route must provide released_teddy_vertices; never carry the released toy with the hand.')
        ra=Rotation.from_quat(np.roll(previous['hand_quat_wxyz'],-1));rb=Rotation.from_quat(np.roll(sample['hand_quat_wxyz'],-1))
        angle=float((ra.inv()*rb).magnitude());n=max(1,int(np.ceil(np.linalg.norm(p1-p0)/spacing)),int(np.ceil(angle/np.deg2rad(angle_deg))))
        interp=Slerp([0,1],Rotation.concatenate([ra,rb]))
        for j in range(1,n+1):
            frac=j/n;tcp=(1-frac)*p0+frac*p1;R=interp([frac]).as_matrix()[0];handpos=tcp-R[:,2]*PAD_OFFSET
            bear=np.asarray(route['released_teddy_vertices']) if released else bear_local@R.T+tcp
            jaw=(1-frac)*q0+frac*q1
            meshes=[('teddy',bear,d['bear_faces'])]+[(name,v,f) for name,(v,f) in zip(['palm','left_finger','right_finger'],gripper_meshes(handpos,R,jaw,model))]
            row={'stage':stage,'tcp_world':tcp,'hand_quat_wxyz':np.roll(interp([frac]).as_quat()[0],1),'finger_q':jaw,'teddy_mode':'released_fixed' if released else 'held','meshes':{}}
            st=report['per_stage'].setdefault(stage,{'samples':0,'crossing_samples':0,'first_crossing':None,'maximum_crossing_pairs':{},'minimum_static_segment_separation_lower_bound_m':{},'minimum_table_clearance_m':{}})
            st['samples']+=1;crossed=False
            for name,v,f in meshes:
                cr=triangle_crossings(bag,bf,v,f);tri=v[f];centers=tri.mean(1);radii=np.linalg.norm(tri-centers[:,None,:],axis=2).max(1)
                current_lower=float(np.min(tree.query(centers)[0]-radii)-br.max())
                rho=float(np.linalg.norm(v-tcp,axis=1).max());movement=np.linalg.norm(p1-p0)/n+rho*angle/n
                if name in ('left_finger','right_finger'):movement+=abs(q1-q0)/n
                if name=='teddy' and released:movement=0.
                lower=min(previous_bounds[name],current_lower)-movement/2
                previous_bounds[name]=current_lower;maxsurface=max(maxsurface,float(movement))
                gap=float(v[:,2].min()-.74)
                row['meshes'][name]={'strict_crossing_pairs':cr['strict_crossing_pairs'],'triangle_sphere_segment_separation_lower_bound_m':lower,'table_clearance_m':gap,'example_face_pairs':cr['example_face_pairs']}
                st['maximum_crossing_pairs'][name]=max(st['maximum_crossing_pairs'].get(name,0),cr['strict_crossing_pairs'])
                st['minimum_static_segment_separation_lower_bound_m'][name]=min(st['minimum_static_segment_separation_lower_bound_m'].get(name,float('inf')),lower)
                st['minimum_table_clearance_m'][name]=min(st['minimum_table_clearance_m'].get(name,float('inf')),gap)
                if cr['strict_crossing_pairs']:
                    crossed=True
                    if st['first_crossing'] is None:st['first_crossing']={'tcp_world':tcp,'mesh':name,'details':cr}
            st['crossing_samples']+=int(crossed);report['records'].append(row)
        previous=sample
    report['samples']=len(report['records']);report['maximum_predicted_surface_increment_m']=maxsurface
    report['sampled_cloth_crossing_free']=all(s['crossing_samples']==0 for s in report['per_stage'].values())
    Path(output).write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print(json.dumps(jsonable({k:v for k,v in report.items() if k!='records'}),indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('route',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--frame',type=int,default=-1)
    a=p.parse_args();run(a.trajectory,a.route,a.output,a.frame)

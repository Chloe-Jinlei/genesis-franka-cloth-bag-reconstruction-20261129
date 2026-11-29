"""Offline FK/contact-clearance audit of newly recorded run05; no GPU."""
from pathlib import Path
import itertools,json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/run05'
d=np.load(OUT/'trajectory.npz'); a=np.load(ROOT/'assets/flat_two_panel_bag_offset40_coarse.npz')
m=mujoco.MjModel.from_xml_path(str(ROOT/'assets/panda_tactile.xml')); md=mujoco.MjData(m)
hand=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'hand')
pads=[i for i in range(m.ngeom) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_contype[i]>0 and m.geom_bodyid[i] in [mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,k) for k in ('left_finger','right_finger')]]
signs=np.array(list(itertools.product([-1,1],repeat=3)))
base_positions=[np.array([-.60,-.28,.75]),np.array([.30,.24,.75])]
base_rotations=[Rotation.from_euler('z',55,degrees=True).as_matrix(),Rotation.from_euler('z',-125,degrees=True).as_matrix()]
T=len(d['time']);tcp=np.zeros((T,2,3));pad_bottom=np.full((T,2),np.inf);handpos=np.zeros((T,2,3));handrot=np.zeros((T,2,3,3))
for i in range(T):
 for j in range(2):
  md.qpos[:]=d['qpos'][i,j];mujoco.mj_forward(m,md)
  Rb=base_rotations[j];base=base_positions[j]
  p=Rb@md.xpos[hand]+base;R=Rb@md.xmat[hand].reshape(3,3)
  handpos[i,j]=p;handrot[i,j]=R;tcp[i,j]=p+R@np.array([0,0,.1029])
  corners=[]
  for g in pads:
   local=signs*m.geom_size[g]
   v=(local@md.geom_xmat[g].reshape(3,3).T+md.geom_xpos[g])@Rb.T+base
   v=v[(np.abs(v[:,0])<=.85)&(np.abs(v[:,1])<=.6)]
   if len(v):corners.append(v)
  if corners:pad_bottom[i,j]=np.concatenate(corners)[:,2].min()
first=d['bag'][:,a['grasp_front_x_minus40']].mean(1)
second=d['bag'][:,a['grasp_back_x_plus']].mean(1)
first_dist=np.linalg.norm(first-tcp[:,0],axis=1);second_dist=np.linalg.norm(second-tcp[:,1],axis=1)
first_local=np.einsum('ti,tij->tj',first-handpos[:,0],handrot[:,0])
second_local=np.einsum('ti,tij->tj',second-handpos[:,1],handrot[:,1])
report={'method':'CPU MuJoCo forward kinematics from saved qpos and supplied MJCF, fixed base transforms from saved run05 source. Table overlap checked for all 10 collision pad boxes; no IPC proxy rotations were recorded, so this audits rendered rigid geometry only.', 'sample_count':T, 'pad_collision_geoms':pads}
report['pad_table']={}
for j,name in enumerate(['left','right']):
 q=d['qpos'][:,j,7:9];i=int(np.argmin(pad_bottom[:,j]));bad=pad_bottom[:,j]<.7395
 report['pad_table'][name]={'minimum_pad_world_z':float(pad_bottom[i,j]),'maximum_table_penetration_m':float(max(0,.74-pad_bottom[i,j])),'worst_time':float(d['time'][i]),'worst_stage':str(d['stages'][i]),'frames_penetrating_over_0p5mm':int(bad.sum()),'first_penetration_time':float(d['time'][np.flatnonzero(bad)[0]]) if bad.any() else None,'finger_q_min_m':q.min(0).tolist(),'finger_q_max_m':q.max(0).tolist()}
report['selected_frames']=[]
for t in [0,1.4,2.6,5.8,10.7,12.5,18.7,19.45,21.5,22.35,24.35,25.85,26,26.2,26.4,26.6,26.85,27.2,27.85,28.35]:
 i=int(np.argmin(abs(d['time']-t)))
 report['selected_frames'].append({'time':float(d['time'][i]),'stage':str(d['stages'][i]),'tcp':tcp[i].tolist(),'first_grasp_patch_local':first_local[i].tolist(),'second_grasp_patch_local':second_local[i].tolist(),'first_patch_to_tcp_m':float(first_dist[i]),'second_patch_to_tcp_m':float(second_dist[i]),'pad_min_z':pad_bottom[i].tolist()})
mech=json.loads((OUT/'mechanics_audit.json').read_text()); iv=np.asarray(mech['teddy_tetrahedra']['frames_with_inverted_or_zero_tetrahedra'],int)
report['inversion']={'first_time':float(d['time'][iv[0]]) if len(iv) else None,'first_stage':str(d['stages'][iv[0]]) if len(iv) else None,'frames':len(iv),'stages':{str(s):int(np.sum(d['stages'][iv]==s))for s in np.unique(d['stages'][iv])}}
minJ=np.array(mech['teddy_tetrahedra']['per_frame_min_relative_volume']);ii=int(minJ.argmin());report['inversion']['worst_time']=float(d['time'][ii]);report['inversion']['worst_stage']=str(d['stages'][ii])
(OUT/'contact_clearance_audit.json').write_text(json.dumps(report,indent=2));np.savez_compressed(OUT/'reconstructed_hand_poses.npz',time=d['time'],tcp=tcp,handpos=handpos,handrot=handrot,pad_min_z=pad_bottom,first_local=first_local,second_local=second_local)
print(json.dumps(report,indent=2))

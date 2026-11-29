"""CPU-only continuous IK/collision screen for symmetric teddy regrasp.

Reads this task's checkpoints and trajectories. No Genesis initialization,
controller mutation, dynamics claims, or object-state commands.
"""
from pathlib import Path
import argparse, copy, json, xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from audit_grasps import collision_vertices
from manipulation_geometry import choose_observed_entry, jsonable

ROOT=Path(__file__).resolve().parent
TCP=np.array([0.,0.,.1029])
BASE=np.array([.3,.24,.75]); BASE_R=Rotation.from_euler('z',-125,degrees=True)

def checkpoint(path):
    import torch
    c=json.loads((path/'controller_state.json').read_text())
    saved=torch.load(path/'genesis_state.pt',map_location='cpu',weights_only=False)
    fields={s['solver_class']:s['fields'] for s in saved['solver_states'] if s['fields'] is not None}
    q=fields['RigidSolver']['qpos'][0].numpy().reshape(2,9)
    positions=fields['FEMSolver']['_pos'][0].numpy(); bag_n=len(c['bag_map'])
    return c,q,positions[:bag_n][c['bag_map']],positions[bag_n:][c['bear_map']]

def dual_model(held_toy_vertices=None):
    root=ET.parse(ROOT/'assets/panda_tactile.xml').getroot()
    root.find('compiler').set('meshdir',str(ROOT/'assets/franka_meshes'))
    world=root.find('worldbody');original=copy.deepcopy(world.find('body'));world.clear()
    for prefix,base,yaw in [('left',[-.6,-.28,.75],55),('right',BASE,-125)]:
        b=copy.deepcopy(original);b.set('pos',' '.join(map(str,base)))
        quat=Rotation.from_euler('z',yaw,degrees=True).as_quat()[[3,0,1,2]]
        b.set('quat',' '.join(map(str,quat)))
        for e in b.iter():
            if 'name' in e.attrib:e.set('name',prefix+'_'+e.get('name'))
        world.append(b)
    if held_toy_vertices is not None:
        # CPU-only conservative collision envelope, never a simulation object.
        ET.SubElement(root.find('asset'),'mesh',name='audit_held_toy_hull',
                      vertex=' '.join(map(str,np.asarray(held_toy_vertices).reshape(-1))))
        b=ET.SubElement(world,'body',name='audit_held_toy',mocap='true')
        ET.SubElement(b,'geom',name='audit_held_toy_geom',type='mesh',
                      mesh='audit_held_toy_hull',contype='0',conaffinity='0')
    for tag in ('tendon','equality','actuator','keyframe','contact'):
        elem=root.find(tag)
        if elem is not None:root.remove(elem)
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class Screen:
    def __init__(self,left_q):
        self.m=mujoco.MjModel.from_xml_path(str(ROOT/'assets/panda_tactile.xml'))
        self.d=mujoco.MjData(self.m);self.hand=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_BODY,'hand')
        self.limits=self.m.jnt_range[:7];self.dm=dual_model();self.dd=mujoco.MjData(self.dm)
        self.left_q=np.array(left_q);self.fingers=np.array([.04,.04])
        self.geoms={g:collision_vertices(self.m,g) for g in range(self.m.ngeom) if self.m.geom_contype[g] or self.m.geom_conaffinity[g]}
        self.geoms={g:v for g,v in self.geoms.items() if v is not None}
    def pose(self,q):
        self.d.qpos[:7]=q;self.d.qpos[7:]=self.fingers;mujoco.mj_kinematics(self.m,self.d)
        R=BASE_R*Rotation.from_matrix(self.d.xmat[self.hand].reshape(3,3))
        p=BASE_R.apply(self.d.xpos[self.hand])+BASE
        return p+R.apply(TCP),R
    def solve(self,q,tcp,R):
        target=BASE_R.inv().apply(tcp-R.apply(TCP)-BASE);tr=BASE_R.inv()*R
        def residual(x):
            self.d.qpos[:7]=x;self.d.qpos[7:]=self.fingers;mujoco.mj_kinematics(self.m,self.d)
            actual=Rotation.from_matrix(self.d.xmat[self.hand].reshape(3,3))
            return np.r_[self.d.xpos[self.hand]-target,.2*(tr.inv()*actual).as_rotvec()]
        eps=1e-6
        q=least_squares(residual,np.clip(q,self.limits[:,0]+eps,self.limits[:,1]-eps),bounds=(self.limits[:,0]+eps,self.limits[:,1]-eps),max_nfev=350,xtol=1e-9,ftol=1e-9,gtol=1e-9).x
        e=residual(q);mujoco.mj_forward(self.m,self.d)
        clearance=1.
        for g,v in self.geoms.items():
            w=BASE_R.apply(v@self.d.geom_xmat[g].reshape(3,3).T+self.d.geom_xpos[g])+BASE
            over=(abs(w[:,0])<=.85)&(abs(w[:,1])<=.6)
            if over.any():clearance=min(clearance,float(w[over,2].min()-.74))
        self.dd.qpos[:9]=self.left_q;self.dd.qpos[9:16]=q;self.dd.qpos[16:]=self.fingers;mujoco.mj_forward(self.dm,self.dd)
        contacts=[]
        for c in self.dd.contact:
            a=mujoco.mj_id2name(self.dm,mujoco.mjtObj.mjOBJ_BODY,int(self.dm.geom_bodyid[c.geom1]));b=mujoco.mj_id2name(self.dm,mujoco.mjtObj.mjOBJ_BODY,int(self.dm.geom_bodyid[c.geom2]))
            if c.dist<-.0005 and (a.startswith('right') or b.startswith('right')):
                contacts.append(dict(a=a,b=b,depth_m=float(c.dist),interarm=a.startswith('left')!=b.startswith('left')))
        row=dict(q=q,tcp=tcp,hand_quat_wxyz=R.as_quat()[[3,0,1,2]],position_error_m=float(np.linalg.norm(e[:3])),rotation_error_deg=float(np.linalg.norm(e[3:])/.2*180/np.pi),table_clearance_m=clearance,minimum_joint_margin_rad=float(np.minimum(q-self.limits[:,0],self.limits[:,1]-q).min()),contacts=contacts)
        row['passes']=row['position_error_m']<.003 and row['rotation_error_deg']<2 and clearance>=0 and not contacts
        return q,row
    def segment(self,q,start_tcp,start_R,end_tcp,end_R,name,n=25):
        interp=Slerp([0,1],Rotation.from_matrix([start_R.as_matrix(),end_R.as_matrix()]));rows=[]
        for u in np.linspace(0,1,n+1)[1:]:
            tcp=start_tcp+(end_tcp-start_tcp)*u;R=interp(u);q,row=self.solve(q,tcp,R);row.update(stage=name,fraction=float(u));rows.append(row)
            if not row['passes']:break
        return q,rows

def run(args):
    c,q_initial,bag,bear=checkpoint(args.checkpoint);ref=np.load(args.reference)
    grasp_y=c['args']['teddy_grasp_y'] if args.grasp_y is None else args.grasp_y
    pick=np.array([bear[:,0].mean(),bear[:,1].mean()+grasp_y,bear[:,2].min()+c['args']['teddy_grasp_z']])
    output=dict(checkpoint=str(args.checkpoint),reference=str(args.reference),pick_world=pick,initial_q=q_initial,candidates=[],limitations=['Sampled CPU kinematics, not a dynamics/retention certificate.','The future lifted teddy pose uses the actual run21 hanging shape translated to this grasp, assuming symmetric jaws do not alter average hanging pose. Recompute from observed simulation state.','Rigid collision geometry is checked, including both arms and the tabletop. Dynamic cloth and toy collisions away from the planner release scan are not certified.'])
    for yaw in args.yaws:
        s=Screen(q_initial[0]);q=q_initial[1,:7].copy();tcp,R=s.pose(q);pick_R=Rotation.from_euler('xyz',[180,0,yaw],degrees=True);rows=[];milestones=[]
        for name,target in [('approach',pick+[0,0,.12]),('lower',pick),('lift',pick+[0,0,.16])]:
            if name=='lift':s.fingers[:]=float(ref['qpos'][-1,1,7:9].mean())
            q,part=s.segment(q,tcp,R,target,pick_R,name,30);rows+=part
            milestones.append(dict(stage=name,q=q.copy(),passes=part[-1]['passes']))
            if not part[-1]['passes']:break
            tcp=target;R=pick_R
        candidate=dict(yaw_deg=yaw,pick_quat_wxyz=pick_R.as_quat()[[3,0,1,2]],grasp_and_lift_pass=rows[-1]['passes'] and rows[-1]['stage']=='lift',milestones=milestones,samples=rows)
        print(json.dumps(jsonable({k:v for k,v in candidate.items() if k!='samples'})),flush=True)
        if candidate['grasp_and_lift_pass'] and not args.stop_after_lift:
            h=ref['hand_pose'][-1,1];old_R=Rotation.from_quat(h[3:][[1,2,3,0]]);old_tcp=h[:3]+old_R.apply(TCP);shift=tcp-old_tcp
            new_hand=tcp-pick_R.apply(TCP)
            choice=choose_observed_entry(ref['bag'][-1],ref['bear_initial'],ref['bear_nodes'][-1]+shift,new_hand,pick_R.as_quat()[[3,0,1,2]],[.275,-.255,.774],current_bear_surface=ref['bear'][-1]+shift,bear_faces=ref['bear_faces'],finger_q=float(s.fingers.mean()))
            plan=choice['selected_plan'];candidate['entry_choice']=choice
            if plan is not None:
                goal_R=Rotation.from_quat(np.asarray(plan['path'][0]['hand_quat_wxyz'])[[1,2,3,0]])
                s.left_q=ref['qpos'][-1,0]
                path=[('lift_reorient',tcp+[0,0,.14])]
                if args.bypass_y is not None:
                    outside=np.asarray(plan['path'][0]['hand_position_world'])+goal_R.apply(TCP)
                    route_z=max(args.bypass_z,float(tcp[2]+.14))
                    route_x=tcp[0] if args.bypass_x is None else args.bypass_x
                    path += [('bypass_rise',np.array([tcp[0],tcp[1],route_z]))]
                    if args.bypass_x is not None:
                        path += [('bypass_side_x',np.array([route_x,tcp[1],route_z]))]
                    path += [('bypass_far_y',np.array([route_x,args.bypass_y,route_z])),
                             ('bypass_lateral',np.array([outside[0],args.bypass_y,route_z]))]
                path += [(wp['name'],np.asarray(wp['hand_position_world'])+goal_R.apply(TCP)) for wp in plan['path']]
                for name,target in path:
                    q,part=s.segment(q,tcp,R,target,goal_R,name,35);rows+=part;milestones.append(dict(stage=name,q=q.copy(),passes=part[-1]['passes']))
                    if not part[-1]['passes']:break
                    tcp=target;R=goal_R
                candidate['entry_path_pass']=rows[-1]['passes'] and rows[-1]['stage']=='release_candidate'
                print('ENTRY',yaw,candidate['entry_path_pass'],json.dumps(jsonable({k:v for k,v in rows[-1].items() if k!='contacts'})),flush=True)
        output['candidates'].append(candidate)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(jsonable(output),indent=2))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,default=ROOT/'results/run16/checkpoints/02_open_bag');p.add_argument('--reference',type=Path,default=ROOT/'results/run21/trajectory.npz');p.add_argument('--output',type=Path,default=ROOT/'results/regrasp_cpu.json');p.add_argument('--yaws',type=float,nargs='+',default=[270,-90,90]);p.add_argument('--grasp-y',type=float,help='Override neck offset from observed surface mean Y, in metres.');p.add_argument('--stop-after-lift',action='store_true');p.add_argument('--bypass-y',type=float,help='Optional positive-Y detour before lateral translation to the mouth.');p.add_argument('--bypass-x',type=float,help='Optional X detour to avoid passing through the robot base.');p.add_argument('--bypass-z',type=float,default=1.10);run(p.parse_args())

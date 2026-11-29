"""Contact-driven dual-arm experiment. No particle pinning or scripted object poses.

All object movement after initialization comes from Genesis FEM/IPC dynamics.
This is an experiment controller: it stops if a stage's measured preconditions fail.
"""
import argparse
import json
import time
import random
import torch
from datetime import datetime, timezone
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
TCP = np.array([0., 0., .1029])
DOWN = np.array([0., 1., 0., 0.])  # wxyz


def array(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


class Experiment:
    def __init__(self, env, args):
        self.env, self.args = env, args
        self.scene, self.bag, self.bear = [env[k] for k in ('scene', 'bag', 'bear')]
        self.arms = env['arms']
        self.cameras = env['cameras']
        self.dt = args.dt
        self.step_id, self.stage = 0, 'initial'
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out/'events.jsonl').open('w', buffering=1)
        self.records = []
        self.started = time.monotonic()
        self.assets = np.load(ROOT/'assets/flat_two_panel_bag_offset40_coarse.npz')
        self.bag_faces = self.assets['faces']
        bear_mesh = trimesh.load(ROOT/'assets/bear_uniform_coarse_s663.obj', process=False, force='mesh')
        self.bear_faces = np.asarray(bear_mesh.faces)
        b0 = self.raw_vertices(self.bag)
        t0 = self.raw_vertices(self.bear)
        bag_world = self.assets['points'] + np.array([-.13, .05, .742])
        bear_world = np.asarray(bear_mesh.vertices) + np.array([.275, -.255, .742])
        bd, self.bag_map = cKDTree(b0).query(bag_world)
        td, self.bear_map = cKDTree(t0).query(bear_world)
        self.event('surface_mapping', bag_max_error_m=float(bd.max()), bear_max_error_m=float(td.max()))
        if max(bd.max(), td.max()) > .002:
            raise RuntimeError('Surface mapping failed; cannot verify object geometry.')
        self.bag_rest = b0[self.bag_map].copy()
        tet0=env['bear_initial'][env['bear_tetrahedra']]
        self.bear_rest_det=np.linalg.det(tet0[:,1:]-tet0[:,:1])
        self.writer = imageio.get_writer(self.out/'simulation.mp4', fps=1/(args.record_every*self.dt), codec='libx264', quality=7, macro_block_size=1)
        self.last_ik = [array(a.get_qpos()).copy() for a in self.arms]
        self.position_bias = [np.zeros(3),np.zeros(3)]
        self.force_holds=[None,None]
        self.finger_force_limits=[8.,8.]
        self.motion_progress=None
        self.minimum_teddy_J=1.
        self.volume_trace=[]
        self.transport_aperture=None
        self.grip_loss_steps=0
        self.deadline = datetime.fromisoformat(args.deadline_utc.replace("Z","+00:00")).timestamp() if args.deadline_utc else None
        if 'material_metadata' in env:
            (self.out/'material_hypothesis.json').write_text(json.dumps(env['material_metadata'],indent=2))
        for arm in self.arms:
            arm.set_dofs_kp([4500,4500,3500,3500,2000,2000,2000,700,700])
            arm.set_dofs_kv([220,220,180,180,100,100,100,15,15])
            lim = np.array([87,87,87,87,12,12,12,8,8.])
            arm.set_dofs_force_range(-lim, lim)
            arm.control_dofs_position(array(arm.get_qpos()))
        self.sample(render=not bool(getattr(args,"resume",None)))

    def event(self, kind, **kw):
        row = dict(event=kind, step=self.step_id, simulation_time=self.step_id*self.dt,
                   stage=self.stage, **kw)
        self.log.write(json.dumps(row, ensure_ascii=False)+'\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def raw_vertices(self, entity):
        return array(entity.get_state().pos).reshape(-1,3)

    def vertices(self):
        return self.raw_vertices(self.bag)[self.bag_map], self.raw_vertices(self.bear)[self.bear_map]

    def tcp(self, arm_idx):
        link = self.arms[arm_idx].get_link('hand')
        q = array(link.get_quat()).reshape(4)
        return array(link.get_pos()).reshape(3) + rotation(q).apply(TCP), q

    def sample(self, render=False):
        bag, bear = self.vertices()
        if not np.isfinite(bag).all() or not np.isfinite(bear).all():
            raise RuntimeError('Non-finite deformable state')
        row = dict(time=self.step_id*self.dt, bag=bag.copy(), bear=bear.copy(), stages=self.stage,
                   bear_nodes=self.raw_vertices(self.bear).copy(),
                   qpos=np.stack([array(a.get_qpos()) for a in self.arms]),
                   actuator_forces=np.stack([array(a.get_dofs_control_force()) for a in self.arms]),
                   actuator_force_limits=np.array([[87,87,87,87,12,12,12,f,f] for f in self.finger_force_limits]))
        cdata = getattr(self.scene.sim._coupler, '_coupling_data', None)
        if cdata is not None:
            row['coupling_diagnostics_valid'] = self.step_id > 0
            row['coupling_forces'] = np.asarray(cdata.out_forces).copy() if self.step_id else np.zeros_like(cdata.out_forces)
            row['coupling_torques'] = np.asarray(cdata.out_torques).copy() if self.step_id else np.zeros_like(cdata.out_torques)
            row['coupling_proxy_error_m'] = np.linalg.norm(cdata.ipc_transforms[...,:3,3]-cdata.aim_transforms[...,:3,3],axis=-1) if self.step_id else np.zeros(cdata.out_forces.shape[:-1])
            row['ipc_transforms'] = cdata.ipc_transforms.copy()
            row['rigid_target_transforms'] = cdata.aim_transforms.copy()
            if not self.step_id:
                initial=np.tile(np.eye(4),(1,len(cdata.links),1,1))
                for j,link in enumerate(cdata.links):
                    initial[0,j,:3,3]=array(link.get_pos())
                    initial[0,j,:3,:3]=rotation(array(link.get_quat())).as_matrix()
                row['ipc_transforms']=initial.copy();row['rigid_target_transforms']=initial.copy()
        row['hand_pose'] = np.stack([np.r_[array(a.get_link('hand').get_pos()),array(a.get_link('hand').get_quat())] for a in self.arms])
        contacts=self.arms[0].get_contacts(with_entity=self.arms[1])
        row['interarm_contact_count']=len(contacts['geom_a'])
        row['interarm_max_force_N']=float(np.max(np.linalg.norm(array(contacts['force_a']),axis=-1))) if len(contacts['geom_a']) else 0.
        self.records.append(row)
        if render:
            cam = self.cameras['perspective']
            result = cam.render()
            rgb = result[0] if isinstance(result, tuple) else result
            self.writer.append_data(np.asarray(rgb)[...,:3])

    def step(self, n=1):
        for _ in range(n):
            if self.deadline is not None and time.time() >= self.deadline:
                raise RuntimeError("User two-hour wall-clock limit reached; state saved for continuation")
            for arm_idx,force in enumerate(self.force_holds):
                if force is not None:
                    arm=self.arms[arm_idx]
                    vel=array(arm.get_dofs_velocity())[7:9];q=array(arm.get_qpos())[7:9]
                    command=-force-15.*vel
                    command=np.where(q<.0001,np.maximum(command,2000.*(.0001-q)-15.*vel),command)
                    arm.control_dofs_force(np.clip(command,-max(8.,force),max(8.,force)),dofs_idx_local=np.arange(7,9))
            self.scene.step()
            self.step_id += 1
            if True:
                tet=self.raw_vertices(self.bear)[self.env['bear_tetrahedra']]
                relative=np.linalg.det(tet[:,1:]-tet[:,:1])/self.bear_rest_det
                self.minimum_teddy_J=min(self.minimum_teddy_J,float(relative.min()))
                self.volume_trace.append([self.step_id*self.dt,float(relative.min())])
                if relative.min()<=0:
                    self.event('invalid_teddy_deformation',minimum_relative_volume=float(relative.min()),inverted_tets=int((relative<=0).sum()))
                    raise RuntimeError('Teddy tetrahedron inversion detected; run rejected')
            if self.transport_aperture is not None:
                aperture=float(array(self.arms[1].get_qpos())[7:9].sum())
                effort=float(np.max(np.abs(array(self.arms[1].get_dofs_control_force())[7:9])))
                lost=aperture<.75*self.transport_aperture and effort<.30
                self.grip_loss_steps=self.grip_loss_steps+1 if lost else 0
                if self.grip_loss_steps>=max(1,round(.08/self.dt)):
                    self.event('teddy_grip_unloaded',aperture_m=aperture,
                               original_aperture_m=self.transport_aperture,maximum_finger_effort_N=effort)
                    raise RuntimeError('Teddy pinch collapsed and both fingers unloaded for80ms; transport stopped')
            if self.step_id % self.args.record_every == 0:
                self.sample(render=True)
            if self.step_id % 100 == 0:
                b,t = self.vertices()
                self.event('progress', wall_seconds=time.monotonic()-self.started,
                           bag_bounds=[b.min(0).tolist(),b.max(0).tolist()],
                           bear_com=t.mean(0).tolist())

    def checkpoint(self, label):
        from checkpoint_state import save_checkpoint
        try:
            manifest=save_checkpoint(self.scene,self.out/"checkpoints"/label,
                dict(args=vars(self.args),step_id=self.step_id,stage=self.stage,
                     last_ik=self.last_ik,position_bias=self.position_bias,force_holds=self.force_holds,finger_force_limits=self.finger_force_limits,
                     motion_progress=self.motion_progress,minimum_teddy_J=self.minimum_teddy_J,bag_map=self.bag_map,bear_map=self.bear_map,
                     second_handle_indices=getattr(self,"second_handle_indices",None),
                     numpy_rng_state=np.random.get_state(),python_rng_state=random.getstate(),torch_rng_state=torch.get_rng_state(),torch_cuda_rng_state_all=torch.cuda.get_rng_state_all(),first_handle_indices=self.assets["grasp_front_center"]))
            self.event("checkpoint_saved",path=manifest["path"],status=manifest.get("status"))
        except Exception as exc:
            self.event("checkpoint_error",error=str(exc))

    def snapshot(self, label):
        self.checkpoint(label)
        for name, cam in self.cameras.items():
            result = cam.render()
            rgb = result[0] if isinstance(result, tuple) else result
            imageio.imwrite(self.out/f'{label}_{name}.png', np.asarray(rgb)[...,:3])

    def move(self, arm_idx, target, duration, stage, quat=None):
        self.stage = stage
        arm = self.arms[arm_idx]
        start, q_start = self.tcp(arm_idx)
        target = np.array(target, float)
        q_end = q_start if quat is None else np.array(quat,float)
        interp = Slerp([0,1], Rotation.from_quat(np.stack([q_start,q_end])[:,[1,2,3,0]]))
        steps = max(1, round(duration/self.dt))
        self.event('move_start', arm=arm_idx, start=start.tolist(), target=target.tolist(), duration=duration)
        previous_nominal=start.copy()
        for i in range(steps):
            self.motion_progress=dict(arm=arm_idx,target=target.tolist(),start=start.tolist(),q_start=q_start.tolist(),q_end=q_end.tolist(),duration=duration,step_in_motion=i,total_motion_steps=steps)
            if i % 5 == 0 or i == steps-1:
                u = (i+1)/steps
                s = u*u*(3-2*u)
                nominal = start + s*(target-start)
                actual,_ = self.tcp(arm_idx)
                self.position_bias[arm_idx] = np.clip(self.position_bias[arm_idx]+.15*(previous_nominal-actual),-.02,.02)
                pos = nominal + self.position_bias[arm_idx]
                previous_nominal=nominal
                q = interp(s).as_quat()[[3,0,1,2]]
                solution, err = arm.inverse_kinematics(
                    link=arm.get_link('hand'), pos=pos, quat=q, local_point=TCP,
                    init_qpos=self.last_ik[arm_idx], max_samples=1, max_solver_iters=25,
                    damping=.01, return_error=True)
                solution, err = array(solution), array(err)
                if np.linalg.norm(err[:3]) > .015:
                    self.event('ik_error', error=err.tolist(), target=pos.tolist())
                    raise RuntimeError('IK pose error >15 mm')
                if np.linalg.norm(err[3:]) > .05:
                    self.event('ik_orientation_error', error=err.tolist(), target=pos.tolist())
                    raise RuntimeError('IK orientation error >0.05 rad; transport withheld')
                self.last_ik[arm_idx] = solution
                arm.control_dofs_position(solution[:7], dofs_idx_local=np.arange(7))
            self.step()
        actual,_ = self.tcp(arm_idx)
        self.event('move_end', arm=arm_idx, actual=actual.tolist(), tracking_error=float(np.linalg.norm(actual-target)))

    def move_joints(self, arm_idx, target, duration, stage):
        """Execute a collision-screened joint route through bounded PD actuation."""
        self.stage=stage
        arm=self.arms[arm_idx]
        initial=array(arm.get_qpos())[:7].copy()
        target=np.asarray(target,dtype=float)
        if target.shape!=(7,):raise ValueError('Expected seven arm joint targets')
        duration=max(float(duration),float(np.max(np.abs(target-initial)))/.35)
        steps=max(1,round(duration/self.dt))
        self.event('joint_move_start',arm=arm_idx,start=initial.tolist(),target=target.tolist(),duration=duration)
        for i in range(steps):
            u=(i+1)/steps;s=u*u*(3-2*u)
            self.motion_progress=dict(kind='joint',arm=arm_idx,start=initial.tolist(),target=target.tolist(),duration=duration,step_in_motion=i,total_motion_steps=steps)
            arm.control_dofs_position(initial+s*(target-initial),dofs_idx_local=np.arange(7))
            self.step()
        actual=array(arm.get_qpos())
        self.last_ik[arm_idx]=actual.copy()
        self.position_bias[arm_idx]=np.zeros(3)
        error=float(np.max(np.abs(actual[:7]-target)))
        self.event('joint_move_end',arm=arm_idx,actual=actual[:7].tolist(),maximum_tracking_error_rad=error)
        if error>.05:raise RuntimeError('Screened joint waypoint tracking error >0.05 rad')

    def grip(self, arm_idx, opening, duration=.6, stage='grasp',force=4.,minimum_opening=0.):
        self.stage = stage
        self.force_holds[arm_idx]=None
        arm=self.arms[arm_idx]
        finger_ids=np.arange(7,9)
        current_opening=array(arm.get_qpos())[7:9]
        target_opening=minimum_opening*.5 if opening==0 else opening*.5
        duration=max(duration,float(np.max(np.abs(current_opening-target_opening)))/.045)
        if opening==0:
            self.finger_force_limits[arm_idx]=max(force,8.) if minimum_opening else force
            arm.set_dofs_force_range([-force,-force],[8.,8.] if minimum_opening else [force,force],dofs_idx_local=finger_ids)
            initial=array(arm.get_qpos())[7:9]
            steps=round(duration/self.dt)
            for i in range(steps):
                fraction=(i+1)/steps
                arm.control_dofs_position(initial*(1-fraction)+minimum_opening*.5*fraction,dofs_idx_local=finger_ids)
                self.step()
        else:
            self.finger_force_limits[arm_idx]=8.
            arm.set_dofs_force_range([-8.,-8.],[8.,8.],dofs_idx_local=finger_ids)
            steps=round(duration/self.dt)
            for i in range(steps):
                u=(i+1)/steps;s=u*u*(3-2*u)
                arm.control_dofs_position(current_opening*(1-s)+opening*.5*s,dofs_idx_local=finger_ids)
                self.step()
        if opening == 0 and minimum_opening == 0:
            # Maintain a bounded actuator closing force, as a real force-controlled pinch.
            # A zero-aperture position target alone produces almost no force on thin cloth.
            arm.set_dofs_force_range([-max(8.,force)]*2,[max(8.,force)]*2,dofs_idx_local=finger_ids)
            self.finger_force_limits[arm_idx]=max(8.,force)
            self.force_holds[arm_idx]=force
            arm.control_dofs_force(np.array([-force,-force]),dofs_idx_local=finger_ids)
            self.step(round(.3/self.dt))
        self.event('grip_end', arm=arm_idx,
                   finger_q=array(self.arms[arm_idx].get_qpos())[7:].tolist(),
                   finger_forces=array(self.arms[arm_idx].get_dofs_control_force())[7:].tolist())

    def aperture(self):
        bag,_ = self.vertices()
        front = bag[self.assets['panel_front_grid'][-1]]
        back = bag[self.assets['panel_back_grid'][-1]]
        mid = len(front)//2
        return {'front':front, 'back':back, 'center':(front[mid]+back[mid])/2,
                'gap':float(np.linalg.norm(front[mid]-back[mid])),
                'width':float(np.linalg.norm((front[-5]+back[-5]-front[4]-back[4])/2))}

    def run(self):
        phases=['initial','open','teddy','insert','align','place','drop','withdraw','second']
        start=phases.index(self.args.resume_phase if self.args.resume else 'initial')
        if start<=0:self.acquire_first_handle()
        if start<=1:self.open_first_handle()
        if self.args.stop_after=='open':return
        if start<=2:self.acquire_teddy()
        if self.args.stop_after=='lift':return
        if start<=3:self.insert_teddy()
        elif start==4:self.insert_teddy(already_reoriented=True)
        elif start==5:self.insert_teddy(already_aligned=True)
        elif start==6:self.release_teddy_and_wait()
        elif start==7:self.withdraw_from_measured_release()
        if self.args.stop_after in ('enlarge','turn','align','drop','release'):return
        self.acquire_second_handle()

    def acquire_first_handle(self):
        self.snapshot('00_initial')
        b,_ = self.vertices()
        pick=b[self.assets['grasp_front_center']].mean(0)
        grid=self.assets['handle_front_grid'];row=18
        xx=b[grid[row+1]].mean(0)-b[grid[row-1]].mean(0)
        zz=b[grid[row,0]]-b[grid[row,-1]];zz/=np.linalg.norm(zz)
        xx-=zz*np.dot(xx,zz);xx/=np.linalg.norm(xx);yy=np.cross(zz,xx)
        qcloth=DOWN.copy()
        self.move(0,pick,.5,'approach_first_handle',qcloth)
        b,_=self.vertices()
        pick=b[self.assets['grasp_front_center']].mean(0)+[0,0,-.002]
        self.move(0,pick,.35,'refine_first_handle_contact',qcloth)
        self.grip(0,0,.5,'pinch_first_handle',force=self.args.handle_force)
        b,_=self.vertices(); before=b[self.assets['grasp_front_center']].mean(0)
        self.move(0,before+[0,0,.075],2.0,'test_first_handle_lift',qcloth)
        b,_=self.vertices(); after=b[self.assets['grasp_front_center']].mean(0)
        self.event('first_handle_lift_test', displacement=(after-before).tolist())
        self.snapshot('01_first_handle_test')
        if after[2]-before[2]<.035:
            raise RuntimeError('First handle did not follow a contact-only 75 mm lift')
    def open_first_handle(self):
        qcloth=(Rotation.from_euler("x",self.args.handle_roll,degrees=True)*rotation(self.tcp(0)[1])).as_quat()[[3,0,1,2]]
        current,_=self.tcp(0)
        self.move(0,current,2.,"roll_supported_first_handle",qcloth)
        self.snapshot("01b_rolled_handle")
        self.move(0,[-.13,self.args.open_y,1.18],4.0,'open_bag',qcloth)
        self.step(40)
        mouth=self.aperture()
        self.event('mouth_opening', center=mouth['center'].tolist(),gap=mouth['gap'],width=mouth['width'])
        self.snapshot('02_open_bag')
        if mouth['gap']<.085 or mouth['width']<.18:
            raise RuntimeError('Measured mouth is too small for teddy; insertion withheld')
    def acquire_teddy(self):
        _,bear=self.vertices()
        # Pick the neck below its curved upper surface with bounded contact force.
        pick=np.array([np.mean(bear[:,0]),np.mean(bear[:,1])+self.args.teddy_grasp_y,np.min(bear[:,2])+self.args.teddy_grasp_z])
        qpick=Rotation.from_euler('xyz',[180,0,self.args.teddy_grasp_yaw],degrees=True).as_quat()[[3,0,1,2]]
        self.move(1,pick+[0,0,.12],2.0,'approach_teddy',qpick)
        self.move(1,pick,self.args.teddy_lower_duration,'lower_to_teddy',qpick)
        self.grip(1,0,1.0,'pinch_teddy',force=self.args.teddy_grasp_force,minimum_opening=self.args.teddy_min_aperture)
        self.snapshot('03a_teddy_pinched')
        _,b0=self.vertices()
        self.move(1,pick+[0,0,.16],self.args.teddy_lift_duration,'lift_teddy',qpick)
        _,b1=self.vertices()
        self.snapshot('03_teddy_lift')
        if b1.mean(0)[2]-b0.mean(0)[2]<.08:
            raise RuntimeError('Teddy did not lift under frictional contact')
    def insert_teddy(self,already_aligned=False,already_reoriented=False):
        from manipulation_geometry import plan_observed_head_entry, choose_observed_entry, matrix_wxyz
        from verify_trajectory import jsonable
        def require_teddy_contact():
            _,bear=self.vertices();tcp,_=self.tcp(1)
            distance=float(np.linalg.norm(bear-tcp,axis=1).min())
            self.event('teddy_contact_proximity',minimum_surface_distance_m=distance)
            if distance>.06:
                raise RuntimeError('Teddy lost gripper contact during transport; insertion withheld')
        # Preserve the existing compressive load while increasing its bound.
        # Ramping a position target from the current jaw position would unload
        # an already-held object at the beginning of the ramp.
        self.stage='secure_teddy_before_turn'
        arm=self.arms[1];finger_ids=np.arange(7,9)
        initial_force=max(.1,float(np.max(np.abs(array(arm.get_dofs_control_force())[7:9]))))
        self.force_holds[1]=None
        self.finger_force_limits[1]=max(8.,self.args.carry_force)
        arm.control_dofs_position(np.repeat(self.args.carry_min_aperture*.5,2),dofs_idx_local=finger_ids)
        n=max(1,round(.8/self.dt))
        for i in range(n):
            bound=initial_force+(self.args.carry_force-initial_force)*(i+1)/n
            arm.set_dofs_force_range([-bound]*2,[8.]*2,dofs_idx_local=finger_ids)
            self.step()
        require_teddy_contact()
        self.transport_aperture=float(array(arm.get_qpos())[7:9].sum())
        self.grip_loss_steps=0
        self.snapshot('03c_secured_teddy')
        if self.args.enlarge_before_insert:
            _,held_quat=self.tcp(0)
            self.move(0,self.args.enlarge_target,self.args.enlarge_duration,'enlarge_mouth_before_insert',held_quat)
            self.step(round(.5/self.dt))
            mouth=self.aperture()
            self.event('enlarged_mouth',center=mouth['center'].tolist(),gap=mouth['gap'],width=mouth['width'])
            self.snapshot('03b_enlarged_mouth')
            if self.args.stop_after=='enlarge':return
        if self.args.unwind_before_insert:
            # CPU-screened continuous wrist branch change from the saved DOWN
            # grasp. Robot joints remain dynamically actuated throughout.
            _,unwind_start=self.tcp(1)
            unwind_tcp=np.array([.275,-.222,1.071])
            self.move(1,unwind_tcp,2.,'lift_for_wrist_unwind',unwind_start)
            for angle in np.arange(-10.,-360.1,-10.):
                q=(Rotation.from_euler('z',angle,degrees=True)*rotation(unwind_start)).as_quat()[[3,0,1,2]]
                # The last three increments redistribute substantial joint
                # motion despite their small Cartesian angular increment.
                self.move(1,unwind_tcp,.6 if angle <= -330. else .2,'unwind_wrist',q)
                require_teddy_contact()
            self.snapshot('03c_wrist_unwound')
        chosen_orientation=None
        def plan_entry():
            nonlocal chosen_orientation
            bag,bear=self.vertices()
            hand=self.arms[1].get_link('hand')
            inputs=(bag,self.env['bear_initial'],self.raw_vertices(self.bear),
                array(hand.get_pos()),array(hand.get_quat()),np.array([.275,-.255,.774]),
                )
            kwargs=dict(current_bear_surface=bear,bear_faces=self.bear_faces,
                finger_q=float(array(self.arms[1].get_qpos())[7:9].mean()),entry_plane_offset=self.args.entry_plane_offset)
            if self.args.insertion_orientation=='auto' and chosen_orientation is None:
                choices=choose_observed_entry(*inputs,**kwargs)
                (self.out/'orientation_comparison.json').write_text(json.dumps(jsonable(choices),indent=2))
                selected=choices['selected_plan']
                if selected is None:raise RuntimeError('No collision-screened orientation for the held teddy')
                chosen_orientation=selected['orientation']
                return selected
            return plan_observed_head_entry(*inputs,**kwargs,
                orientation=chosen_orientation or self.args.insertion_orientation)
        plan=plan_entry()
        if not already_aligned:
            wp=plan['path'][0]
            if not already_reoriented:
                lifted_tcp,_=self.tcp(1)
                turn_target=lifted_tcp if self.args.unwind_before_insert else lifted_tcp+[0,0,.14]
                self.move(1,turn_target,self.args.turn_duration,'reorient_teddy_above_table',wp['hand_quat_wxyz'])
                self.step(round(.3/self.dt))
                require_teddy_contact()
                self.snapshot('03d_reoriented_teddy')
                if self.args.stop_after=='turn':return
                plan=plan_entry();wp=plan['path'][0]
            target=wp['hand_position_world']+matrix_wxyz(wp['hand_quat_wxyz'])@TCP
            if self.args.alignment_route_y is not None:
                # Travel around the free side of the bag before entering along
                # its normal. A straight line to a clear endpoint may cross cloth.
                current,_=self.tcp(1)
                route_z=max(float(current[2]),float(target[2]),self.args.alignment_route_z)
                route_x=current[0] if self.args.alignment_route_x is None else self.args.alignment_route_x
                via=[np.array([current[0],current[1],route_z]),
                     np.array([route_x,current[1],route_z]),
                     np.array([route_x,self.args.alignment_route_y,route_z]),
                     np.array([target[0],self.args.alignment_route_y,route_z])]
                for index,point in enumerate(via):
                    actual,_=self.tcp(1)
                    duration=max(.5,float(np.linalg.norm(point-actual))/self.args.route_speed)
                    self.move(1,point,duration,f'align_outer_route_{index}',wp['hand_quat_wxyz'])
                    require_teddy_contact()
            self.move(1,target,self.args.alignment_duration,'align_teddy_with_mouth',wp['hand_quat_wxyz'])
            self.step(round(.3/self.dt))
            require_teddy_contact()
            plan=plan_entry()
        (self.out/'insertion_plan.json').write_text(json.dumps(jsonable(plan),indent=2))
        self.event('insertion_geometry',available=bool(plan['geometric_candidate_available']),
                   depth=plan['last_clear_sample_depth_m'],rms_fit=plan['kabsch']['rms_deformation_residual_m'])
        self.snapshot('04_aligned')
        if self.args.stop_after=='align':return
        if not plan['geometric_candidate_available']:
            raise RuntimeError('No clear geometric entry for the held teddy and gripper')
        for wp in plan['path'][1:]:
            target=wp['hand_position_world']+matrix_wxyz(wp['hand_quat_wxyz'])@TCP
            self.move(1,target,self.args.insertion_duration,'insert_teddy_'+wp['name'],wp['hand_quat_wxyz'])
        self.snapshot('04b_inside_before_release')
        self.release_teddy_and_wait()
        if self.args.stop_after=='drop':return
        wp=plan['post_release_retreat']
        target=wp['hand_position_world']+matrix_wxyz(wp['hand_quat_wxyz'])@TCP
        self.move(1,target,2.,'withdraw_after_release',wp['hand_quat_wxyz'])
        self.step(round(self.args.release_settle/self.dt))
        self.snapshot('05_teddy_released')
        self.check_teddy_containment('teddy_containment_after_release')

    def release_teddy_and_wait(self):
        self.transport_aperture=None
        self.grip(1,self.args.release_opening,self.args.release_duration,'release_teddy')
        if self.args.release_wait>0:
            self.stage='wait_after_opening_teddy_grip'
            self.step(round(self.args.release_wait/self.dt))
            self.snapshot('04c_opened_and_settled')
        self.check_teddy_containment('teddy_containment_after_drop')

    def withdraw_from_measured_release(self):
        if self.args.withdraw_target is None:
            raise RuntimeError('Measured-release continuation requires an explicitly screened withdrawal target')
        _,held_quat=self.tcp(1)
        self.transport_aperture=None
        self.move(1,self.args.withdraw_target,self.args.withdraw_duration,
                  'withdraw_after_measured_drop',held_quat)
        self.step(round(self.args.release_settle/self.dt))
        self.snapshot('05_teddy_released')
        self.check_teddy_containment('teddy_containment_after_release')

    def check_teddy_containment(self,event_name):
        from verify_trajectory import mouth_geometry, winding_inside
        bag,bear=self.vertices()
        front=self.assets['panel_front_grid'][-1];back=self.assets['panel_back_grid'][-1]
        rim=np.r_[front,back[-2:0:-1]];mouth=mouth_geometry(bag[rim])
        if mouth['cap'] is None:raise RuntimeError('Bag mouth cannot be capped for containment check')
        cavity=np.concatenate((self.bag_faces[self.assets['body_face_indices']],rim[mouth['cap']]))
        inside,_=winding_inside(bear,bag,cavity)
        centroids=bear[self.bear_faces].mean(axis=1)
        center_inside,_=winding_inside(centroids,bag,cavity)
        self.event(event_name,surface_vertex_fraction=float(inside.mean()),
                   surface_triangle_centroid_fraction=float(center_inside.mean()))
        if not (inside.all() and center_inside.all()):
            raise RuntimeError('Teddy surface vertices and face centers are not all inside the bag')
    def acquire_second_handle(self):
        from verify_trajectory import jsonable
        from manipulation_geometry import second_handle_candidates, matrix_wxyz
        b,_=self.vertices()
        if self.args.second_handle_plan:
            screened=json.loads(Path(self.args.second_handle_plan).read_text())
            candidate=screened['selected_candidate']
            if candidate is None:raise RuntimeError('External second-handle screen has no feasible candidate')
            indices=np.asarray(candidate['material_indices'],dtype=int)
            if not np.isin(indices,self.assets['handle_back_grid']).all():
                raise RuntimeError('Second-handle candidate must belong to the free handle')
            if np.linalg.norm(b[indices].mean(0)-candidate['pinch_center_world'])>.003:
                raise RuntimeError('Second-handle screen is stale: material patch moved over 3 mm')
            candidates=dict(candidates=[candidate],external_screen=screened,
                            source_plan=str(Path(self.args.second_handle_plan).resolve()))
        else:
            candidates=second_handle_candidates(b,open_q=.04)
        (self.out/'second_handle_plan.json').write_text(json.dumps(jsonable(candidates),indent=2))
        feasible=[]
        for candidate in candidates['candidates']:
            if self.args.second_handle_plan and candidate.get('route_waypoints'):
                # A screened route may deliberately change the elbow branch before
                # reaching the grasp; solving its endpoint from the old pose is invalid.
                feasible.append((candidate['score'],candidate))
                continue
            q=candidate['hand_quat_wxyz'];target=candidate['pinch_center_world']
            sol,err=self.arms[1].inverse_kinematics(link=self.arms[1].get_link('hand'),
                pos=target,quat=q,local_point=TCP,init_qpos=self.last_ik[1],max_samples=3,
                max_solver_iters=80,damping=.01,return_error=True)
            err=array(err)
            if np.linalg.norm(err[:3])<.004 and np.linalg.norm(err[3:])<.05:
                score=candidate['score']+.02*np.linalg.norm(array(sol)[:7]-self.last_ik[1][:7])
                feasible.append((score,candidate))
        if not feasible:raise RuntimeError('No collision-screened reachable second-handle grasp')
        candidate=min(feasible,key=lambda x:x[0])[1]
        self.second_handle_indices=np.array(candidate['material_indices'])
        self.event('second_handle_candidate',**jsonable(candidate))
        second=np.array(candidate['pinch_center_world']);q=candidate['hand_quat_wxyz']
        pre=np.array(candidate['pregrasp_hand_position_world'])+matrix_wxyz(q)@TCP
        for index,wp in enumerate(candidate.get('route_waypoints',[])):
            if 'joint_positions' in wp:
                self.move_joints(1,wp['joint_positions'],wp['duration_s'],f'second_handle_joint_route_{index}')
            else:
                self.move(1,wp['tcp_world'],wp['duration_s'],f'second_handle_outer_route_{index}',wp['hand_quat_wxyz'])
        self.move(1,pre+[0,0,.10],2.,'prepare_second_handle',q)
        self.move(1,pre,1.5,'approach_second_handle',q)
        self.snapshot('05a_second_handle_pregrasp')
        b,_=self.vertices();second=b[self.second_handle_indices].mean(0)
        self.move(1,second,1.0,'lower_to_second_handle',q)
        self.grip(1,0,.7,'pinch_second_handle',force=self.args.second_handle_force)
        self.snapshot('05b_second_handle_pinched')
        b,_=self.vertices();h0=b[self.second_handle_indices].mean(0)
        self.move(1,second+[0,0,.025],1.,'verify_second_handle',q)
        b,_=self.vertices();h1=b[self.second_handle_indices].mean(0)
        self.event('second_handle_lift_test',displacement=(h1-h0).tolist())
        self.stage='final_hold';self.step(round(1./self.dt));self.snapshot('06_final')
        b,_=self.vertices();left_tcp,_=self.tcp(0);right_tcp,_=self.tcp(1)
        left_error=np.linalg.norm(b[self.assets['grasp_front_center']].mean(0)-left_tcp)
        right_error=np.linalg.norm(b[self.second_handle_indices].mean(0)-right_tcp)
        self.event('final_handle_retention',first_distance_m=float(left_error),second_distance_m=float(right_error))
        if h1[2]-h0[2]<.015 or max(left_error,right_error)>.02:
            raise RuntimeError('Both final handle grasps were not retained')
        self.check_teddy_containment('teddy_containment_final_hold')

    def finish(self, error=None):
        self.checkpoint("final_state")
        if self.records[-1]['time'] < self.step_id*self.dt:
            self.sample(render=True)
        self.writer.close()
        keys=set.intersection(*[set(r) for r in self.records])
        data={k:np.stack([r[k] for r in self.records]) for k in keys}
        data.update(bag_faces=self.bag_faces,bear_faces=self.bear_faces,bag_rest=self.bag_rest,table_z=.74,
                    bear_tetrahedra=self.env['bear_tetrahedra'],bear_initial=self.env['bear_initial'],
                    second_handle_indices=getattr(self,'second_handle_indices',np.array([],int)),
                    first_handle_indices=self.assets['grasp_front_center'],
                    coupling_link_names=np.array([l.name for l in self.scene.sim._coupler._coupling_data.links]))
        np.savez_compressed(self.out/'trajectory.npz',**data)
        np.save(self.out/'all_step_teddy_minimum_J.npy',np.array(self.volume_trace))
        result=dict(status='controller_finished_pending_physics_verification' if error is None else 'stopped',
                    requested_stop_after=self.args.stop_after,resumed_from=self.args.resume,
                    full_task_verified=False,
                    error=error,minimum_teddy_J_all_steps=self.minimum_teddy_J,final_stage=self.stage,steps=self.step_id,simulation_seconds=self.step_id*self.dt,
                    wall_seconds=time.monotonic()-self.started,
                    no_object_teleportation=True,no_fixed_object_particles=True,contact_only_grasps=True)
        (self.out/'run_summary.json').write_text(json.dumps(result,indent=2))
        self.log.close()


def main():
    import genesis as gs
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=str(ROOT/'results/run01'))
    parser.add_argument('--stop-after',choices=['open','lift','enlarge','turn','align','drop','release','full'],default='full')
    parser.add_argument('--dt',type=float,default=.01)
    parser.add_argument('--coupling-strength',type=float,default=10.)
    parser.add_argument('--rotation-strength',type=float,default=30.)
    parser.add_argument('--open-y',type=float,default=.28)
    parser.add_argument('--deadline-utc',default='2026-11-29T21:36:38Z')
    parser.add_argument('--resume',default=None)
    parser.add_argument('--resume-phase',choices=['initial','open','teddy','insert','align','place','drop','withdraw','second'],default=None)
    parser.add_argument('--handle-force',type=float,default=15.)
    parser.add_argument('--second-handle-force',type=float,default=4.)
    parser.add_argument('--second-handle-plan',default=None)
    parser.add_argument('--teddy-grasp-y',type=float,default=.035)
    parser.add_argument('--teddy-grasp-z',type=float,default=.030)
    parser.add_argument('--teddy-grasp-yaw',type=float,default=90.)
    parser.add_argument('--teddy-grasp-force',type=float,default=1.2)
    parser.add_argument('--teddy-min-aperture',type=float,default=.055)
    parser.add_argument('--teddy-lift-duration',type=float,default=4.)
    parser.add_argument('--teddy-lower-duration',type=float,default=1.5)
    parser.add_argument('--enlarge-before-insert',action='store_true')
    parser.add_argument('--enlarge-target',nargs=3,type=float,default=[-.16,.21,1.28])
    parser.add_argument('--enlarge-duration',type=float,default=3.)
    parser.add_argument('--insertion-orientation',choices=['feet_first','across_mouth','auto'],default='auto')
    parser.add_argument('--carry-force',type=float,default=3.)
    parser.add_argument('--carry-min-aperture',type=float,default=.030)
    parser.add_argument('--turn-duration',type=float,default=4.)
    parser.add_argument('--alignment-duration',type=float,default=3.)
    parser.add_argument('--alignment-route-y',type=float,default=None)
    parser.add_argument('--alignment-route-x',type=float,default=None)
    parser.add_argument('--alignment-route-z',type=float,default=1.10)
    parser.add_argument('--route-speed',type=float,default=.10)
    parser.add_argument('--insertion-duration',type=float,default=1.6)
    parser.add_argument('--entry-plane-offset',nargs=2,type=float,default=[0.,-.02])
    parser.add_argument('--release-settle',type=float,default=1.)
    parser.add_argument('--release-wait',type=float,default=0.)
    parser.add_argument('--release-opening',type=float,default=.079)
    parser.add_argument('--release-duration',type=float,default=1.2)
    parser.add_argument('--withdraw-target',nargs=3,type=float,default=None)
    parser.add_argument('--withdraw-duration',type=float,default=2.)
    parser.add_argument('--unwind-before-insert',action='store_true')
    parser.add_argument('--handle-roll',type=float,default=60.)
    parser.add_argument('--accurate-ipc',action='store_true')
    parser.add_argument('--d-hat',type=float,default=.0003)
    parser.add_argument('--teddy-E',type=float,default=3e4)
    parser.add_argument('--record-every',type=int,default=4)
    cli=parser.parse_args()
    if cli.resume and cli.resume_phase is None:parser.error("--resume requires an explicit --resume-phase")
    import sys
    physics_source=ROOT
    if cli.resume:
        for parent in Path(cli.resume).resolve().parents:
            if (parent/'source'/'ipc_probe.py').is_file():
                physics_source=parent/'source';break
        sys.path.insert(0,str(physics_source))
    from ipc_probe import build_scene, make_args
    import ipc_materials, ipc_rigid_contacts, ipc_exact_reaction
    if cli.resume:sys.path.remove(str(physics_source))
    if cli.resume:
        saved=json.loads((Path(cli.resume)/'controller_state.json').read_text())
        scene_keys=['dt','d_hat','coupling_strength','rotation_strength','teddy_E','assets','width','height','accurate_ipc']
        merged=dict(saved['args'])
        for key,value in vars(cli).items():
            if key not in scene_keys:merged[key]=value
        args=make_args(**merged)
    else:
        args=make_args(**vars(cli))
    import shutil
    snapshot=Path(args.output)/'source';snapshot.mkdir(parents=True,exist_ok=True)
    for name in ['controller.py','ipc_probe.py','ipc_materials.py','ipc_rigid_contacts.py','ipc_exact_reaction.py','manipulation_geometry.py','verify_trajectory.py','checkpoint_state.py','resume_check.py','audit_mechanics.py','audit_grasps.py']:
        origin=physics_source/name if name in ['ipc_probe.py','ipc_materials.py','ipc_rigid_contacts.py','ipc_exact_reaction.py'] else ROOT/name
        shutil.copy2(origin,snapshot/name)
    (Path(args.output)/'physics_source_used.txt').write_text(str(physics_source))
    gs.init(backend=gs.gpu,precision='32',logging_level='warning')
    env=build_scene(args)
    experiment=Experiment(env,args)
    error=None
    try:
        if args.resume:
            from checkpoint_state import restore_checkpoint
            state=restore_checkpoint(env['scene'],args.resume)
            experiment.step_id=state['step_id'];experiment.stage='resumed_'+state['stage']
            experiment.last_ik=[np.array(v) for v in state['last_ik']]
            experiment.position_bias=[np.array(v) for v in state['position_bias']]
            experiment.force_holds=state['force_holds']
            experiment.finger_force_limits=state.get('finger_force_limits',[max(8.,f or 0) for f in experiment.force_holds])
            experiment.motion_progress=state.get('motion_progress')
            experiment.minimum_teddy_J=state.get('minimum_teddy_J',1.)
            if state.get('second_handle_indices') is not None:experiment.second_handle_indices=np.array(state['second_handle_indices'])
            if 'numpy_rng_state' in state:
                v=state['numpy_rng_state'];np.random.set_state((v[0],np.array(v[1],dtype=np.uint32),v[2],v[3],v[4]))
            if 'python_rng_state' in state:
                v=state['python_rng_state'];random.setstate((v[0],tuple(v[1]),v[2]))
            if 'torch_rng_state' in state:torch.set_rng_state(torch.tensor(state['torch_rng_state'],dtype=torch.uint8))
            if 'torch_cuda_rng_state_all' in state:torch.cuda.set_rng_state_all([torch.tensor(v,dtype=torch.uint8) for v in state['torch_cuda_rng_state_all']])
            experiment.records=[];experiment.sample(render=True)
            experiment.snapshot('00_resumed')
            experiment.event('resumed',checkpoint=args.resume,next_phase=args.resume_phase)
        experiment.run()
    except (Exception, KeyboardInterrupt) as exc:
        import traceback
        traceback.print_exc()
        error=str(exc) or type(exc).__name__
        experiment.event('stopped',reason=error)
        try: experiment.snapshot('stopped')
        except Exception: pass
    finally:
        experiment.finish(error)
    if error: raise SystemExit(2)


if __name__=='__main__':
    main()

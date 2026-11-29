"""Offline Panda IK/table screen of the first-handle roll and opening.

No simulator dynamics, GPU imports, object movement, or controller modification.
Results do not certify frictional retention or cloth response.
"""
from pathlib import Path
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from audit_grasps import collision_vertices

ROOT=Path(__file__).resolve().parent

def screen(source=ROOT/'results/run10/trajectory.npz'):
    recorded=np.load(source);i=int(np.argmin(abs(recorded['time']-3.64)))
    model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/panda_tactile.xml'))
    state=mujoco.MjData(model)
    hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'hand')
    limits=model.jnt_range[:7]
    base=np.array([-.60,-.28,.75]);Rb=Rotation.from_euler('z',55,degrees=True)
    seed=recorded['qpos'][i,0,:7].copy()
    h=recorded['hand_pose'][i,0];startR=Rotation.from_quat(h[3:][[1,2,3,0]])
    start=h[:3]+startR.apply([0,0,.1029])
    geoms={g:collision_vertices(model,g) for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]}
    geoms={g:v for g,v in geoms.items() if v is not None}
    output={'method':'Offline continuous-seed IK at 5 degree roll increments and 10 mm translation increments; supplied collision vertices tested against tabletop. This is a sampled kinematic screen, not a dynamics or inter-arm collision certificate.','source':str(source),'source_time':float(recorded['time'][i]),'paths':[]}
    for endpoint,roll_deg,extra_lift in [(np.array([-.16,.17,1.20]),60.,0.),(np.array([-.13,.28,1.18]),60.,0.),(np.array([-.13,.28,1.18]),90.,.045)]:
        q=seed.copy();rows=[]
        roll_center=start+[0,0,extra_lift]
        waypoints=[('extra_lift',start+[0,0,d],startR) for d in np.linspace(0,extra_lift,6)] if extra_lift else []
        waypoints += [('roll',roll_center,Rotation.from_euler('x',angle,degrees=True)*startR) for angle in np.arange(0,roll_deg+.001,5)]
        finalR=Rotation.from_euler('x',roll_deg,degrees=True)*startR
        n=int(np.ceil(np.linalg.norm(endpoint-roll_center)/.01))
        waypoints += [('open',roll_center+(endpoint-roll_center)*alpha,finalR) for alpha in np.linspace(0,1,n+1)[1:]]
        for phase,pinch,R in waypoints:
            target=Rb.inv().apply(pinch-R.apply([0,0,.1029])-base);targetR=Rb.inv()*R
            def residual(x):
                state.qpos[:7]=x;state.qpos[7:]=recorded['qpos'][i,0,7:];mujoco.mj_kinematics(model,state)
                actualR=Rotation.from_matrix(state.xmat[hand].reshape(3,3))
                return np.r_[state.xpos[hand]-target,.2*(targetR.inv()*actualR).as_rotvec()]
            result=least_squares(residual,q,bounds=(limits[:,0]+1e-6,limits[:,1]-1e-6),max_nfev=300,xtol=1e-10,ftol=1e-10,gtol=1e-10)
            q=result.x;error=residual(q);mujoco.mj_forward(model,state);clearance=1.;worst=-1
            for g,v in geoms.items():
                world=Rb.apply(v@state.geom_xmat[g].reshape(3,3).T+state.geom_xpos[g])+base
                over=(abs(world[:,0])<=.85)&(abs(world[:,1])<=.6)
                if over.any():
                    gap=float(world[over,2].min()-.74)
                    if gap<clearance:clearance=gap;worst=g
            # MuJoCo applies the supplied robot's collision exclusions. Its
            # contacts provide a useful self-collision warning, not a CCD test.
            selfcontacts=[{'geom1':int(c.geom1),'geom2':int(c.geom2),'distance_m':float(c.dist)} for c in state.contact if c.dist<-.0005]
            rows.append(dict(phase=phase,pinch=pinch.tolist(),hand_quat_wxyz=R.as_quat()[[3,0,1,2]].tolist(),qpos=q.tolist(),position_error_m=float(np.linalg.norm(error[:3])),orientation_error_deg=float(np.linalg.norm(error[3:])/.2*180/np.pi),minimum_joint_margin_rad=float(np.minimum(q-limits[:,0],limits[:,1]-q).min()),table_clearance_m=clearance,worst_table_geom=worst,self_penetration_contacts=selfcontacts))
        output['paths'].append(dict(endpoint=endpoint.tolist(),roll_degrees=roll_deg,extra_initial_lift_m=extra_lift,maximum_ik_position_error_m=max(r['position_error_m'] for r in rows),maximum_ik_orientation_error_deg=max(r['orientation_error_deg'] for r in rows),minimum_table_clearance_m=min(r['table_clearance_m'] for r in rows),minimum_joint_margin_rad=min(r['minimum_joint_margin_rad'] for r in rows),frames_with_self_penetration=sum(bool(r['self_penetration_contacts']) for r in rows),samples=rows))
        print(json.dumps({k:v for k,v in output['paths'][-1].items() if k!='samples'}),flush=True)
    return output

if __name__=='__main__':
    result=screen();path=ROOT/'results/first_handle_cpu_screen.json';path.write_text(json.dumps(result,indent=2))
    print(json.dumps([{k:v for k,v in p.items() if k!='samples'} for p in result['paths']],indent=2))

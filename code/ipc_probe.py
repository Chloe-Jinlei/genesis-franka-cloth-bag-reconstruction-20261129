"""Independent Genesis IPC feasibility scene; all numerical values are hypotheses.

Run using the Genesis environment: python ipc_probe.py --steps 20
Uses real shell/solid deformation and frictional two-way finger contact. No object
attachments, prescribed deformable trajectories, or grasp shortcuts are applied.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
import genesis as gs
from ipc_materials import CanvasHypothesis, canvas_material, install_canvas_constitution

HERE = Path(__file__).resolve().parent


def solve_initial_ik(xml, base, yaw_deg, hand_target, hand_quat=(0, 1, 0, 0)):
    """Offline kinematics establishes t=0 before the IPC world is initialized."""
    import mujoco
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    base_rot = Rotation.from_euler("z", yaw_deg, degrees=True)
    target = base_rot.inv().apply(np.asarray(hand_target) - np.asarray(base))
    target_rot = base_rot.inv() * Rotation.from_quat(np.asarray(hand_quat)[[1, 2, 3, 0]])
    limits = model.jnt_range[:7]
    seed = np.array([0, -.4, 0, -1.8, 0, 1.6, -.78], dtype=float)

    def residual(q):
        data.qpos[:7] = q
        data.qpos[7:9] = .04
        mujoco.mj_forward(model, data)
        actual_rot = Rotation.from_matrix(data.xmat[hand].reshape(3, 3))
        return np.r_[data.xpos[hand] - target,
                     .20 * (target_rot.inv() * actual_rot).as_rotvec()]

    result = least_squares(residual, seed, bounds=(limits[:, 0] + 1e-5,
                                                 limits[:, 1] - 1e-5),
                           max_nfev=1000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    error = residual(result.x)
    if np.linalg.norm(error[:3]) > .01:
        raise RuntimeError(f"Initial IK miss: {np.linalg.norm(error[:3]):.4f} m")
    return np.r_[result.x, .04, .04], error.tolist()


def build_scene(args=None):
    """Return a scene dictionary; caller initializes Genesis once before this call."""
    args = args or argparse.Namespace()
    assets = Path(getattr(args, "assets", HERE / "assets"))
    dt = getattr(args, "dt", .01)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1),
        coupler_options=gs.options.IPCCouplerOptions(
            contact_d_hat=getattr(args, "d_hat", .0003),
            contact_friction_enable=True,
            contact_eps_velocity=.0002,
            two_way_coupling=True,
            constraint_strength_translation=getattr(args, 'coupling_strength', 10.),
            constraint_strength_rotation=getattr(args, 'rotation_strength', 30.),
            enable_rigid_ground_contact=False,
            enable_rigid_rigid_contact=False,
            sanity_check_enable=True,
            newton_tolerance=.001 if getattr(args,'accurate_ipc',False) else None,
            newton_semi_implicit_enable=False if getattr(args,'accurate_ipc',False) else None,
            n_linesearch_iterations=32 if getattr(args,'accurate_ipc',False) else None,
            linear_system_tolerance=1e-4 if getattr(args,'accurate_ipc',False) else None,
        ),
        vis_options=gs.options.VisOptions(
            show_world_frame=False, ambient_light=(.45, .45, .45),
            background_color=(.03, .06, .08),
        ),
        renderer=gs.renderers.Rasterizer(),
        show_viewer=False,
    )
    # Static table is also an IPC collider; other rigid-rigid contacts remain in Genesis.
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(needs_coup=False),
                     surface=gs.surfaces.Rough(color=(.19, .21, .23, 1)))
    scene.add_entity(gs.morphs.Box(pos=(0, 0, .7175), size=(1.7, 1.2, .045), fixed=True),
                     material=gs.materials.Rigid(coup_type="ipc_only", coup_friction=.55),
                     surface=gs.surfaces.Rough(color=(.43, .31, .22, 1)))
    for x in (-.72, .72):
        for y in (-.48, .48):
            scene.add_entity(gs.morphs.Box(pos=(x, y, .345), size=(.055, .055, .69), fixed=True),
                             material=gs.materials.Rigid(needs_coup=False),
                             surface=gs.surfaces.Rough(color=(.12, .15, .16, 1)))

    canvas_config=CanvasHypothesis()
    bag = scene.add_entity(
        gs.morphs.Mesh(file=str(assets / "flat_two_panel_bag_coarse.obj"),
                       pos=(-.13, .05, .742), scale=1., decimate=False),
        material=canvas_material(canvas_config),
        surface=gs.surfaces.Rough(color=(.76, .72, .57, 1)),
    )
    # Plush is represented as a compressible elastic solid; these are uncalibrated estimates.
    bear = scene.add_entity(
        gs.morphs.Mesh(file=str(assets / "bear_uniform_coarse_s663.obj"),
                       pos=(.275, -.255, .742), scale=1., decimate=False,
                       order=1, minratio=1.4, nobisect=True, quality=True),
        material=gs.materials.FEM.Elastic(E=getattr(args, "teddy_E", 3e4), nu=.3, rho=100.,
                                        model="stable_neohookean", friction_mu=.6),
        surface=gs.surfaces.Rough(),
    )
    xml = assets / "panda_tactile.xml"
    arms = {}
    setup = (
        ("left", (-.60, -.28, .75), 55., (-.171, .326, .925)),
        ("right", (.30, .24, .75), -125., (.08, .08, 1.42)),
    )
    initial_ik = {}
    for name, base, yaw, target in setup:
        q, error = solve_initial_ik(xml, base, yaw, target)
        arm = scene.add_entity(
            gs.morphs.MJCF(file=str(xml), pos=base, euler=(0, 0, yaw)),
            material=gs.materials.Rigid(coup_type="two_way_soft_constraint",
                                       coup_friction=.8),
        )
        arms[name] = arm
        initial_ik[name] = dict(q=q.tolist(), residual=error, hand_target=target)

    cameras = {}
    width = getattr(args, "width", 960)
    height = getattr(args, "height", 600)
    for name, pos, lookat, up, fov in (
        ("perspective", (2.2, -2.6, 2.1), (0, 0, .98), (0, 0, 1), 34),
        ("top", (0, 0, 3.0), (0, 0, .74), (0, 1, 0), 33),
        ("side", (-2.3, .1, 1.65), (0, 0, 1.0), (0, 0, 1), 36),
        ("back", (0, 2.6, 1.7), (0, 0, 1.02), (0, 0, 1), 34),
    ):
        cameras[name] = scene.add_camera(res=(width, height), pos=pos, lookat=lookat,
                                        up=up, fov=fov, GUI=False)
    # Genesis init_qpos is the neutral reference, not an initial joint displacement.
    # Its rigid solver builds before the coupler. Set actual initial qpos at that
    # boundary, so IPC and Genesis start with identical poses and no t=0 teleport.
    material_metadata=install_canvas_constitution(scene,canvas_config)
    original_coupler_build = scene.sim._coupler.build

    def build_coupler_at_initial_pose():
        for name, arm in arms.items():
            arm.set_qpos(np.asarray(initial_ik[name]["q"]), zero_velocity=True)
        original_coupler_build()

    scene.sim._coupler.build = build_coupler_at_initial_pose
    from ipc_rigid_contacts import install_rigid_contact_fix
    contact_fix_metadata=install_rigid_contact_fix(scene)
    material_metadata["rigid_contact_fix"]=contact_fix_metadata
    material_metadata["teddy"]={"E_Pa":getattr(args,"teddy_E",3e4),"nu":.3,"rho_kg_m3":100.,"model":"stable_neohookean","friction_mu":.6,"uncalibrated":True}
    from ipc_exact_reaction import install_exact_reaction
    material_metadata["exact_reaction"]=install_exact_reaction(scene)
    material_metadata['ipc_numerics']={
        'accurate_ipc':bool(getattr(args,'accurate_ipc',False)),
        'newton_velocity_tolerance':.001 if getattr(args,'accurate_ipc',False) else .05,
        'newton_semi_implicit':not bool(getattr(args,'accurate_ipc',False)),
        'contact_d_hat_m':getattr(args,'d_hat',.0003),'dt_s':dt,
        'inversion_checks':'every step in current controller'}
    scene.build()
    scene.sim._coupler.build = original_coupler_build
    for name, arm in arms.items():
        arm.set_dofs_kp([4500, 4500, 3500, 3500, 2000, 2000, 2000, 500, 500])
        arm.set_dofs_kv([450, 450, 350, 350, 200, 200, 200, 50, 50])
        arm.set_dofs_force_range([-87, -87, -87, -87, -12, -12, -12, -8, -8],
                                 [87, 87, 87, 87, 12, 12, 12, 8, 8])
        arm.control_dofs_position(np.asarray(initial_ik[name]["q"]))
    return dict(scene=scene, bag=bag, bear=bear, arms=[arms["left"], arms["right"]],
                material_metadata=material_metadata,
                arms_by_name=arms, cameras=cameras, initial_ik=initial_ik,
                initial_qpos=[np.asarray(initial_ik[name]["q"]) for name in ("left", "right")],
                bag_initial=bag.init_positions.detach().cpu().numpy().reshape(-1, 3).copy(),
                bag_triangles=np.asarray(bag.surface_triangles).copy(),
                bear_initial=bear.init_positions.detach().cpu().numpy().reshape(-1, 3).copy(),
                bear_triangles=np.asarray(bear.surface_triangles).copy(),
                bear_tetrahedra=np.asarray(bear.elems).copy())


def save_views(cameras, out, label):
    from PIL import Image
    for name, camera in cameras.items():
        rgb, *_ = camera.render(rgb=True)
        Image.fromarray(np.asarray(rgb).astype(np.uint8)).save(out / f"{label}_{name}.png")


def summarize(entity):
    state = entity.get_state()
    p = state.pos.detach().cpu().numpy().reshape(-1, 3)
    v = state.vel.detach().cpu().numpy().reshape(-1, 3)
    return dict(vertices=len(p), min=p.min(0).tolist(), max=p.max(0).tolist(),
                mean=p.mean(0).tolist(), max_speed=float(np.linalg.norm(v, axis=1).max()),
                finite=bool(np.isfinite(p).all() and np.isfinite(v).all()))


def make_args(**overrides):
    values = dict(steps=20, dt=.01, d_hat=.001, assets=HERE / "assets",
                  out=HERE / "ipc_probe", width=960, height=600, no_render=False)
    values.update(overrides)
    return argparse.Namespace(**values)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float, default=.01)
    parser.add_argument("--d-hat", type=float, default=.001)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--out", type=Path, default=HERE / "ipc_probe")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--no-render", action="store_true")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gs.init(backend=gs.gpu, precision="32", logging_level="info")
    started = time.perf_counter()
    world = build_scene(args)
    scene, bag, bear, cameras = (world[k] for k in ("scene", "bag", "bear", "cameras"))
    build_seconds = time.perf_counter() - started
    if not args.no_render:
        save_views(cameras, args.out, "initial")
    report = dict(build_seconds=build_seconds, dt=args.dt, steps=args.steps,
                  initial_ik=world["initial_ik"],
                  initial=dict(bag=summarize(bag), bear=summarize(bear)))
    step_times = []
    for i in range(args.steps):
        t = time.perf_counter()
        scene.step()
        step_times.append(time.perf_counter() - t)
        print(f"IPC step {i + 1}/{args.steps}: {step_times[-1]:.3f} s", flush=True)
    if not args.no_render:
        save_views(cameras, args.out, "final")
    report.update(step_seconds=step_times, final=dict(bag=summarize(bag), bear=summarize(bear)))
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Validate a saved Genesis/IPC checkpoint by real restoration and continuation.

Run only when the GPU is free:
  .venv/bin/python resume_check.py RESULTS/checkpoints/PHASE --steps 20

Uses the preserved source directory and saved build arguments. Restores actual
solver control buffers; updates force-hold grip commands by the original
controller rule. This validates a short hold continuation, not automatic
resumption of a Python call stack or completion of the manipulation sequence.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from checkpoint_state import restore_checkpoint


def array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def find_source(checkpoint, explicit=None):
    if explicit is not None:
        result = Path(explicit).resolve()
        if not (result / "ipc_probe.py").is_file():
            raise FileNotFoundError("--source-dir must contain the preserved ipc_probe.py")
        return result
    for ancestor in [checkpoint, *checkpoint.parents]:
        candidate = ancestor / "source"
        if (candidate / "ipc_probe.py").is_file():
            return candidate
    raise FileNotFoundError("No preserved source/ipc_probe.py found; provide --source-dir explicitly.")


def max_error(a, b, vectors=False):
    a, b = array(a), array(b)
    if a.shape != b.shape:
        raise ValueError(f"Restored shape differs: {a.shape} != {b.shape}")
    delta = a-b
    if not np.isfinite(delta).all():
        return float("inf")
    if vectors:
        return float(np.linalg.norm(delta, axis=-1).max()) if delta.size else 0.
    return float(np.abs(delta).max()) if delta.size else 0.


def native_transforms(coupler):
    """Query native GPU state afresh, not the restored cached coupling arrays."""
    data = coupler._coupling_data
    coupler._abd_state_feature.copy_to(coupler._abd_state_geom)
    raw = np.asarray(coupler._abd_state_geom.instances().find("transform").view())
    result = np.zeros_like(data.ipc_transforms, dtype=np.float64)
    for j, link in enumerate(data.links):
        for env, index in enumerate(data.abd_body_idx_by_link[link]):
            result[env, j] = raw[index]
    return result


def restore_errors(scene, payload, manifest):
    current = scene.get_state()
    errors = {}
    for solver, actual, saved in zip(scene.sim._solvers, current.solvers_state, payload["solver_states"]):
        fields = saved["fields"]
        if fields is None:
            continue
        name = type(solver).__name__
        for field in ("qpos", "dofs_vel", "links_pos", "_pos", "_vel"):
            if field in fields:
                errors[f"{name}.{field}.max_abs"] = max_error(getattr(actual, field), fields[field])
                if field in ("links_pos", "_pos"):
                    errors[f"{name}.{field}.max_point_distance_m"] = max_error(
                        getattr(actual, field), fields[field], vectors=True)
    fresh = native_transforms(scene.sim.coupler)
    saved = payload["coupling_arrays"]["ipc_transforms"]
    errors["native_IPC_origin_max_distance_m"] = max_error(fresh[..., :3, 3], saved[..., :3, 3], vectors=True)
    errors["native_IPC_affine_matrix_max_abs"] = max_error(fresh[..., :3, :3], saved[..., :3, :3])
    errors["simulator_step_max_abs"] = max_error(scene.sim._steps, payload["steps"])
    errors["simulator_substep_difference"] = abs(int(scene.sim._cur_substep_global)-int(payload["cur_substep_global"]))
    errors["native_frame_difference"] = abs(int(scene.sim.coupler._ipc_world.frame())-int(manifest["native_frame"]))
    return errors


def apply_saved_force_holds(arms, holds):
    """Identical bounded force-hold command to Experiment.step()."""
    for arm, force in zip(arms, holds):
        if force is None:
            continue
        vel = array(arm.get_dofs_velocity())[7:9]
        q = array(arm.get_qpos())[7:9]
        command = -float(force)-15.*vel
        command = np.where(q < .0001, np.maximum(command, 2000.*(.0001-q)-15.*vel), command)
        limit = max(8., float(force))
        arm.control_dofs_force(np.clip(command, -limit, limit), dofs_idx_local=np.arange(7, 9))


def snapshot(env):
    return {
        "bag": array(env["bag"].get_state().pos).reshape(-1, 3).copy(),
        "bear": array(env["bear"].get_state().pos).reshape(-1, 3).copy(),
        "qpos": np.stack([array(arm.get_qpos()) for arm in env["arms"]]),
        "qvel": np.stack([array(arm.get_dofs_velocity()) for arm in env["arms"]]),
        "actuator_forces": np.stack([array(arm.get_dofs_control_force()) for arm in env["arms"]]),
        "native_IPC_transforms": native_transforms(env["scene"].sim.coupler),
    }


def advance_hold(env, holds, count):
    records = [snapshot(env)]
    for _ in range(count):
        apply_saved_force_holds(env["arms"], holds)
        env["scene"].step()
        records.append(snapshot(env))
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def physical_diagnostics(records, env, dt):
    tets = env["bear_tetrahedra"]
    rest = env["bear_initial"][tets]
    rest_det = np.linalg.det(rest[:, 1:]-rest[:, :1])
    live = records["bear"][:, tets]
    ratio = np.linalg.det(live[:, :, 1:]-live[:, :, :1]) / rest_det
    speeds = {}
    for name in ("bag", "bear"):
        speed = np.linalg.norm(np.diff(records[name], axis=0)/dt, axis=-1)
        speeds[name] = float(speed.max()) if speed.size else 0.
    return {
        "all_saved_values_finite": bool(all(np.isfinite(v).all() for v in records.values())),
        "initial_minimum_tetra_volume_ratio": float(ratio[0].min()),
        "minimum_tetra_volume_ratio_during_hold": float(ratio.min()),
        "inverted_tetrahedron_count_max": int((ratio <= 0).sum(axis=1).max()),
        "finger_q_min_m": records["qpos"][..., 7:9].min(axis=(0, 1)).tolist(),
        "finger_q_max_m": records["qpos"][..., 7:9].max(axis=(0, 1)).tolist(),
        "max_vertex_finite_difference_speed_m_s": speeds,
        "maximum_abs_actuator_effort_per_arm_dof": np.abs(records["actuator_forces"]).max(axis=0).tolist(),
        "note": "A checkpoint may already contain a failed grasp. Successful restoration does not certify manipulation success.",
    }


def _safe_json(value):
    if isinstance(value, dict): return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_safe_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value): return None
    if isinstance(value, np.generic): return value.item()
    return value


def run(cli):
    checkpoint = Path(cli.checkpoint).resolve()
    output = Path(cli.output).resolve() if cli.output else checkpoint.with_name(checkpoint.name + "_resume_check")
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "starting", "checkpoint": str(checkpoint), "output": str(output),
              "started_utc": datetime.now(timezone.utc).isoformat(), "requested_hold_steps": cli.steps,
              "claim_scope": "Saved state continuity, actual GPU continuation, and optional repeated restoration. Does not resume the manipulation program counter."}
    started = time.monotonic()
    env = None
    try:
        metadata = json.loads((checkpoint / "controller_state.json").read_text())
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        if "args" not in metadata or "force_holds" not in metadata:
            raise ValueError("Checkpoint controller_state must contain args and force_holds; refusing to guess commands.")
        holds = metadata["force_holds"]
        if not isinstance(holds, list) or len(holds) != 2:
            raise ValueError("force_holds must contain exactly two numbers or nulls.")
        source = find_source(checkpoint, cli.source_dir)
        report["preserved_source_directory"] = str(source)
        sys.path.insert(0, str(source))
        from ipc_probe import build_scene, make_args, save_views
        import genesis as gs
        args = make_args(**metadata["args"])
        gs.init(backend=gs.gpu, precision="32", logging_level="warning")
        env = build_scene(args)
        scene = env["scene"]
        restore_checkpoint(scene, checkpoint)
        report["structural_verification"] = scene._checkpoint_restore_validation
        payload = torch.load(checkpoint / "genesis_state.pt", map_location="cpu", weights_only=False)
        errors = restore_errors(scene, payload, manifest)
        report["restoration_errors"] = errors
        report["restoration_tolerance"] = cli.restore_tolerance
        report["restoration_status"] = "pass" if max(errors.values()) <= cli.restore_tolerance else "fail"
        if report["restoration_status"] != "pass":
            raise RuntimeError("Restored geometry/clock/native state differs from checkpoint beyond tolerance.")
        if not cli.no_render:
            save_views(env["cameras"], output, "restored")
        native_start = int(scene.sim.coupler._ipc_world.frame())
        sim_start = int(scene.sim._cur_substep_global)
        first = advance_hold(env, holds, cli.steps)
        np.savez_compressed(output / "resume_hold_first.npz", **first)
        expected = cli.steps * scene.sim._substeps
        report["native_frames_advanced"] = int(scene.sim.coupler._ipc_world.frame())-native_start
        report["genesis_substeps_advanced"] = int(scene.sim._cur_substep_global)-sim_start
        report["physical_diagnostics"] = physical_diagnostics(first, env, args.dt)
        report["advancement_status"] = "pass" if (
            report["native_frames_advanced"] == expected and report["genesis_substeps_advanced"] == expected
            and report["physical_diagnostics"]["all_saved_values_finite"]) else "fail"
        if not cli.no_render:
            save_views(env["cameras"], output, "continued")
        if not cli.no_repeat:
            restore_checkpoint(scene, checkpoint)
            second_errors = restore_errors(scene, payload, manifest)
            second = advance_hold(env, holds, cli.steps)
            np.savez_compressed(output / "resume_hold_repeat.npz", **second)
            comparison = {key: max_error(first[key], second[key], vectors=key in ("bag", "bear"))
                          for key in ("bag", "bear", "qpos", "qvel", "actuator_forces")}
            report["second_restoration_errors"] = second_errors
            report["repeat_continuation_max_errors"] = comparison
            report["repeat_geometry_tolerance_m"] = cli.repeat_tolerance
            report["repeatability_status"] = "pass" if (
                max(second_errors.values()) <= cli.restore_tolerance
                and max(comparison[k] for k in ("bag", "bear", "qpos")) <= cli.repeat_tolerance) else "fail"
        else:
            report["repeatability_status"] = "not_run"
        report["controller_stage_at_checkpoint"] = metadata.get("stage")
        report["controller_step_at_checkpoint"] = metadata.get("step_id", metadata.get("step"))
        report["force_holds_N"] = holds
        report["status"] = "restored_and_advanced" if (
            report["advancement_status"] == "pass" and report["repeatability_status"] in ("pass", "not_run")) else "validation_failed"
    except Exception as exc:
        report["status"] = "validation_failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        report["wall_seconds"] = time.monotonic()-started
        (output / "resume_validation.json").write_text(json.dumps(_safe_json(report), indent=2), encoding="utf-8")
        print(json.dumps(_safe_json(report), indent=2), flush=True)
        if env is not None:
            env["scene"].destroy()
    return report["status"] == "restored_and_advanced"


def self_test():
    import tempfile
    from types import SimpleNamespace
    assert max_error(np.zeros((2, 3)), np.zeros((2, 3)), True) == 0
    assert np.isclose(max_error([[0., 0., 0.]], [[3., 4., 0.]], True), 5.)
    class Arm:
        def __init__(self, q): self.q = q; self.command = None
        def get_dofs_velocity(self): return np.zeros(9)
        def get_qpos(self): return np.r_[np.zeros(7), self.q, self.q]
        def control_dofs_force(self, command, dofs_idx_local): self.command = command
    arms = [Arm(.001), Arm(-.001)]
    apply_saved_force_holds(arms, [6., 6.])
    assert np.allclose(arms[0].command, -6.)
    assert np.allclose(arms[1].command, 2.2)
    apply_saved_force_holds(arms, [15., None])
    assert np.allclose(arms[0].command, -15.)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); (root / "source").mkdir(); (root / "source/ipc_probe.py").write_text("")
        assert find_source(root / "checkpoints/phase") == root / "source"
    return {"CPU_test": "passed", "GPU_run_by_author": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--output")
    parser.add_argument("--source-dir")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--restore-tolerance", type=float, default=1e-6)
    parser.add_argument("--repeat-tolerance", type=float, default=5e-5)
    parser.add_argument("--no-repeat", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    cli = parser.parse_args()
    if cli.self_test:
        print(json.dumps(self_test(), indent=2))
    elif not cli.checkpoint or cli.steps < 1:
        parser.error("Provide a checkpoint directory and a positive step count.")
    else:
        raise SystemExit(0 if run(cli) else 2)

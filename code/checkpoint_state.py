"""Preserve Genesis + native IPC state without pickling live Scene objects.

Genesis's whole-scene checkpoint API currently rejects IPC. SimState also
contains Scene references, so directly torch.save(SimState) is unsafe here.
We save plain CPU data, native IPC dump files, simulator clocks, and the
caller's controller metadata. This same-build helper passed restoration and
two repeated 20-step GPU continuations of run14's open-bag checkpoint. Each
different checkpoint still needs its own continuation/physical validation.
"""
from __future__ import annotations
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import uuid
import numpy as np
import torch


def _cpu(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        # Genesis Tensor subclasses carry Scene references. Strip the subclass.
        return value.as_subclass(torch.Tensor).detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {str(k): _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cpu(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported saved value: {type(value).__name__}")


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    value = _cpu(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _state_fields(state):
    if state is None:
        return None
    result = {}
    for key, value in vars(state).items():
        if key in ("scene", "_scene"):
            continue
        if isinstance(value, (torch.Tensor, np.ndarray, np.generic, str, bool, int, float)) or value is None:
            result[key] = _cpu(value)
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _signature(scene):
    sim = scene.sim
    return {
        "dt": float(sim._dt), "substep_dt": float(sim._substep_dt),
        "substeps": int(sim._substeps),
        "solvers": [{"class": type(s).__name__, "entities": int(s.n_entities),
                     **{k: int(getattr(s, k)) for k in ("n_qs", "n_dofs", "n_links", "n_geoms", "n_vertices", "n_elements")
                        if isinstance(getattr(s, k, None), (int, np.integer))}}
                    for s in sim._active_solvers],
    }


_MUTABLE_RIGID_INFO = {"dyn_info.dofs.act_gain", "dyn_info.dofs.act_bias",
                       "dyn_info.dofs.force_range", "dyn_info.dofs.stiffness",
                       "dyn_info.dofs.damping"}


def _rigid_structure(arrays):
    # Runtime actuator gains/limits are checkpoint state and restored below.
    return {k: _cpu(v) for k, v in arrays.items()
            if (k.startswith("dyn_info.") and k not in _MUTABLE_RIGID_INFO)
            or k in ("rigid_info.qpos0", "rigid_info.gravity")}


def _structure(scene, rigid_arrays=None):
    if rigid_arrays is None:
        rigid_arrays = scene.sim.rigid_solver.__getstate__().arrays
    fem = []
    for entity in getattr(scene.sim.fem_solver, "entities", []):
        material = {k: v for k, v in vars(entity.material).items()
                    if isinstance(v, (str, bool, int, float)) or v is None}
        fem.append({"positions": _cpu(entity.init_positions), "elements": _cpu(entity.elems),
                    "material": material})
    return {"rigid": _rigid_structure(rigid_arrays), "fem": fem,
            "ipc_options": _json_value(scene.sim.coupler.options.model_dump())}


def _compare_values(actual, expected, prefix="structure"):
    failures = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            return [prefix + ": keys differ"]
        for key in expected:
            failures.extend(_compare_values(actual[key], expected[key], prefix + "." + key))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [prefix + ": lengths differ"]
        for i, value in enumerate(expected):
            failures.extend(_compare_values(actual[i], value, prefix + f"[{i}]"))
    elif isinstance(expected, (np.ndarray, torch.Tensor)):
        a, b = np.asarray(_cpu(actual)), np.asarray(_cpu(expected))
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b, equal_nan=True):
            failures.append(prefix + ": array differs")
    elif actual != expected:
        failures.append(prefix + ": value differs")
    return failures


def _validate_structure(scene, folder, manifest, payload):
    """Reject structural changes independently of export IDs/control settings."""
    current_rigid = scene.sim.rigid_solver.__getstate__().arrays
    if "structure" in payload:
        failures = _compare_values(_structure(scene, current_rigid), payload["structure"])
        if failures:
            raise RuntimeError("Rebuilt physical structure differs: " + "; ".join(failures[:12]))
        return {"method": "rigid_geometry_inertia_FEM_rest_topology_material_IPC_options", "status": "pass"}
    # Version-1 archives predate explicit rest topology snapshots. Require all
    # independent checks below; a digest mismatch alone is never waived.
    failures = _compare_values(_rigid_structure(current_rigid),
        _rigid_structure(payload["full_solver_checkpoints"]["RigidSolver"]["arrays"]))
    source = next((p / "source" for p in folder.parents if (p / "source/ipc_probe.py").is_file()), None)
    if source is None:
        failures.append("missing preserved physics source for legacy archive")
    else:
        for name in ("ipc_probe", "ipc_materials", "ipc_exact_reaction", "ipc_rigid_contacts"):
            module = sys.modules.get(name)
            live = Path(module.__file__) if module is not None and getattr(module, "__file__", None) else None
            saved = source / (name + ".py")
            if live is None or not saved.is_file() or _sha256(live) != _sha256(saved):
                failures.append("preserved physics module differs: " + name)
    workspace = Path(scene.sim.coupler._ipc_engine.workspace())
    initial_paths = ["dump/cuda/global_geometry/global_vertex_manager.cu/positions.0",
                     "dump/cuda/finite_element/finite_element_method.cu/q.0",
                     "dump/cuda/affine_body/affine_body_dynamics.cu/q.0"]
    for relative in initial_paths:
        old, new = folder / "ipc_workspace" / relative, workspace / relative
        if not old.is_file() or not new.is_file() or _sha256(old) != _sha256(new):
            failures.append("native initial geometry differs: " + relative)
    # The archived trajectory also preserves the actual generated tetra mesh.
    trajectory = source.parent / "trajectory.npz" if source is not None else None
    if trajectory is None or not trajectory.is_file():
        failures.append("missing legacy generated tetra topology archive")
    else:
        with np.load(trajectory) as old:
            entities = list(scene.sim.fem_solver.entities)
            tets = [e for e in entities if np.asarray(e.elems).shape[-1] == 4]
            if len(tets) != 1 or "bear_tetrahedra" not in old or not np.array_equal(tets[0].elems, old["bear_tetrahedra"]):
                failures.append("generated teddy tetrahedron topology differs")
    if failures:
        raise RuntimeError("Legacy checkpoint structural verification failed: " + "; ".join(failures[:12]))
    return {"method": "legacy_native_initial_geometry_rigid_inertia_generated_tetra_topology_preserved_physics_source",
            "status": "pass", "native_initial_geometry_files_checked": initial_paths}


def save_checkpoint(scene, out, controller_metadata):
    """Save at a completed-step boundary, while no other thread steps scene.

    ``out`` names the checkpoint directory. Existing directories are preserved
    by choosing a unique sibling. Returns the JSON manifest including actual
    output path and completeness. Pass all controller arguments, current phase,
    phase progress, q targets, held grip commands, step number and RNG state in
    controller_metadata as appropriate. Source/assets must also be retained.
    """
    if not scene.is_built:
        raise RuntimeError("Cannot checkpoint an unbuilt scene.")
    requested = Path(out).resolve()
    requested.parent.mkdir(parents=True, exist_ok=True)
    target = requested if not requested.exists() else requested.with_name(requested.name + "_" + uuid.uuid4().hex[:8])
    staging = Path(tempfile.mkdtemp(prefix="." + target.name + "_", dir=target.parent))
    sim = scene.sim
    coupler = sim.coupler
    warnings = []
    # This installed export layer may not describe FEM entities. A failing
    # optional description fingerprint must not prevent preservation of state.
    try:
        description_digest = str(scene._desc_digest)
    except Exception as exc:
        description_digest = None
        warnings.append(f"Scene description fingerprint unavailable: {exc}; retain exact source/assets.")
    manifest = {
        "format_version": 1, "path": str(target),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "signature": _signature(scene),
        "scene_description_digest": description_digest,
        "versions": {"torch": torch.__version__, "pyuipc": _version("pyuipc"), "genesis_world": _version("genesis-world")},
        "restore_gpu_tested": False,
        "warnings": warnings,
    }
    try:
        state = scene.get_state()
        solver_snapshots = []
        full_checkpoints = {}
        for solver, solver_state in zip(sim._solvers, state.solvers_state):
            solver_snapshots.append({"solver_class": type(solver).__name__,
                                     "state_class": type(solver_state).__name__ if solver_state is not None else None,
                                     "fields": _state_fields(solver_state)})
            if solver_state is None:
                continue
            try:
                full = solver.__getstate__()
                if not hasattr(full, "arrays"):
                    raise TypeError("Solver lacks array checkpoint interface")
                full_checkpoints[type(solver).__name__] = {
                    "arrays": _cpu(full.arrays),
                    "kinds": [kind.name for kind in full.kinds],
                    "is_forward_pos_updated": getattr(full, "is_forward_pos_updated", None),
                    "is_forward_vel_updated": getattr(full, "is_forward_vel_updated", None),
                }
            except Exception as exc:
                warnings.append(f"{type(solver).__name__} full arrays unavailable: {exc}. Native IPC is authoritative for FEM.")
        payload = {
            "solver_states": solver_snapshots, "full_solver_checkpoints": full_checkpoints,
            "steps": _cpu(sim._steps), "cur_substep_global": int(sim._cur_substep_global),
            "cur_substep_local": int(sim.cur_substep_local),
        }
        if hasattr(sim, "rigid_solver") and hasattr(sim, "fem_solver"):
            payload["structure"] = _structure(scene, full_checkpoints["RigidSolver"]["arrays"])
        data = getattr(coupler, "_coupling_data", None)
        if data is not None:
            payload["coupling_arrays"] = {key: _cpu(getattr(data, key)) for key in
                                          ("ipc_transforms", "aim_transforms", "out_forces", "out_torques")}
        torch.save(payload, staging / "genesis_state.pt")
        (staging / "controller_state.json").write_text(json.dumps(_json_value(controller_metadata), indent=2), encoding="utf-8")
        manifest["genesis_step"] = int(state.s_global)
        manifest["genesis_substep"] = int(sim._cur_substep_global)
        manifest["full_rigid_state_saved"] = "RigidSolver" in full_checkpoints
        world = getattr(coupler, "_ipc_world", None)
        engine = getattr(coupler, "_ipc_engine", None)
        manifest["native_dump_success"] = False
        if world is not None and engine is not None:
            world.sync()
            manifest["native_frame"] = int(world.frame())
            try:
                manifest["native_dump_success"] = bool(world.dump())
            except Exception as exc:
                warnings.append(f"Native IPC dump failed: {exc}")
            workspace = Path(engine.workspace()).resolve()
            manifest["original_native_workspace"] = str(workspace)
            shutil.copytree(workspace, staging / "ipc_workspace", symlinks=False)
        else:
            warnings.append("No native IPC world was available.")
        manifest["status"] = "saved" if manifest["native_dump_success"] and manifest["full_rigid_state_saved"] else "partial"
        manifest["files"] = [{"path": str(p.relative_to(staging)), "bytes": p.stat().st_size, "sha256": _sha256(p)}
                             for p in sorted(staging.rglob("*")) if p.is_file()]
        manifest["total_bytes"] = sum(p["bytes"] for p in manifest["files"])
        (staging / "RESTORE_NOTES.txt").write_text(
            "Native Genesis whole-scene IPC checkpoints are unsupported. This archive preserves detached scene state, "
            "full rigid solver arrays, native IPC dump files and caller controller metadata.\n"
            "Rebuild the identical scene using preserved source/assets, physics options, topology and all scene-local "
            "material/contact/reaction patches. Then call restore_checkpoint(scene, checkpoint_dir). "
            "Do not call scene.reset() afterward: it recovers IPC frame0.\n"
            "The helper copies preserved workspace files into the fresh world's workspace and calls native recover(frame). "
            "The mixed Genesis/IPC helper passed run14 open-bag restoration and repeated 20-step GPU continuation. "
            "That result does not certify this particular archive; verify poses/forces and short continuation.\n"
            "Controller execution is not automatically resumed; restore the returned controller JSON into the saved "
            "phase/progress, control targets and command logic. A Python call stack cannot be recovered.\n",
            encoding="utf-8")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(target)
        return manifest
    except Exception:
        # Keep any successfully captured state if a later component fails.
        manifest["status"] = "incomplete_after_exception"
        manifest["path"] = str(staging)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


def restore_checkpoint(scene, checkpoint_dir):
    """Restore into an already rebuilt structurally identical scene.

    Returns caller controller metadata. Never load untrusted torch archives.
    """
    import genesis as gs
    from genesis.engine.states.solvers import SolverCheckpoint, KinematicSolverCheckpoint
    from genesis.utils.array_class import DataKind
    folder = Path(checkpoint_dir).resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "saved":
        raise RuntimeError("Checkpoint is partial; native/rigid components are incomplete.")
    if _signature(scene) != manifest["signature"]:
        raise RuntimeError("Rebuilt scene dimensions/time step differ from checkpoint.")
    current_versions = {"torch": torch.__version__, "pyuipc": _version("pyuipc"),
                        "genesis_world": _version("genesis-world")}
    for name, saved in manifest.get("versions", {}).items():
        if saved is not None and current_versions.get(name) != saved:
            raise RuntimeError(f"Checkpoint runtime version differs: {name} {current_versions.get(name)} != {saved}")
    for item in manifest["files"]:
        p = folder / item["path"]
        if not p.is_file() or p.stat().st_size != item["bytes"] or _sha256(p) != item["sha256"]:
            raise RuntimeError(f"Checkpoint integrity check failed: {item['path']}")
    payload = torch.load(folder / "genesis_state.pt", map_location="cpu", weights_only=False)
    scene._checkpoint_restore_validation = _validate_structure(scene, folder, manifest, payload)
    sim = scene.sim
    coupler = sim.coupler
    world = coupler._ipc_world
    workspace = Path(coupler._ipc_engine.workspace())
    shutil.copytree(folder / "ipc_workspace", workspace, dirs_exist_ok=True)
    if not world.recover(int(manifest["native_frame"])):
        raise RuntimeError("Native IPC recovery rejected checkpoint.")
    world.retrieve()
    if int(world.frame()) != int(manifest["native_frame"]):
        raise RuntimeError("Native IPC recovered a different frame.")
    for solver in sim._active_solvers:
        saved = payload["full_solver_checkpoints"].get(type(solver).__name__)
        if saved is None:
            continue
        kwargs = dict(arrays=saved["arrays"], configs={}, kinds=frozenset(DataKind[name] for name in saved["kinds"]))
        if saved["is_forward_pos_updated"] is not None:
            full = KinematicSolverCheckpoint(**kwargs,
                is_forward_pos_updated=saved["is_forward_pos_updated"],
                is_forward_vel_updated=saved["is_forward_vel_updated"])
        else:
            full = SolverCheckpoint(**kwargs)
        solver.__setstate__(full)
    sim._steps[:] = payload["steps"].to(device=gs.device)
    sim._cur_substep_global = payload["cur_substep_global"]
    # Restore FEM mirror buffers, then read authoritative native positions.
    for solver, saved in zip(sim._solvers, payload["solver_states"]):
        if saved["fields"] is None or type(solver).__name__ in payload["full_solver_checkpoints"]:
            continue
        current = solver.get_state(sim.cur_substep_local)
        for name, value in saved["fields"].items():
            if isinstance(value, torch.Tensor):
                value = value.to(device=gs.device)
            setattr(current, name, value)
        solver.set_state(sim.cur_substep_local, current)
    coupler._retrieve_fem_states()
    coupler._retrieve_rigid_states()
    if "coupling_arrays" in payload:
        for name, array in payload["coupling_arrays"].items():
            getattr(coupler._coupling_data, name)[:] = array
    return json.loads((folder / "controller_state.json").read_text())


def self_test():
    """CPU-only filesystem/serialization exercise with a fake native world."""
    # A genuine mismatch must fail even when dimensions/counts are unchanged.
    fixture = {"rest": torch.tensor([[0., 1., 2.]]), "tetrahedra": np.array([[0, 1, 2, 3]], dtype=np.int32)}
    assert not _compare_values(fixture, _cpu(fixture))
    altered = _cpu(fixture); altered["tetrahedra"][0, 2] = 3
    assert _compare_values(altered, fixture) == ["structure.tetrahedra: array differs"]
    rigid = {"dyn_info.links.inertial_mass": torch.tensor([1.]),
             "dyn_info.dofs.act_gain": torch.tensor([100.])}
    changed_control = _cpu(rigid); changed_control["dyn_info.dofs.act_gain"][:] = 200.
    assert not _compare_values(_rigid_structure(rigid), _rigid_structure(changed_control))
    changed_control["dyn_info.links.inertial_mass"][:] = 2.
    assert _compare_values(_rigid_structure(rigid), _rigid_structure(changed_control))
    class RigidSolver:
        n_entities = 1
        def __getstate__(self):
            return SimpleNamespace(arrays={"qpos": torch.tensor([[.1, .2]])},
                                   kinds=[SimpleNamespace(name="STATE")],
                                   is_forward_pos_updated=True, is_forward_vel_updated=True)
    with tempfile.TemporaryDirectory() as root:
        root = Path(root); workspace = root / "native"; workspace.mkdir()
        class World:
            def sync(self): pass
            def frame(self): return 8
            def dump(self):
                (workspace / "dump").mkdir(exist_ok=True)
                (workspace / "dump" / "state8.bin").write_bytes(b"native-state")
                return True
        solver = RigidSolver()
        solver_state = SimpleNamespace(scene=object(), _s_global=8, qpos=torch.tensor([[.1, .2]]))
        coupler = SimpleNamespace(_ipc_world=World(), _ipc_engine=SimpleNamespace(workspace=lambda: str(workspace)))
        sim = SimpleNamespace(_dt=.005, _substep_dt=.005, _substeps=1, _active_solvers=[solver],
                              _solvers=[solver], _steps=torch.tensor([8]), _cur_substep_global=8,
                              cur_substep_local=0, coupler=coupler)
        scene = SimpleNamespace(is_built=True, sim=sim,
                                get_state=lambda: SimpleNamespace(s_global=8, solvers_state=[solver_state]))
        m = save_checkpoint(scene, root / "checkpoint", {"phase": "hold", "step": 8, "target": np.array([1., 2.])})
        assert m["status"] == "saved" and m["native_frame"] == 8
        out = Path(m["path"])
        p = torch.load(out / "genesis_state.pt", weights_only=False)
        assert "scene" not in p["solver_states"][0]["fields"]
        assert type(p["solver_states"][0]["fields"]["qpos"]) is torch.Tensor
        assert (out / "ipc_workspace/dump/state8.bin").read_bytes() == b"native-state"
        assert all(_sha256(out / i["path"]) == i["sha256"] for i in m["files"])
        m2 = save_checkpoint(scene, out, {"phase": "hold"})
        assert m2["path"] != str(out) and (out / "manifest.json").exists()
    return {"status": "passed", "save_CPU_filesystem_test": True, "restore_GPU_test": False}


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))

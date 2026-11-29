"""Scene-local repair for disabled rigid/rigid IPC contact routing.

The installed Genesis Collider excludes IPC-handled rigid pairs even when
IPCCoupler.enable_rigid_rigid_contact is False. Then neither solver handles
those pairs. This wrapper removes ONLY that delegation filter during the
ordinary Genesis collision-pair build, retaining all other collision masks,
weld/adjacency/self-collision rules and initial-overlap handling.

IPC still handles deformable/rigid contact with unchanged material settings.
Use before scene.build(). No installed engine files or global classes change.
"""
from contextlib import contextmanager


@contextmanager
def _clear_delegation_modes(entities):
    """Temporarily hide only IPC routing labels; restore even after failure."""
    saved = {}
    try:
        for entity in entities:
            material = entity.material
            if not material.needs_coup or id(material) in saved:
                continue
            saved[id(material)] = (material, material.coup_type)
            material.coup_type = None
        yield len(saved)
    finally:
        for material, mode in saved.values():
            material.coup_type = mode


def install_rigid_contact_fix(scene):
    """Restore standard Genesis rigid contacts when IPC rigid contacts are off.

    Returns a JSON-serializable metadata dictionary updated during build.
    This scene uses fixed IPC-only environment bodies and dynamic two-way
    robot links. Dynamic IPC-only bodies need a separate response audit.
    """
    from genesis.engine.couplers import IPCCoupler
    from genesis.engine.solvers.rigid.collider.collider import Collider

    if scene.is_built:
        raise RuntimeError("Install the rigid contact correction before scene.build().")
    solver = scene.rigid_solver
    if hasattr(solver, "_ipc_rigid_contact_fix_metadata"):
        return solver._ipc_rigid_contact_fix_metadata
    coupler = scene.sim.coupler
    if not isinstance(coupler, IPCCoupler):
        raise TypeError("This correction applies only to the IPC coupler.")
    if coupler.options.enable_rigid_rigid_contact:
        raise ValueError("IPC rigid-rigid contact must be disabled to avoid duplicate response.")
    if solver.collider is not None:
        raise RuntimeError("The rigid collider has already been constructed.")
    if not callable(getattr(solver, "_init_collider", None)):
        raise RuntimeError("Installed Genesis lacks the required collider build hook.")
    if not callable(getattr(Collider, "_compute_collision_pair_idx", None)):
        raise RuntimeError("Installed Genesis lacks the required collision pair hook.")

    metadata = {
        "enabled": True,
        "scope": "This scene's Collider subclass only; no engine files edited",
        "rigid_rigid_solver": "Genesis rigid solver",
        "deformable_rigid_solver": "IPC with unchanged two-way coupling",
        "collision_masks_preserved": True,
        "pair_build_calls": 0,
        "coupled_material_count": 0,
        "possible_collision_pairs": None,
        "assumption": "IPC-only environment bodies are fixed; dynamic bodies use two-way coupling",
    }

    class SceneRigidContactCollider(Collider):
        def _compute_collision_pair_idx(self):
            # This runs inside Collider.__init__, so patching an already
            # constructed collider would miss its first and essential call.
            if coupler.options.enable_rigid_rigid_contact:
                raise RuntimeError("IPC rigid-rigid contact changed after correction installation.")
            with _clear_delegation_modes(self._solver._entities) as count:
                result = super()._compute_collision_pair_idx()
            metadata["pair_build_calls"] += 1
            metadata["coupled_material_count"] = count
            metadata["possible_collision_pairs"] = int(result[0])
            return result

    def init_scene_collider():
        solver.collider = SceneRigidContactCollider(solver)

    solver._init_collider = init_scene_collider
    solver._ipc_rigid_contact_fix_metadata = metadata
    return metadata


def self_test():
    """CPU-only logical checks for restoration, shared materials and masks."""
    from types import SimpleNamespace as NS
    table = NS(needs_coup=True, coup_type="ipc_only", contype=1)
    robot = NS(needs_coup=True, coup_type="two_way_soft_constraint", contype=3)
    passive = NS(needs_coup=False, coup_type="ipc_only", contype=7)
    entities = [NS(material=table), NS(material=robot), NS(material=robot), NS(material=passive)]
    with _clear_delegation_modes(entities) as count:
        assert count == 2
        assert table.coup_type is None and robot.coup_type is None
        assert passive.coup_type == "ipc_only"
        assert (table.contype, robot.contype, passive.contype) == (1, 3, 7)
    assert table.coup_type == "ipc_only" and robot.coup_type == "two_way_soft_constraint"
    try:
        with _clear_delegation_modes(entities):
            raise ValueError("simulated pair builder failure")
    except ValueError:
        pass
    assert table.coup_type == "ipc_only" and robot.coup_type == "two_way_soft_constraint"
    return {"cpu_logical_test": "passed", "gpu_test": "not run"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))

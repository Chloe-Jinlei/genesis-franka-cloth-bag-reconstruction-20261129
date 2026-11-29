"""Exact reaction wrench of libuipc 0.0.30 SoftTransformConstraint.

Reference: libuipc v0.0.30
src/backends/cuda/affine_body/constraints/soft_transform_constraint.cu

The native spring uses proxy mass moments and center-of-mass displacement.
Genesis's inspected reconstruction instead uses asset mass times link-origin
displacement and an angle-axis torque approximation. For off-origin proxies,
this omits a translation/rotation cross term and can reverse a reaction.

This module changes this scene's reaction callback only, using the native
proxy mass attributes and exact negative derivative with respect to the
Genesis target rigid transform. No prescribed deformable motion or contacts.
"""
from __future__ import annotations
import numpy as np

SOURCE_URL = "https://github.com/spiriMirror/libuipc/blob/v0.0.30/src/backends/cuda/affine_body/constraints/soft_transform_constraint.cu"


def spring_energy_wrench(ipc_transform, aim_transform, mass, com, second_central_moment,
                         translation_stiffness, rotation_stiffness):
    """Return physical spring energy, target force and target-origin torque.

    Transforms have shape [..., links, 4, 4]. Mass moments use local reference
    coordinates; second_central_moment is integral rho (x-c)(x-c)^T dV,
    NOT the rotational inertia tensor. Stiffnesses are eta/substep_dt**2.
    The torque is about the target link origin, expressed in world axes.
    """
    ipc = np.asarray(ipc_transform, dtype=np.float64)
    aim = np.asarray(aim_transform, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64)
    moment = np.asarray(second_central_moment, dtype=np.float64)
    delta_p = ipc[..., :3, 3] - aim[..., :3, 3]
    delta_A = ipc[..., :3, :3] - aim[..., :3, :3]
    delta_com = delta_p + np.einsum("...lij,lj->...li", delta_A, com)
    force = translation_stiffness * mass[..., None] * delta_com
    affine_gradient = (force[..., :, None] * com[..., None, :]
                       + rotation_stiffness * np.matmul(delta_A, moment))
    # dA_target = skew(dtheta_world) @ A_target. Contracting G_A:dA
    # gives sum_j A_target[:,j] cross G_A[:,j], about target origin.
    torque = np.cross(np.swapaxes(aim[..., :3, :3], -1, -2),
                      np.swapaxes(affine_gradient, -1, -2)).sum(axis=-2)
    energy = (0.5 * translation_stiffness * mass * np.sum(delta_com**2, axis=-1)
              + 0.5 * rotation_stiffness * np.sum(np.matmul(delta_A, moment) * delta_A,
                                                axis=(-2, -1)))
    return energy, force, torque


def _native_mass_properties(geometry):
    meta = geometry.meta()
    names = ("abd_mass", "abd_mass_x_bar", "abd_mass_x_bar_x_bar")
    attrs = [meta.find(name) for name in names]
    if any(attr is None for attr in attrs):
        raise RuntimeError("Native IPC proxy mass attributes are missing; cannot reconstruct exact spring wrench.")
    mass = float(np.asarray(attrs[0].view()).reshape(-1)[0])
    first = np.asarray(attrs[1].view(), dtype=float).reshape(-1, 3)[0]
    second = np.asarray(attrs[2].view(), dtype=float).reshape(-1, 3, 3)[0]
    if not np.isfinite(mass) or mass <= 0:
        raise RuntimeError("Invalid IPC proxy mass.")
    com = first / mass
    central = second - np.outer(first, first) / mass
    if not np.isfinite(central).all() or np.linalg.eigvalsh(central).min() < -1e-12:
        raise RuntimeError("Invalid IPC proxy central second moment.")
    return mass, com, central


def install_exact_reaction(scene):
    """Before build, replace only this scene's IPC reaction reconstruction.

    Returns JSON-serializable metadata updated during coupler construction.
    Supports this task's fixed IPC-only environment and two-way robot links.
    """
    import genesis as gs
    from genesis.engine.couplers import IPCCoupler
    from genesis.engine.couplers.ipc_coupler.data import COUPLING_TYPE
    if scene.is_built:
        raise RuntimeError("Install exact IPC reaction before scene.build().")
    coupler = scene.sim.coupler
    if not isinstance(coupler, IPCCoupler):
        raise TypeError("Exact IPC reaction requires IPCCoupler.")
    if hasattr(coupler, "_exact_reaction_metadata"):
        return coupler._exact_reaction_metadata
    original_init = coupler._init_accessors
    metadata = {
        "enabled": True,
        "source": SOURCE_URL,
        "force": "eta_translation * proxy_mass * (delta_p + delta_A @ proxy_local_COM) / dt^2",
        "torque": "Exact spring-energy derivative for target rotation, about target link origin in world axes",
        "mass_source": "Native IPC abd_mass, abd_mass_x_bar, abd_mass_x_bar_x_bar attributes",
        "scope": "This scene's reaction callback only; no installed engine edits",
        "force_clipping": False,
        "links": [],
    }
    cache = {}

    def init_accessors_and_moments():
        original_init()
        data = coupler._coupling_data
        if data is None:
            return
        masses, coms, moments, active = [], [], [], []
        for link in data.links:
            slots = coupler._abd_slots_by_link[link]
            mass, com, moment = _native_mass_properties(slots[0].geometry())
            for slot in slots[1:]:
                other = _native_mass_properties(slot.geometry())
                if not all(np.allclose(x, y, rtol=1e-8, atol=1e-12)
                           for x, y in zip((mass, com, moment), other)):
                    raise RuntimeError("Per-environment proxy mass differs; this wrapper expects shared geometry.")
            mode = coupler._coup_type_by_entity[link.entity]
            is_active = mode == COUPLING_TYPE.TWO_WAY_SOFT_CONSTRAINT and not link.is_fixed
            if mode == COUPLING_TYPE.IPC_ONLY and not link.is_fixed:
                raise RuntimeError("Dynamic IPC-only body is outside this exact-reaction wrapper's scope.")
            if mode == COUPLING_TYPE.EXTERNAL_ARTICULATION:
                raise RuntimeError("External-articulation reaction is outside this wrapper's scope.")
            masses.append(mass); coms.append(com); moments.append(moment); active.append(is_active)
            metadata["links"].append({
                "link_index": int(link.idx), "name": link.name,
                "active_spring_reaction": bool(is_active),
                "proxy_mass_kg": mass, "asset_mass_kg": float(link.desc.mass),
                "proxy_local_COM_m": com.tolist(),
                "proxy_second_central_moment_kg_m2": moment.tolist(),
            })
        cache.update(mass=np.asarray(masses), com=np.asarray(coms),
                     moment=np.asarray(moments), active=np.asarray(active, dtype=bool))
        metadata["translation_stiffness_s_inverse2"] = float(coupler._constraint_strength_translation_scaled)
        metadata["rotation_stiffness_s_inverse2"] = float(coupler._constraint_strength_rotation_scaled)
        coupler._exact_reaction_mass = cache["mass"]
        coupler._exact_reaction_com = cache["com"]
        coupler._exact_reaction_second_central_moment = cache["moment"]

    def apply_exact_reaction():
        if not coupler.options.two_way_coupling or coupler._coupling_data is None:
            return
        data = coupler._coupling_data
        if not len(data.links):
            return
        energy, force, torque = spring_energy_wrench(
            data.ipc_transforms, data.aim_transforms,
            cache["mass"], cache["com"], cache["moment"],
            coupler._constraint_strength_translation_scaled,
            coupler._constraint_strength_rotation_scaled,
        )
        force[..., ~cache["active"], :] = 0
        torque[..., ~cache["active"], :] = 0
        energy[..., ~cache["active"]] = 0
        if not np.isfinite(force).all() or not np.isfinite(torque).all():
            raise RuntimeError("Nonfinite exact IPC spring reaction.")
        data.out_forces[:] = force
        data.out_torques[:] = torque
        coupler._exact_reaction_energy_J = energy
        coupler.rigid_solver.apply_links_external_wrench(
            data.out_forces if coupler.sim.n_envs > 0 else data.out_forces[0],
            data.out_torques if coupler.sim.n_envs > 0 else data.out_torques[0],
            links_idx=data.links_idx,
            ref=gs.link_ref_frame.link_origin,
            local=False,
        )

    coupler._init_accessors = init_accessors_and_moments
    coupler._apply_abd_coupling_forces = apply_exact_reaction
    coupler._exact_reaction_metadata = metadata
    return metadata


def self_test():
    """CPU-only finite differences and reference-frame invariance checks."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(261128)
    mass = np.array([.023, .017])
    com = rng.uniform(-.05, .05, (2, 3))
    B = rng.normal(size=(2, 3, 3)) * .003
    moment = B @ np.swapaxes(B, -1, -2)
    aim = np.tile(np.eye(4), (1, 2, 1, 1))
    aim[0, :, :3, :3] = Rotation.random(2, random_state=rng).as_matrix()
    aim[0, :, :3, 3] = rng.uniform(-1, 1, (2, 3))
    ipc = aim.copy()
    ipc[0, :, :3, :3] += rng.normal(size=(2, 3, 3)) * .02
    ipc[0, :, :3, 3] += rng.normal(size=(2, 3)) * .001
    kt, kr = 4e5, 7e5
    energy, force, torque = spring_energy_wrench(ipc, aim, mass, com, moment, kt, kr)
    eps = 1e-7
    numeric_f = np.zeros((2, 3)); numeric_t = np.zeros((2, 3))
    for link in range(2):
        for axis in range(3):
            energies = []
            for sign in (1, -1):
                perturbed = aim.copy()
                perturbed[0, link, axis, 3] += sign * eps
                energies.append(spring_energy_wrench(ipc, perturbed, mass, com, moment, kt, kr)[0].sum())
            numeric_f[link, axis] = -(energies[0] - energies[1]) / (2 * eps)
            energies = []
            for sign in (1, -1):
                rv = np.zeros(3); rv[axis] = sign * eps
                perturbed = aim.copy()
                perturbed[0, link, :3, :3] = Rotation.from_rotvec(rv).as_matrix() @ aim[0, link, :3, :3]
                energies.append(spring_energy_wrench(ipc, perturbed, mass, com, moment, kt, kr)[0].sum())
            numeric_t[link, axis] = -(energies[0] - energies[1]) / (2 * eps)
    assert np.allclose(force[0], numeric_f, rtol=1e-7, atol=1e-7)
    assert np.allclose(torque[0], numeric_t, rtol=1e-7, atol=1e-7)
    shift = rng.uniform(-.03, .03, (2, 3))
    shifted_ipc, shifted_aim = ipc.copy(), aim.copy()
    shifted_ipc[..., :3, 3] += np.einsum("...lij,lj->...li", ipc[..., :3, :3], shift)
    shifted_aim[..., :3, 3] += np.einsum("...lij,lj->...li", aim[..., :3, :3], shift)
    e2, f2, t2 = spring_energy_wrench(shifted_ipc, shifted_aim, mass, com-shift, moment, kt, kr)
    offset = np.einsum("...lij,lj->...li", aim[..., :3, :3], shift)
    assert np.allclose(e2, energy, rtol=1e-10, atol=1e-10)
    assert np.allclose(f2, force, rtol=1e-10, atol=1e-10)
    assert np.allclose(t2, torque-np.cross(offset, force), rtol=1e-10, atol=1e-10)
    return {"status": "passed", "GPU_used": False,
            "maximum_force_finite_difference_error_N": float(abs(force[0]-numeric_f).max()),
            "maximum_torque_finite_difference_error_Nm": float(abs(torque[0]-numeric_t).max()),
            "local_origin_shift_invariance": "passed"}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))

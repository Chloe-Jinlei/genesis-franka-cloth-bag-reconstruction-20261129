"""Run-local PBD/rigid Coulomb contact for the inspected Genesis checkout.

The checkout's legacy PBD coupler implements normal contact but ignores rigid
``coup_friction``. This extension adds a dissipative, impulse-limited tangential
contact response and retains its equal/opposite rigid reaction. No particles are
attached, teleported, fixed, or moved except by contact projection.

Call ``configure_pbd_extensions(scene)`` BEFORE ``scene.build()``. It installs
the patches in the coupler build phase, before Genesis' automatic compile step.
The returned holder receives ``recorder`` after build. Call its ``reset()`` before
a scene step and ``read()`` afterwards.
This is a discrete particle/SDF contact model, not continuous collision detection.
"""

import numpy as np
import quadrants as qd

import genesis as gs
import genesis.utils.sdf as sdf
from genesis.engine.couplers.legacy_coupler import LegacyCoupler
from genesis.utils import array_class


@qd.func
def _pbd_coulomb_contact(
    self,
    i,
    pos_world,
    vel,
    mass,
    normal_prev,
    geom_idx,
    batch_idx,
    geoms_state: array_class.GeomsState,
    geoms_info: array_class.GeomsInfo,
    links_state: array_class.LinksState,
    sdf_info: array_class.SDFInfo,
    rigid_info: array_class.RigidInfo,
    collider_static_config: qd.template(),
):
    signed_dist = sdf.sdf_func_world(geom_idx, batch_idx, pos_world, geoms_state, geoms_info, sdf_info)
    normal = sdf.sdf_func_normal_world(
        geom_idx, batch_idx, pos_world, geoms_state, geoms_info,
        rigid_info, sdf_info, collider_static_config,
    )
    new_pos = pos_world
    new_vel = vel
    radius = self.pbd_solver.particle_size / 2
    if signed_dist < radius:
        dt = self.pbd_solver._substep_dt
        link_idx = geoms_info.link_idx[geom_idx]
        penetration = radius - signed_dist
        new_pos = pos_world + normal * penetration
        prev_pos = self.pbd_solver.particles_reordered[i, batch_idx].ipos
        new_vel = (new_pos - prev_pos) / dt

        rigid_vel = self.rigid_solver._func_vel_at_point(
            pos_world=pos_world, link_idx=link_idx,
            i_b=batch_idx, links_state=links_state,
        )
        relative_vel = new_vel - rigid_vel
        tangent_vel = relative_vel - normal * relative_vel.dot(normal)
        tangent_speed = tangent_vel.norm(gs.EPS)
        normal_dv = qd.max(0.0, (new_vel - vel).dot(normal))
        mu = geoms_info.coup_friction[geom_idx]
        friction_dv = -tangent_vel * qd.min(1.0, mu * normal_dv / tangent_speed)
        new_vel += friction_dv
        new_pos += dt * friction_dv

        impulse = mass * (new_vel - vel)
        self.rigid_solver._func_apply_coupling_force(
            link_idx, batch_idx, pos_world,
            -impulse / self.rigid_solver._substep_dt, links_state,
        )
        material_type = self.pbd_solver.particles_info_reordered[i, batch_idx].material_type
        self._audit_normal_impulse[link_idx, material_type, batch_idx] += mass * normal_dv
        self._audit_tangent_impulse[link_idx, material_type, batch_idx] += mass * friction_dv.norm()
        self._audit_contact_samples[link_idx, material_type, batch_idx] += 1
        qd.atomic_max(self._audit_penetration[link_idx, material_type, batch_idx], penetration)

    return new_pos, new_vel, normal


class ContactRecorder:
    def __init__(self, scene):
        self.scene = scene
        self.coupler = scene.sim._coupler
        self.reset()

    def reset(self):
        for name in ("normal_impulse", "tangent_impulse", "contact_samples", "penetration"):
            getattr(self.coupler, "_audit_" + name).fill(0)

    def read(self):
        """Arrays have axes [global rigid link, PBD material type, environment]."""
        return {
            name: getattr(self.coupler, "_audit_" + name).to_numpy()
            for name in ("normal_impulse", "tangent_impulse", "contact_samples", "penetration")
        }


def install_pbd_coulomb_contact(scene):
    """Install during coupler build; modifies this Python process only."""
    coupler = scene.sim._coupler
    if not isinstance(coupler, LegacyCoupler):
        raise TypeError("This inspected extension requires the Genesis LegacyCoupler")
    shape = (scene.rigid_solver.n_links, 4, scene.sim._B)
    coupler._audit_normal_impulse = qd.field(dtype=gs.qd_float, shape=shape)
    coupler._audit_tangent_impulse = qd.field(dtype=gs.qd_float, shape=shape)
    coupler._audit_contact_samples = qd.field(dtype=qd.i32, shape=shape)
    coupler._audit_penetration = qd.field(dtype=gs.qd_float, shape=shape)
    LegacyCoupler._func_pbd_collide_with_rigid_geom = _pbd_coulomb_contact
    return ContactRecorder(scene)


@qd.kernel
def _reorder_with_original_indices(self, f: qd.i32):
    self.sh.compute_reordered_idx(
        self._n_particles, self.particles.pos, self.particles_ng.active,
        self.particles_ng.reordered_idx,
    )
    self.particles_ng_reordered.active.fill(False)
    for i_p, i_b in qd.ndrange(self._n_particles, self._B):
        if self.particles_ng[i_p, i_b].active:
            ri = self.particles_ng[i_p, i_b].reordered_idx
            self.particles_reordered[ri, i_b] = self.particles[i_p, i_b]
            self.particles_info_reordered[ri, i_b] = self.particles_info[i_p]
            self.particles_ng_reordered[ri, i_b].active = True
            self._audit_original_idx[ri, i_b] = i_p


@qd.func
def _topological_particle_collision(self, i, j, i_b):
    displacement = self.particles_reordered[i, i_b].pos - self.particles_reordered[j, i_b].pos
    distance = displacement.norm(gs.EPS)
    target = self._particle_size
    if distance < target:
        original_i = self._audit_original_idx[i, i_b]
        original_j = self._audit_original_idx[j, i_b]
        excluded = False
        for k in range(self._audit_neighbor_count[original_i]):
            if self._audit_neighbors[original_i, k] == original_j:
                excluded = True
        if not excluded:
            wi = self.particles_reordered[i, i_b].free / self.particles_info_reordered[i, i_b].mass
            wj = self.particles_reordered[j, i_b].free / self.particles_info_reordered[j, i_b].mass
            normal = displacement / distance
            penetration = target - distance
            fraction = wi / (wi + wj)
            self.particles_reordered[i, i_b].dpos += fraction * penetration * normal
            movement = (
                self.particles_reordered[i, i_b].pos - self.particles_reordered[i, i_b].ipos
                - self.particles_reordered[j, i_b].pos + self.particles_reordered[j, i_b].ipos
            )
            tangent_correction = -(movement - normal * normal.dot(movement))
            mu_s = qd.max(self.particles_info_reordered[i, i_b].mu_s, self.particles_info_reordered[j, i_b].mu_s)
            mu_k = qd.max(self.particles_info_reordered[i, i_b].mu_k, self.particles_info_reordered[j, i_b].mu_k)
            if tangent_correction.norm() < mu_s * penetration:
                self.particles_reordered[i, i_b].dpos += fraction * tangent_correction
            else:
                self.particles_reordered[i, i_b].dpos += (
                    fraction * tangent_correction
                    * qd.min(1.0, mu_k * penetration / tangent_correction.norm(gs.EPS))
                )


def install_topological_collision_filter(scene, rings=2):
    """Replace rest-Euclidean exclusion by mesh neighborhood exclusion.

    This prevents close, initially folded cloth layers from being permanently
    excluded from contact. Begin with strictly noncoincident layers. The particle
    radius remains a numerical contact envelope, so choose resolution accordingly.
    """
    from genesis.engine.solvers.pbd_solver import PBDSolver

    solver = scene.sim.pbd_solver
    count = solver.n_particles
    one_ring = [set() for _ in range(count)]
    for entity in solver.entities:
        if hasattr(entity, "edges"):
            offset = entity.particle_start
            for a, b in entity.edges:
                a, b = int(a) + offset, int(b) + offset
                one_ring[a].add(b)
                one_ring[b].add(a)
    neighbors = []
    for i in range(count):
        seen = {i}
        frontier = {i}
        for _ in range(rings):
            frontier = set().union(*(one_ring[j] for j in frontier)) - seen if frontier else set()
            seen.update(frontier)
        neighbors.append(sorted(seen))
    width = max(map(len, neighbors))
    neighbor_data = np.full((count, width), -1, dtype=np.int32)
    for i, row in enumerate(neighbors):
        neighbor_data[i, :len(row)] = row
    solver._audit_neighbors = qd.field(dtype=qd.i32, shape=neighbor_data.shape)
    solver._audit_neighbors.from_numpy(neighbor_data)
    solver._audit_neighbor_count = qd.field(dtype=qd.i32, shape=count)
    solver._audit_neighbor_count.from_numpy(np.array([len(x) for x in neighbors], dtype=np.int32))
    solver._audit_original_idx = qd.field(dtype=qd.i32, shape=(count, scene.sim._B))
    PBDSolver._kernel_reorder_particles = _reorder_with_original_indices
    PBDSolver._func_solve_collision = _topological_particle_collision
    return {"rings": rings, "max_excluded_neighbors": width, "particle_count": count}


def configure_pbd_extensions(scene, topology_rings=2):
    """Register this scene's build hook; call before scene.build()."""
    holder = {}
    original_build = scene.sim._coupler.build

    def build_with_extensions():
        original_build()
        holder["recorder"] = install_pbd_coulomb_contact(scene)
        if topology_rings is not None:
            holder["topology"] = install_topological_collision_filter(scene, topology_rings)

    scene.sim._coupler.build = build_with_extensions
    return holder

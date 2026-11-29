"""Explicit, uncalibrated woven-canvas hypothesis for this independent run.

Installed pyuipc 0.0.30 stores ONE-SIDED shell radius, not full thickness.
Its Baraff-Witkin stretch coefficient is E*(2*r)/(1-nu**2), while shear
uses a separate coefficient without multiplying by thickness. Passing one
physical 3D Young modulus into both channels makes shear artificially stiff.

This module changes only this scene's construction call. It does not edit the
installed engine and does not prescribe object motion or rest-shape changes.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CanvasHypothesis:
    tensile_E_Pa: float = 5e6
    poisson_parameter: float = 0.3
    collision_radius_m: float = 0.0003
    density_kg_m3: float = 500.0
    shear_coefficient_N_m: float = 50.0
    bending_kappa_N_m: float = 5e-5
    friction_mu: float = 0.5
    over_stretch_amplification: float = 100.0

    @property
    def thickness_m(self):
        return 2 * self.collision_radius_m

    @property
    def tensile_coefficient_N_m(self):
        return self.tensile_E_Pa * self.thickness_m / (1 - self.poisson_parameter**2)

    @property
    def shear_moduli_input(self):
        return 2 * (1 + self.poisson_parameter) * self.shear_coefficient_N_m

    def metadata(self):
        return dict(
            **asdict(self), physical_thickness_m=self.thickness_m,
            areal_mass_kg_m2=self.density_kg_m3 * self.thickness_m,
            tensile_coefficient_N_m=self.tensile_coefficient_N_m,
            shear_moduli_input=self.shear_moduli_input,
            model="StrainLimitingBaraffWitkinShell + DiscreteShellBending",
            caveats=[
                "Uncalibrated hypothesis; four images do not identify material constants.",
                "Equal tensile coefficients in triangle-local rest axes, independent low shear.",
                "Poisson parameter controls coefficients; this shell has no transverse Poisson coupling.",
                "Cubic over-stretch amplification is a penalty, not an exact hard strain bound.",
                "Elastic bending preserves initial geometric rest angles; no plastic crease evolution.",
            ],
        )


def canvas_material(config=None):
    """Construct Genesis metadata with correct radius and areal density."""
    import genesis as gs
    config = config or CanvasHypothesis()
    return gs.materials.FEM.Cloth(
        E=config.tensile_E_Pa, nu=config.poisson_parameter,
        rho=config.density_kg_m3, thickness=config.collision_radius_m,
        bending_stiffness=config.bending_kappa_N_m, friction_mu=config.friction_mu,
    )


def install_canvas_constitution(scene, config=None):
    """Before scene.build(), install a scene-local construction wrapper.

    Use canvas_material(config) for the bag material before adding the entity.
    All FEM.Cloth entities in this scene receive this stated hypothesis.
    """
    import genesis.engine.couplers.ipc_coupler.coupler as coupler_module
    from uipc.constitution import ElasticModuli2D, StrainLimitingBaraffWitkinShell

    config = config or CanvasHypothesis()

    class ExplicitWovenShell(StrainLimitingBaraffWitkinShell):
        def apply_to(self, mesh, moduli=None, mass_density=None, thickness=None, **kwargs):
            # Use the configured physical parameters consistently for both solver
            # constitution and recorded metadata; never infer them from textures.
            return super().apply_to(
                mesh,
                stretch_moduli=ElasticModuli2D.youngs_poisson(
                    config.tensile_E_Pa, config.poisson_parameter),
                shear_moduli=ElasticModuli2D.youngs_poisson(
                    config.shear_moduli_input, config.poisson_parameter),
                mass_density=config.density_kg_m3,
                thickness=config.collision_radius_m,
                strain_rate=config.over_stretch_amplification,
            )

    coupler = scene.sim._coupler
    original_add_fem = coupler._add_fem_entities_to_ipc

    def add_fem_with_explicit_woven_model():
        original_class = coupler_module.StrainLimitingBaraffWitkinShell
        coupler_module.StrainLimitingBaraffWitkinShell = ExplicitWovenShell
        try:
            original_add_fem()
        finally:
            coupler_module.StrainLimitingBaraffWitkinShell = original_class

    coupler._add_fem_entities_to_ipc = add_fem_with_explicit_woven_model
    return config.metadata()


def self_test():
    """CPU-only pyuipc coefficient/mass test; creates no Engine or GPU world."""
    import numpy as np
    import uipc
    from uipc.constitution import ElasticModuli2D, StrainLimitingBaraffWitkinShell
    from uipc.core import Scene

    config = CanvasHypothesis()
    scene = Scene(Scene.default_config())
    constitution = StrainLimitingBaraffWitkinShell()
    scene.constitution_tabular().insert(constitution)
    mesh = uipc.geometry.trimesh(
        np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
        np.array([[0, 1, 2]], dtype=np.int32),
    )
    constitution.apply_to(
        mesh,
        stretch_moduli=ElasticModuli2D.youngs_poisson(config.tensile_E_Pa, config.poisson_parameter),
        shear_moduli=ElasticModuli2D.youngs_poisson(config.shear_moduli_input, config.poisson_parameter),
        mass_density=config.density_kg_m3, thickness=config.collision_radius_m,
    )
    assert np.allclose(mesh.triangles().find("lambda").view(), config.tensile_coefficient_N_m)
    assert np.allclose(mesh.triangles().find("mu").view(), config.shear_coefficient_N_m)
    mass_per_area = mesh.vertices().find("volume").view().sum() * config.density_kg_m3 / .5
    assert np.isclose(mass_per_area, .3)
    return config.metadata()


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))

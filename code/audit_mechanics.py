"""CPU-only mechanics checks for recorded Genesis IPC trajectories.

Checks signed tetrahedron volume relative to its own initial orientation, not
an assumed ordering convention; computes observed speeds from saved positions
because the inspected Genesis FEM get_state().vel may remain zero under IPC.
No result here certifies states between recorded frames or contact-free geometry.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def signed_tetra_volumes(nodes, tetrahedra):
    p = np.asarray(nodes, dtype=float)[..., np.asarray(tetrahedra, dtype=int), :]
    edges = p[..., 1:, :] - p[..., :1, :]
    return np.linalg.det(edges) / 6.0


def audit_tetrahedra(nodes, tetrahedra, rest_nodes, rest_volume_tolerance=1e-15):
    nodes = np.asarray(nodes, dtype=float)
    tetrahedra = np.asarray(tetrahedra, dtype=int)
    rest_nodes = np.asarray(rest_nodes, dtype=float)
    if nodes.ndim != 3 or nodes.shape[-1] != 3 or rest_nodes.shape != nodes.shape[1:]:
        raise ValueError("Expected nodes[T,N,3] and rest_nodes[N,3].")
    if tetrahedra.ndim != 2 or tetrahedra.shape[-1] != 4:
        raise ValueError("Expected tetrahedra[K,4].")
    if tetrahedra.min() < 0 or tetrahedra.max() >= nodes.shape[1]:
        raise ValueError("Tetrahedra must index all raw FEM nodes, not mapped surface nodes.")
    rest_volume = signed_tetra_volumes(rest_nodes, tetrahedra)
    degenerate = np.abs(rest_volume) <= rest_volume_tolerance
    finite = np.isfinite(nodes).all(axis=(1, 2))
    current_volume = signed_tetra_volumes(nodes, tetrahedra)
    valid = ~degenerate
    if not valid.any():
        return {"status": "fail", "initial_degenerate_tetrahedra": int(degenerate.sum()),
                "reason": "Every reference tetrahedron is degenerate."}
    ratios = current_volume[:, valid] / rest_volume[valid]
    inverted = ratios <= 0
    frame_inverted = inverted.sum(axis=1)
    frame_finite = finite & np.isfinite(ratios).all(axis=1)
    oriented_total = np.sum(current_volume[:, valid] * np.sign(rest_volume[valid]), axis=1)
    rest_total = np.abs(rest_volume[valid]).sum()
    min_ratio = np.min(ratios, axis=1)
    max_ratio = np.max(ratios, axis=1)
    return {
        "status": "pass" if frame_finite.all() and not degenerate.any() and not inverted.any() else "fail",
        "tetrahedron_count": len(tetrahedra),
        "initial_degenerate_tetrahedra": int(degenerate.sum()),
        "initial_negative_order_tetrahedra": int((rest_volume < 0).sum()),
        "initial_volume_m3": float(rest_total),
        "frames_with_nonfinite_nodes_or_volume": np.flatnonzero(~frame_finite).tolist(),
        "frames_with_inverted_or_zero_tetrahedra": np.flatnonzero(frame_inverted).tolist(),
        "maximum_inverted_or_zero_tetrahedra_in_one_frame": int(frame_inverted.max()),
        "minimum_relative_tetra_volume": float(np.nanmin(ratios)),
        "maximum_relative_tetra_volume": float(np.nanmax(ratios)),
        "minimum_total_material_volume_ratio": float(np.nanmin(oriented_total / rest_total)),
        "maximum_total_material_volume_ratio": float(np.nanmax(oriented_total / rest_total)),
        "per_frame_min_relative_volume": min_ratio.tolist(),
        "per_frame_max_relative_volume": max_ratio.tolist(),
        "note": "Compression is reported, not automatically rejected; admissible compressibility depends on the chosen constitutive model. Negative initial ordering alone is not inversion.",
    }


def finite_difference_speeds(times, nodes):
    times = np.asarray(times, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    intervals = np.diff(times)
    # A final snapshot can duplicate the last sampling time. Ignore that duplicate
    # only if its geometry is unchanged; otherwise a hidden discontinuity is flagged.
    duplicates = intervals == 0
    bad_duplicates = duplicates & (np.max(np.abs(np.diff(nodes, axis=0)), axis=(1, 2)) > 1e-10)
    valid = intervals > 0
    speed = np.linalg.norm(np.diff(nodes, axis=0)[valid] / intervals[valid, None, None], axis=-1)
    return {
        "status": "pass" if not (intervals < 0).any() and not bad_duplicates.any() and np.isfinite(speed).all() else "fail",
        "max_observed_vertex_speed_m_s": float(speed.max()) if speed.size else None,
        "per_interval_max_observed_speed_m_s": speed.max(axis=1).tolist() if speed.size else [],
        "duplicate_timestamp_changed_geometry_intervals": np.flatnonzero(bad_duplicates).tolist(),
        "note": "Finite-difference average speeds between saved frames, not instantaneous peaks or solver velocity verification.",
    }


def audit_proxy_lag(errors, valid=None, warning_m=0.0005, failure_m=0.002):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim == 1:
        errors = errors[:, None]
    frames = len(errors)
    selected = np.ones(frames, dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(frames, -1).all(1)
    per_frame = errors.reshape(frames, -1).max(1)
    chosen = per_frame[selected]
    if not len(chosen):
        return {"status": "unavailable", "reason": "No valid coupling measurements were recorded."}
    return {
        "status": "fail" if not np.isfinite(chosen).all() or (chosen > failure_m).any() else "pass_with_warning" if (chosen > warning_m).any() else "pass",
        "maximum_proxy_translation_error_m": float(np.nanmax(chosen)),
        "p95_frame_max_proxy_translation_error_m": float(np.nanquantile(chosen, .95)),
        "warning_threshold_m": warning_m,
        "failure_threshold_m": failure_m,
        "valid_frame_count": int(selected.sum()),
        "frames_above_warning": np.flatnonzero(selected & (per_frame > warning_m)).tolist(),
        "frames_above_failure": np.flatnonzero(selected & (per_frame > failure_m)).tolist(),
        "note": "Numerical consistency thresholds, not measured physical safety limits; translation only, rotation needs separately recorded transforms.",
    }


def _find(data, names):
    return next((data[k] for k in names if k in data), None)


def audit_record(path):
    data = np.load(path, allow_pickle=False)
    out = {"source": str(Path(path).resolve()), "scope": "Recorded-frame mechanics audit; no hidden interpolation, no GPU."}
    nodes = _find(data, ["bear_nodes", "bear_volume_nodes"])
    tets = _find(data, ["bear_tetrahedra", "bear_tets"])
    rest = _find(data, ["bear_initial", "bear_rest_nodes", "bear_nodes_initial", "bear_nodes_rest"])
    if nodes is not None and tets is not None and rest is not None:
        out["teddy_tetrahedra"] = audit_tetrahedra(nodes, tets, rest)
    else:
        out["teddy_tetrahedra"] = {"status": "unavailable", "reason": "Needs raw bear_nodes[T,N,3], bear_tetrahedra[K,4], bear_initial[N,3]. Surface-only vertices cannot certify tetra volume."}
    lag = _find(data, ["coupling_proxy_error_m", "proxy_translation_error_m"])
    valid = _find(data, ["coupling_diagnostics_valid", "coupling_valid", "coupling_validity", "coupling_measurement_valid"])
    out["coupling_proxy"] = audit_proxy_lag(lag, valid) if lag is not None else {"status": "unavailable", "reason": "No coupling proxy translation measurements."}
    for key in ["bag", "bear"]:
        if key in data and "time" in data:
            out[key + "_observed_motion"] = finite_difference_speeds(data["time"], data[key])
    if "coupling_forces" in data:
        forces = np.asarray(data["coupling_forces"])
        out["coupling_force"] = {
            "maximum_link_resultant_N": float(np.nanmax(np.linalg.norm(forces, axis=-1))),
            "all_finite": bool(np.isfinite(forces).all()),
            "note": "Proxy reaction wrench, not a direct measurement of individual cloth/jaw contact normal force.",
        }
    if "actuator_forces" in data:
        effort = np.asarray(data["actuator_forces"])
        if "actuator_force_limits" in data:
            limits = np.asarray(data["actuator_force_limits"], dtype=float)
            limit_source = "Recorded per-frame actuator_force_limits; declared controller bound, not independently certified hardware capacity."
        else:
            limits = np.broadcast_to(np.array([87, 87, 87, 87, 12, 12, 12, 8, 8]), effort.shape)
            limit_source = "Legacy trajectory fallback: arm [87,87,87,87,12,12,12] Nm, fingers 8 N each."
        shape_valid = limits.shape == effort.shape
        bounds_valid = shape_valid and np.isfinite(limits).all() and (limits >= 0).all()
        excess = np.abs(effort) - limits if shape_valid else np.full_like(effort, np.inf)
        violating = (~np.isfinite(effort)) | (excess > 1e-4)
        out["actuation"] = {
            "status": "pass" if bounds_valid and not violating.any() else "fail",
            "maximum_abs_effort_per_arm_dof": np.max(np.abs(effort), axis=0).tolist(),
            "limit_source": limit_source,
            "recorded_bounds_shape": list(limits.shape),
            "effort_shape": list(effort.shape),
            "bounds_valid": bool(bounds_valid),
            "minimum_declared_limit_per_arm_dof_Nm_or_N": np.min(limits, axis=0).tolist() if shape_valid else None,
            "maximum_declared_limit_per_arm_dof_Nm_or_N": np.max(limits, axis=0).tolist() if shape_valid else None,
            "maximum_limit_excess_Nm_or_N": float(np.max(excess).clip(min=0)),
            "violating_frame_indices": np.flatnonzero(violating.reshape(len(effort), -1).any(1)).tolist(),
            "note": "Checks the magnitude of recorded commanded efforts against the bound declared for each saved frame. Does not establish sustained thermal capacity or transient contact forces.",
        }
    out["limitations"] = [
        "Does not establish cloth containment, triangle nonintersection, grasp contacts, friction-cone feasibility, or physical parameter identification.",
        "No sampled-frame audit can certify continuous collision freedom or between-frame peak effort.",
        "StableNeoHookean can numerically accommodate inverted elements; solver completion alone is not proof of a physically acceptable teddy.",
    ]
    return out


def self_test():
    rest = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    tets = np.array([[0,1,2,3],[0,2,1,3]])
    positions = np.stack([rest, rest*0.5, rest + [1,2,3]])
    a = audit_tetrahedra(positions, tets, rest)
    assert a["status"] == "pass" and np.isclose(a["minimum_relative_tetra_volume"], .125)
    inverted = rest.copy(); inverted[3,2] = -1
    b = audit_tetrahedra(np.stack([rest,inverted]), tets, rest)
    assert b["status"] == "fail" and b["maximum_inverted_or_zero_tetrahedra_in_one_frame"] == 2
    assert audit_proxy_lag([[0.],[.003]], [False,True])["status"] == "fail"
    speed = finite_difference_speeds([0.,1.], np.stack([rest,rest+[1,0,0]]))
    assert np.isclose(speed["max_observed_vertex_speed_m_s"], 1)
    return {"status": "pass", "cases": ["negative reference orientation", "uniform compression", "rigid translation", "inversion", "proxy lag", "position-derived speed"]}


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else audit_record(args.trajectory)
    text = json.dumps(finite_json(result), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text)
    print(text)

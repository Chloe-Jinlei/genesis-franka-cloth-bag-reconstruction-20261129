#!/usr/bin/env python3
"""Merge recorded checkpoint branches without synthesizing simulation states.

Usage: .venv/bin/python merge_branch.py results/run16 results/run17 --outputdir results/branch_through_lift
The resulting record is a branch of saved simulation states, not a claim that
the manipulation task succeeded. Video contains the exact selected source frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

import numpy as np

STATIC_KEYS = {
    'bag_faces', 'bear_faces', 'bag_rest', 'table_z', 'bear_tetrahedra',
    'bear_initial', 'first_handle_indices', 'second_handle_indices',
    'coupling_link_names',
}
GEOMETRY_KEYS = STATIC_KEYS - {'second_handle_indices'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ranges(indices):
    """Half-open frame ranges, preserving the original source frame indices."""
    if not len(indices):
        return []
    result, start, previous = [], int(indices[0]), int(indices[0])
    for item in indices[1:]:
        item = int(item)
        if item != previous + 1:
            result.append([start, previous + 1])
            start = item
        previous = item
    result.append([start, previous + 1])
    return result


def video_info(path):
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=nb_read_frames,width,height,r_frame_rate,avg_frame_rate',
        '-of', 'json', str(path),
    ], text=True, capture_output=True, check=True)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1:
        raise ValueError(f'{path}: expected one selected video stream')
    return streams[0]


def merge_all_step_J(run_dirs, starts, output, manifest, materials=None):
    """Preserve the previous run's real checkpoint sample at a branch boundary.

    Unlike trajectory frames, the resumed all-step trace begins *after* its
    checkpoint, so prior trace samples at the transition time are retained.
    """
    name = 'all_step_teddy_minimum_J.npy'
    missing = [str(run / name) for run in run_dirs if not (run / name).is_file()]
    summary = {
        'columns': ['simulation_time_s', 'minimum_tetrahedron_determinant_J'],
        'selection_rule': 'For each non-final run retain time <= next branch checkpoint time; retain all final run trace samples. The resumed trace starts one step after the checkpoint, unlike its trajectory, which includes a checkpoint frame.',
        'interpolation': False, 'coverage_warnings': [],
    }
    if missing:
        summary.update(status='not_merged_missing_sources', missing_sources=missing)
        summary['coverage_warnings'].append('A full branch all-step trace was not produced because one or more source traces are missing. No incomplete trace is represented as full coverage.')
        return summary
    traces = []
    for i, (run, entry) in enumerate(zip(run_dirs, manifest['sources'])):
        path = run / name
        a = np.load(path, allow_pickle=False)
        if a.ndim != 2 or a.shape[1] != 2 or not len(a):
            raise ValueError(f'{path}: expected nonempty (samples, 2) [time_s, J] trace')
        if not np.all(np.isfinite(a)) or np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError(f'{path}: nonfinite values or non-increasing/duplicate trace times')
        # Compare using the exact same saved floating-point clock convention.
        # Tiny representational differences at t=step*dt are below 1e-10 s.
        idx = np.flatnonzero(a[:, 0] <= starts[i + 1] + 1e-10) if i + 1 < len(starts) else np.arange(len(a))
        if i and np.any(a[idx, 0] <= starts[i] + 1e-10):
            raise ValueError(f'{path}: resumed trace unexpectedly includes its checkpoint or earlier time; cannot use inclusive previous-run boundary rule without duplicate states')
        traces.append(a[idx])
        entry['all_step_teddy_J'] = {
            'sha256': sha256(path), 'source_samples': len(a),
            'source_time_range_s': [float(a[0, 0]), float(a[-1, 0])],
            'selected_samples': len(idx), 'selected_frame_ranges_half_open': ranges(idx),
            'selected_time_range_s': [float(a[idx[0], 0]), float(a[idx[-1], 0])] if len(idx) else None,
            'minimum_J_selected': float(a[idx, 1].min()) if len(idx) else None,
        }
        if i + 1 < len(starts) and not np.any(np.abs(a[idx, 0] - starts[i + 1]) <= 1e-10):
            summary['coverage_warnings'].append(f'{run.name}: no saved J sample exactly at transition time {starts[i + 1]:.12g} s')
    merged = np.concatenate(traces)
    if not len(merged) or np.any(np.diff(merged[:, 0]) <= 0):
        raise ValueError('Merged all-step J times must be nonempty, unique and strictly increasing')
    dt = None
    if materials and all(m is not None for m in materials):
        values = [m.get('ipc_numerics', {}).get('dt_s') for m in materials]
        if values[0] is not None and all(v == values[0] for v in values):
            dt = float(values[0])
    if dt is not None:
        gap_indices = np.flatnonzero(np.abs(np.diff(merged[:, 0]) - dt) > max(1e-10, dt * 1e-7))
        summary['step_dt_s'] = dt
        summary['nonuniform_intervals'] = [[float(merged[k, 0]), float(merged[k + 1, 0])] for k in gap_indices]
        if len(gap_indices):
            summary['coverage_warnings'].append(f'{len(gap_indices)} intervals differ from the declared simulation timestep; inspect nonuniform_intervals for coverage gaps')
        if abs(float(merged[0, 0]) - (starts[0] + dt)) > 1e-10:
            summary['coverage_warnings'].append('First trace sample does not immediately follow the first branch initial state by one timestep')
    else:
        summary['coverage_warnings'].append('Declared timestep unavailable or inconsistent; strict monotonicity checked, but full per-step coverage cannot be certified')
    trajectory_end = manifest['output']['time_range_s'][1]
    if abs(float(merged[-1, 0]) - trajectory_end) > 1e-10:
        summary['coverage_warnings'].append(f'Trace endpoint {merged[-1, 0]:.12g} s differs from merged trajectory endpoint {trajectory_end:.12g} s')
    target = output / name
    if target.exists():
        raise ValueError(f'Refusing to replace existing all-step trace: {target}')
    np.save(target, merged)
    minimum_i = int(np.argmin(merged[:, 1]))
    summary.update(
        status='written', path=str(target), sha256=sha256(target), samples=len(merged),
        time_range_s=[float(merged[0, 0]), float(merged[-1, 0])],
        minimum_J=float(merged[minimum_i, 1]), minimum_J_time_s=float(merged[minimum_i, 0]),
        nonpositive_J_samples=int(np.count_nonzero(merged[:, 1] <= 0)),
        full_step_coverage_verified=(dt is not None and not summary['coverage_warnings']),
        initial_state_note='The initial state is not a stepped sample; the trace begins after the first simulated timestep.',
    )
    return summary


def merge_video(run_dirs, selected, counts, output, manifest):
    """A video mismatch aborts video production, while retaining valid data."""
    target = output / 'simulation.mp4'
    if target.exists():
        raise ValueError(f'Refusing to replace existing video: {target}')
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('ffmpeg and ffprobe are required for frame-count validation')
    infos = []
    for run, count, entry in zip(run_dirs, counts, manifest['sources']):
        path = run / 'simulation.mp4'
        if not path.is_file():
            raise ValueError(f'Missing source video: {path}')
        entry['video_sha256'] = sha256(path)
        info = video_info(path)
        entry['source_video'] = info
        if int(info.get('nb_read_frames', -1)) != count:
            raise ValueError(f'{run.name}: decoded video frame count {info.get("nb_read_frames")} differs from trajectory records {count}; no video produced')
        infos.append(info)
    sizes = {(i['width'], i['height']) for i in infos}
    if len(sizes) != 1:
        raise ValueError(f'Video dimensions differ: {sizes}')
    pieces = []
    with tempfile.TemporaryDirectory(prefix='branch_video_', dir=output) as tmp:
        tmp = Path(tmp)
        for source_i, (run, indices) in enumerate(zip(run_dirs, selected)):
            for start, stop in ranges(indices):
                piece = tmp / f'part_{len(pieces):04d}.mp4'
                subprocess.run([
                    'ffmpeg', '-v', 'error', '-nostdin', '-i', str(run / 'simulation.mp4'),
                    '-an', '-vf', f'trim=start_frame={start}:end_frame={stop},settb=1/25,setpts=N',
                    '-fps_mode', 'passthrough', '-enc_time_base', '1:25', '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(piece),
                ], check=True)
                pieces.append(piece)
        # All generated filenames are controlled and contain no quote characters.
        concat_file = tmp / 'concat.txt'
        concat_file.write_text(''.join(f"file '{p.name}'\n" for p in pieces))
        pending = tmp / 'complete.mp4'
        subprocess.run([
            'ffmpeg', '-v', 'error', '-nostdin', '-f', 'concat', '-safe', '1',
            '-i', str(concat_file), '-an', '-c', 'copy', '-movflags', '+faststart', str(pending),
        ], check=True)
        info = video_info(pending)
        expected = sum(len(x) for x in selected)
        if int(info['nb_read_frames']) != expected:
            raise ValueError(f'Merged video has {info["nb_read_frames"]} frames; expected {expected}')
        numerator, denominator = map(int, info['avg_frame_rate'].split('/'))
        if numerator != 25 * denominator:
            raise ValueError(f'Merged video frame rate is {info["avg_frame_rate"]}; expected 25 fps')
        pending.replace(target)
    return {
        'status': 'written', 'path': str(target), 'sha256': sha256(target),
        'frames': expected, 'fps': 25, 'interpolation': False,
        'method': 'Decode each selected original frame range; reset presentation timestamps to 25 fps; concatenate. H.264 re-encoding changes compression only.',
        'timing_note': 'Frame order follows saved simulation time. A checkpoint boundary can have a shorter simulation interval; video is an explicit constant-25-fps record, without time interpolation.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    parser.add_argument('--outputdir', required=True, type=Path)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    runs = [p.resolve() for p in args.run_dirs]
    output = args.outputdir.resolve()
    if output in runs:
        raise ValueError('Output directory must be separate from every input run')
    if (output / 'trajectory.npz').exists() or (output / 'branch_sources.json').exists():
        raise ValueError('Refusing to overwrite an existing branch record')
    data = []
    for run in runs:
        with np.load(run / 'trajectory.npz', allow_pickle=False) as f:
            data.append({k: f[k] for k in f.files})
    key_set = set(data[0])
    for run, d in zip(runs, data):
        if set(d) != key_set:
            raise ValueError(f'{run}: trajectory field set differs')
        t = d['time']
        if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError(f'{run}: source times must be finite, unique and strictly increasing')
    counts = [len(d['time']) for d in data]
    frame_keys = {k for k in key_set - STATIC_KEYS if data[0][k].ndim and data[0][k].shape[0] == counts[0]}
    static_keys = key_set - frame_keys
    if not GEOMETRY_KEYS <= static_keys:
        raise ValueError(f'Missing required constant geometry: {GEOMETRY_KEYS - static_keys}')
    for k in frame_keys:
        shape = data[0][k].shape[1:]
        for run, d, count in zip(runs, data, counts):
            if d[k].shape != (count,) + shape:
                raise ValueError(f'{run}: per-frame field {k} shape differs')
    for k in static_keys - {'second_handle_indices'}:
        for run, d in zip(runs[1:], data[1:]):
            identical = np.array_equal(data[0][k], d[k], equal_nan=True) if data[0][k].dtype.kind in 'fc' else np.array_equal(data[0][k], d[k])
            if not identical:
                raise ValueError(f'{run}: constant field {k} differs')
    material_fields = ['tensile_E_Pa', 'poisson_parameter', 'density_kg_m3', 'shear_coefficient_N_m', 'bending_kappa_N_m', 'friction_mu', 'physical_thickness_m', 'teddy', 'ipc_numerics']
    materials = []
    for run in runs:
        path = run / 'material_hypothesis.json'
        materials.append(json.loads(path.read_text()) if path.exists() else None)
    if all(m is not None for m in materials):
        for k in material_fields:
            if any(m.get(k) != materials[0].get(k) for m in materials[1:]):
                raise ValueError(f'Physical/numerical material constant {k} differs between sources')
    starts = [float(d['time'][0]) for d in data]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError('Ordered branches must have strictly increasing start times')
    selected = [np.flatnonzero(d['time'] < starts[i + 1]) if i + 1 < len(data) else np.arange(len(d['time'])) for i, d in enumerate(data)]
    merged = {k: np.concatenate([d[k][idx] for d, idx in zip(data, selected)]) for k in frame_keys}
    if np.any(np.diff(merged['time']) <= 0):
        raise ValueError('Merged times are not unique and strictly increasing')
    merged.update({k: data[-1][k] if k == 'second_handle_indices' else data[0][k] for k in static_keys})
    manifest = {
        'format_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'record_type': 'checkpoint_restored_simulation_branch',
        'task_success_claimed': False,
        'scope': 'Exact saved states selected from ordered runs; this utility does not certify checkpoint continuity or physical task success.',
        'selection_rule': 'For each non-final run keep time < next run first time; keep all final run frames.',
        'interpolation': False, 'per_frame_fields': sorted(frame_keys),
        'constant_fields_validated_identical': sorted(static_keys - {'second_handle_indices'}),
        'second_handle_indices_source': str(runs[-1]),
        'physical_constants_check': 'matching available material_hypothesis fields' if all(m is not None for m in materials) else 'material metadata missing in one or more sources; NPZ constants checked',
        'sources': [],
    }
    for run, d, idx in zip(runs, data, selected):
        source_hashes = {str(p.relative_to(run)): sha256(p) for p in sorted((run / 'source').glob('*.py'))}
        entry = {'run_dir': str(run), 'trajectory_sha256': sha256(run / 'trajectory.npz'),
                 'source_code_sha256': source_hashes, 'source_records': len(d['time']),
                 'source_time_range_s': [float(d['time'][0]), float(d['time'][-1])],
                 'selected_frame_indices': idx.tolist(), 'selected_frame_ranges_half_open': ranges(idx),
                 'selected_records': len(idx), 'selected_time_range_s': [float(d['time'][idx[0]]), float(d['time'][idx[-1]])] if len(idx) else None}
        for name in ['run_summary.json', 'material_hypothesis.json']:
            p = run / name
            if p.exists():
                entry[name.replace('.json', '')] = json.loads(p.read_text()) if name == 'run_summary.json' else {'sha256': sha256(p)}
        manifest['sources'].append(entry)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'trajectory.npz', **merged)
    manifest['output'] = {'trajectory_sha256': sha256(output / 'trajectory.npz'), 'records': len(merged['time']), 'time_range_s': [float(merged['time'][0]), float(merged['time'][-1])]}
    manifest['all_step_teddy_J'] = merge_all_step_J(runs, starts, output, manifest, materials)
    if args.no_video:
        manifest['video'] = {'status': 'not_requested'}
    else:
        try:
            manifest['video'] = merge_video(runs, selected, counts, output, manifest)
        except (ValueError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
            manifest['video'] = {'status': 'aborted', 'reason': str(exc)}
    (output / 'branch_sources.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'outputdir': str(output), 'records': len(merged['time']), 'video': manifest['video']}, indent=2))
    if manifest['video']['status'] == 'aborted':
        raise SystemExit(2)


if __name__ == '__main__':
    main()

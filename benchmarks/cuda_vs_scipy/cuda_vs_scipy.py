"""Paired public-solver CUDA versus SciPy ARPACK benchmark of FEM and sibling FDFD.

Run using FEM's CUDA-enabled Python. GPU jobs must run sequentially. Results are
checkpointed after each sample. CPU/GPU use identical meshes and tolerances;
production Krylov defaults are retained except ncv=96 for FDFD periodic 2D
and FEM periodic 3D, which expose that control through their public APIs.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from statistics import median
import sys
from time import perf_counter
import traceback
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cupy as cp
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:
    threadpool_limits = None

import fem
from benchmarks.cuda_vs_scipy._measure import instrument
from benchmarks.gpu_waveguide_2d.gpu_waveguide_2d import make_solver as fem_waveguide
from benchmarks.gpu_periodic_3d.gpu_periodic_3d import make_solver as fem_periodic_3d


def configurations():
    rows = []
    for package in ('FEM', 'FDFD'):
        wave_sizes = (48, 96, 160, 256) if package == 'FEM' else (64, 128, 256, 384)
        periodic_sizes = (48, 96, 160, 320, 512) if package == 'FEM' else (64, 128, 256, 384)
        for family, sizes in (('waveguide_2d', wave_sizes), ('periodic_2d', periodic_sizes)):
            for size in sizes:
                rows.append(dict(package=package, family=family, case='pec', size=size))
            for size in sizes[1:3]:
                rows.append(dict(package=package, family=family, case='pec_lossy', size=size))
        if package == 'FEM':
            for size in (96, 160):
                rows.append(dict(package=package, family='waveguide_2d', case='pec_sibc_lossy', size=size))
        rows.append(dict(package=package, family='periodic_2d', case='dielectric_insert',
                         size=320 if package == 'FEM' else 256))
    for size in (1.6, .9, .6):
        rows.append(dict(package='FEM', family='periodic_3d', case='iris_pec', size=size))
    rows.append(dict(package='FEM', family='periodic_3d', case='iris_lossy', size=.9))
    for row in rows:
        row['id'] = '_'.join(str(row[k]) for k in ('package', 'family', 'case', 'size'))
    return rows


def make_problem(config):
    package, family, case, size = (config[k] for k in ('package', 'family', 'case', 'size'))
    if package == 'FDFD':
        import fdfd
    eps = 2.0 - .02j if 'lossy' in case else 1.
    if package == 'FEM' and family == 'waveguide_2d':
        solver, guess, assembly = fem_waveguide(case, size, 1)
        return solver, guess, assembly
    if family == 'periodic_3d':
        return fem_periodic_3d(case, size)
    started = perf_counter()
    if family == 'periodic_2d':
        if package == 'FEM':
            solver = fem.PeriodicModeSolver2D(frequency=10e9, x_range=.02, z_range=.01,
                polarization='TE', background_material=fem.Material(epsilon=eps))
            if case == 'dielectric_insert':
                solver.add_rectangle(x_range=(.006,.014), z_range=(.004,.006),
                    material=fem.Material(epsilon=4.-.04j))
            solver.mesh(resolution=(size+1, size//2+1))
        else:
            solver = fdfd.PeriodicModeSolver2D(frequency=10e9, x_range=(0., .02), z_range=(0., .01),
                background_material=fdfd.Material(name='fill', epsilon=eps))
            if case == 'dielectric_insert':
                solver.add_rectangle(x_range=(.006,.014), z_range=(.004,.006),
                    material=fdfd.Material(name='insert', epsilon=4.-.04j))
            solver.mesh(resolution=(size, size//2), subpixels=1)
        guess = complex(np.sqrt(eps-(scipy.constants.c/(2*10e9*.02))**2))-.025
        if case == 'dielectric_insert':
            guess = .85-.005j
    else:
        nx, ny = size, size//2
        dx, dy = 1./nx, .5/ny
        outer = ((-dx, 1.+dx), (-dy, .5+dy))
        solver = fdfd.ModeSolver2D(frequency=scipy.constants.c, x_range=outer[0], y_range=outer[1],
            background_material=fdfd.Material(name='fill', epsilon=eps))
        solver.add_geometry(shape=fdfd.shapes.Difference(shape=fdfd.shapes.Rectangle(bounds=outer),
            tool=fdfd.shapes.Rectangle(bounds=((0., 1.), (0., .5)))), material=fdfd.materials.PEC)
        solver.mesh(resolution=(nx+2, ny+2), subpixels=1)
        guess = complex(np.sqrt(eps-.25))-.025
    return solver, guess, perf_counter()-started


def run_solve(solver, guess, config, backend, modes, tol):
    fem_case = config['package'] == 'FEM'
    family = config['family']
    gpu = backend == 'gpu'
    if fem_case:
        request = 'cuda-resident' if gpu else 'scipy'
        options = dict(backend=request, num_modes=modes, neff_guess=guess,
            max_refinements=0, dense_linearization_limit=4, eigensolver_tolerance=tol,
            residual_tolerance=1e-8)
        if family == 'waveguide_2d':
            options.update(divergence_tolerance=1e-6)
        else:
            options.update(eigensolver='sparse')
        if family == 'periodic_3d':
            options.update(ncv=96, divergence_tolerance=1e-3)
    else:
        request = 'cuda' if gpu else 'cpu'
        options = dict(device=request, method='arpack', num_modes=modes, guess=guess, tol=tol)
        if family == 'periodic_2d':
            options.update(polarization='TE', ncv=96)
    with instrument(config, backend) as stages:
        result = solver.solve(**options)
    if fem_case:
        stages.update(dofs=solver.system.ndofs, eigen_dimension=2*solver.system.ndofs,
            nnz=sum(a.nnz for a in (solver.system.A0, solver.system.A1, solver.system.A2)))
        actual = result.solve_info['backend']
        expected = 'sparse-shift-invert'
        if gpu:
            expected = ('cuda-resident-refined-arnoldi' if family == 'periodic_3d'
                        else 'cudss-shift-invert')
        methods = {mode.metadata['eigensolver'] for mode in result}
        if actual != backend or methods != {expected}:
            raise RuntimeError(f'{request} expected {backend}/{expected}, got {actual}/{methods}')
        method = methods.pop()
        residuals = [mode.residual for mode in result]
    else:
        actual = result.info.device
        method = result.info.method
        expected = 'cuda-refined' if gpu else 'arpack'
        if actual != request or method != expected:
            raise RuntimeError(f'Expected {request}/{expected}, got {actual}/{method}')
        residuals = result.info.residuals
    neff = np.asarray(result.neff)
    if len(neff) != modes or not np.isfinite(neff).all():
        raise RuntimeError(f'Expected {modes} finite effective indices, got {neff}')
    residual = float(np.max(residuals))
    if not np.isfinite(residual) or residual > 1e-8:
        raise RuntimeError(f'Invalid residual {residual}')
    if stages['eigen_seconds'] <= 0:
        raise RuntimeError('Missing eigenvalue timing')
    return dict(backend=backend, requested_backend=request, actual_backend=actual,
        method=method, **stages, residual=residual, neff=[[v.real, v.imag] for v in neff])


def source_revision(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_digest(*directories):
    """Include local edits in the checkpoint identity, even before a commit."""
    digest = sha256()
    for directory in directories:
        for path in sorted(directory.rglob('*.py')):
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/benchmarks/cuda_vs_scipy')
    parser.add_argument('--fem-only', action='store_true', help='Skip FDFD and its checkout entirely')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--modes', type=int, default=1)
    parser.add_argument('--tolerance', type=float, default=1e-9)
    args = parser.parse_args()
    if min(args.repeats, args.modes) < 1 or not 0 < args.tolerance < 1:
        parser.error('Use positive repeats and modes and a tolerance in (0, 1)')
    configs = [row for row in configurations() if not args.fem_only or row['package'] == 'FEM']
    if args.ids:
        unknown = set(args.ids) - {row['id'] for row in configs}
        if unknown:
            parser.error(f'Unavailable case IDs: {sorted(unknown)}')
        configs = [row for row in configs if row['id'] in args.ids]
    use_fdfd = any(row['package'] == 'FDFD' for row in configs)
    revisions = {'FEM': source_revision(ROOT)}
    sources = [ROOT/'src/fem', ROOT/'benchmarks/cuda_vs_scipy', ROOT/'benchmarks/gpu_periodic_3d',
               ROOT/'benchmarks/gpu_waveguide_2d']
    fdfd_version = None
    if use_fdfd:
        sibling = ROOT.parent / 'FDFD'
        if not (sibling/'src/fdfd').is_dir():
            parser.error('Sibling FDFD checkout missing. Use --fem-only to benchmark FEM independently.')
        sys.path.insert(0, str(sibling/'src'))
        from fdfd.core.eigs import check_eigen_device
        fdfd_version = tomllib.loads((sibling/'pyproject.toml').read_text())['project']['version']
        revisions['FDFD'] = source_revision(sibling)
        sources.append(sibling/'src/fdfd')
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    protocol = dict(version=2, source_commits=revisions, source_digest=source_digest(*sources),
        repeats=args.repeats, threadpoolctl=threadpool_limits is not None,
        modes=args.modes, tolerance=args.tolerance, cpu=platform.processor(),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        cupy=cp.__version__, fem=fem.__version__, fdfd=fdfd_version,
        gpu=props['name'].decode(), gpu_vram=int(props['totalGlobalMem']),
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion())
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output/'results.json'
    state = (json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists()
             else dict(protocol=protocol, results=[], failures=[]))
    if state.get('protocol') != protocol:
        parser.error('Incompatible checkpoint. Choose a new output directory.')
    completed = {case['id'] for case in state['results']}
    configs = [config for config in configs if config['id'] not in completed]
    if not configs:
        print('All requested cases are already complete.')
        return

    def save():
        temp = state_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temp.replace(state_path)

    from fem.common.linalg import resolve_eigen_backend
    started = perf_counter()
    if resolve_eigen_backend('scipy') != 'cpu' or resolve_eigen_backend('cuda-resident') != 'gpu':
        raise RuntimeError('The paired benchmark requires SciPy and resident CUDA')
    if use_fdfd and check_eigen_device('cuda') != 'cuda':
        raise RuntimeError('FDFD did not select CUDA')
    environment = dict(**protocol, date_utc=datetime.now(timezone.utc).date().isoformat(),
        runtime_probe_seconds=perf_counter()-started, methodology=__doc__,
        timings='The unrefined public solve includes the eigen stage and recovery. '
            'Eigen times include a fresh factorization and iteration. '
            'Explicit CuPy array transfer observations overlap enclosing stages. '
            'RSS is the process lifetime peak. Device usage is sampled at stage boundaries.')
    failed = []
    with threadpool_limits(limits=1) if threadpool_limits else nullcontext():
        environment['threadpools'] = threadpool_info() if threadpool_limits else None
        (args.output/'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
        for config in configs:
            print(f"START {config['id']}", flush=True)
            samples = []
            first = []
            solver = None
            try:
                solver, guess, assembly = make_problem(config)
                for backend in ('cpu', 'gpu'):
                    row = run_solve(solver, guess, config, backend, args.modes, args.tolerance)
                    first.append(row)
                    state['in_progress'] = dict(config=config, assembly_seconds=assembly, first=first, samples=samples)
                    save()
                    print(f"  first {backend}: {row['public_seconds']:.3f}s eigen {row['eigen_seconds']:.3f}s DOF {row['dofs']}", flush=True)
                for repeat in range(args.repeats):
                    for backend in (('cpu', 'gpu') if repeat % 2 == 0 else ('gpu', 'cpu')):
                        row = run_solve(solver, guess, config, backend, args.modes, args.tolerance)
                        samples.append(dict(repeat=repeat, **row))
                        save()
                        print(f"  repeat {repeat+1} {backend}: {row['public_seconds']:.3f}s eigen {row['eigen_seconds']:.3f}s", flush=True)
                references = [np.asarray([complex(*v) for v in row['neff']]) for row in first+samples]
                differences = []
                for candidate in references[1:]:
                    cost = abs(references[0][:, None]-candidate[None, :])
                    left, right = linear_sum_assignment(cost)
                    differences.append(float(max(cost[left,right]/np.maximum(abs(references[0][left]),1e-12))))
                if max(differences) >= 1e-6:
                    raise RuntimeError(f'Effective indices differ by {max(differences):g} relative')
                times = {b: {k: median(r[k] for r in samples if r['backend'] == b)
                         for k in ('public_seconds','eigen_seconds')} for b in ('cpu','gpu')}
                summary = dict(**config, dofs=first[0]['dofs'], eigen_dimension=first[0]['eigen_dimension'],
                    assembly_seconds=assembly, cpu_seconds=times['cpu']['public_seconds'],
                    gpu_seconds=times['gpu']['public_seconds'], cpu_eigen_seconds=times['cpu']['eigen_seconds'],
                    gpu_eigen_seconds=times['gpu']['eigen_seconds'],
                    speedup=times['cpu']['public_seconds']/times['gpu']['public_seconds'],
                    eigen_speedup=times['cpu']['eigen_seconds']/times['gpu']['eigen_seconds'],
                    total_speedup=(assembly+first[0]['public_seconds'])/(assembly+first[1]['public_seconds']),
                    mesh_plus_warm_solve_speedup=(assembly+times['cpu']['public_seconds'])/(assembly+times['gpu']['public_seconds']),
                    first_solve_speedup=first[0]['public_seconds']/first[1]['public_seconds'],
                    max_relative_neff_difference=max(differences), max_residual=max(r['residual'] for r in first+samples),
                    first=first, samples=samples)
                for initial in first:
                    backend = initial['backend']
                    summary[backend + '_method'] = initial['method']
                    for key in ('factor_seconds', 'iteration_seconds', 'prepare_seconds',
                                'recovery_and_control_seconds', 'upload_seconds', 'download_seconds',
                                'upload_bytes', 'download_bytes', 'process_peak_bytes', 'sampled_peak_device_bytes'):
                        values = [r[key] for r in samples if r['backend'] == backend and r.get(key) is not None]
                        aggregate = max if 'peak' in key else median
                        summary[backend + '_' + key] = aggregate(values) if values else None
                state['results'].append(summary)
                state.pop('in_progress', None)
                save()
                print(f"DONE {config['id']}: public {summary['speedup']:.2f}x eigen {summary['eigen_speedup']:.2f}x", flush=True)
            except Exception:
                failed.append(config['id'])
                state.pop('in_progress', None)
                state['failures'].append(dict(config=config, traceback=traceback.format_exc(), first=first, samples=samples))
                save()
                print(traceback.format_exc(), flush=True)
            del solver
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
    if failed:
        raise SystemExit(f'Failed benchmark cases: {failed}')


if __name__ == '__main__':
    main()

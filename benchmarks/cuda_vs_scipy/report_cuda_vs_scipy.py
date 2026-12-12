"""Render measured CUDA versus SciPy solver results as CSV, PNG, and HTML."""
import argparse
import csv
import html
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    state = json.loads((args.directory/'results.json').read_text())
    env = json.loads((args.directory/'environment.json').read_text())
    for r in state['results']:
        # Include resident geometry preparation in a fresh-mesh total. Retain
        # the separate mesh-plus-warm arithmetic for historical comparisons.
        assembly = r['assembly_seconds']
        r['mesh_plus_warm_solve_speedup'] = (assembly+r['cpu_seconds'])/(assembly+r['gpu_seconds'])
        r['total_speedup'] = (assembly+r['first'][0]['public_seconds'])/(assembly+r['first'][1]['public_seconds'])
    results = sorted(state['results'], key=lambda r: (
        r['package'] != 'FEM', ('waveguide_2d','periodic_2d','periodic_3d').index(r['family']),
        r['case'] not in ('pec','iris_pec'), r['case'], r['dofs']))
    if not results:
        raise RuntimeError('No completed benchmark cases')
    fields = [k for k in results[0] if k not in ('first','samples')]
    with (args.directory/'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in results)
    families = list(dict.fromkeys(r['family'] for r in results))
    figure = Figure(figsize=(4.5 * len(families), 4.3))
    axes = figure.subplots(1, len(families), squeeze=False)[0]
    for ax, family in zip(axes, families, strict=True):
        groups = sorted({(r['package'], r['case']) for r in results if r['family'] == family})
        for package, case in groups:
            selected = [r for r in results if (r['family'], r['package'], r['case']) == (family, package, case)]
            dofs = [r['dofs'] for r in selected]
            line, = ax.plot(dofs, [r['speedup'] for r in selected], 'o-', label=f'{package} {case} public')
            ax.plot(dofs, [r['eigen_speedup'] for r in selected], 's--', color=line.get_color(),
                    label=f'{package} {case} eigen')
        ax.axhline(1, color='#666', linestyle=':', label='CPU / GPU = 1')
        ax.set(xscale='log', yscale='log', xlabel='Physical / reduced DOF', ylabel='CPU time / GPU time',
               title=family.replace('_',' ').title())
        ax.grid(alpha=.2)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.directory/'speedup.png', dpi=160)
    body = []
    for r in results:
        cells = [r['package'], r['family'].replace('_',' '), r['case'], f"{r['dofs']:,}",
            f"{r['eigen_dimension']:,}", f"{r['cpu_eigen_seconds']:.4f}", f"{r['gpu_eigen_seconds']:.4f}",
            f"{r['eigen_speedup']:.2f}×", f"{r['cpu_seconds']:.4f}", f"{r['gpu_seconds']:.4f}",
            f"{r['speedup']:.2f}×", f"{r['total_speedup']:.2f}×", f"{r['max_relative_neff_difference']:.1e}"]
        body.append('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in cells)+'</tr>')
    stages = []
    for r in results:
        if 'cpu_method' not in r:
            continue
        for backend in ('cpu', 'gpu'):
            cells = [r['id'], backend.upper(), r[backend + '_method']]
            for key in ('prepare_seconds', 'factor_seconds', 'iteration_seconds',
                        'recovery_and_control_seconds', 'upload_seconds', 'download_seconds',
                        'process_peak_bytes', 'sampled_peak_device_bytes'):
                value = r[backend + '_' + key]
                if value is None:
                    cells.append('—')
                elif key.endswith('_bytes'):
                    cells.append(f'{value / 2**20:,.1f}')
                else:
                    cells.append(f'{value:.5f}')
            stages.append('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in cells)+'</tr>')
    stage_table = ''
    if stages:
        headers = ('Case', 'Device', 'Method', 'Prepare', 'Factor', 'Iterate', 'Recovery + control',
                   'Upload', 'Download', 'Peak RSS (MiB)', 'Sampled VRAM (MiB)')
        stage_table = f"""<h2>Warm stage times in seconds and observed memory</h2>
<table><thead><tr>{''.join('<th>'+h+'</th>' for h in headers)}</tr></thead>
<tbody>{''.join(stages)}</tbody></table>
<p>Explicit CuPy array transfer times overlap the enclosing stages. Peak RSS covers the process
since launch. VRAM samples cover the entire device at solve and stage boundaries. Short-lived
peaks may be missed. A dash means no measurement was made.</p>"""
    max_error = max(r['max_relative_neff_difference'] for r in results)
    max_residual = max(r['max_residual'] for r in results)
    first_3d = ''.join('<tr>'+''.join('<td>'+c+'</td>' for c in (
        r['case'], f"{r['dofs']:,}", f"{r['first'][0]['public_seconds']:.3f}",
        f"{r['first'][1]['public_seconds']:.3f}", f"{r['first_solve_speedup']:.2f}×"))+'</tr>'
        for r in results if r['family']=='periodic_3d')
    failures = ''.join('<li>'+html.escape(f['config']['id'])+': '+html.escape(f['traceback'].splitlines()[-1])+'</li>'
                       for f in state['failures'] if not any(r['id']==f['config']['id'] for r in results))
    first_table = ''
    if first_3d:
        first_table = f"""<h2>First solve on each FEM 3D mesh</h2>
<p>The first CUDA solve includes initial resident geometry preparation following runtime probes.</p>
<table><thead><tr><th>Case</th><th>DOF</th><th>CPU public (s)</th><th>GPU public (s)</th>
<th>First-mesh solve speedup</th></tr></thead><tbody>{first_3d}</tbody></table>"""
    report = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>CUDA vs SciPy benchmark</title>
<style>body{{font:15px system-ui;margin:35px auto;max-width:1550px;padding:0 22px;color:#203040}}
h1{{font-size:30px}}table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{padding:9px 7px;border-bottom:1px solid #d6dee5;text-align:right}}th{{background:#edf3f8}}
td:nth-child(-n+3){{text-align:left}}img{{width:100%;max-width:1400px}}.note{{background:#edf3f8;padding:16px}}
a{{color:#2367ae}}</style><h1>CUDA resident solvers versus SciPy eigs</h1>
<p>{html.escape(env.get('date_utc', ''))} · {html.escape(env['cpu'])} · {html.escape(env['gpu'])}
({env['gpu_vram'] / 2**30:.1f} GiB) · single-thread BLAS/OpenMP · Python {env['python']}
· SciPy {env['scipy']} · CuPy {env['cupy']}</p>
<p class="note">Speedup equals CPU time divided by GPU time. A value above 1 means CUDA is faster.
Each pair uses the same assembled problem and requests {env['modes']} mode(s) at tolerance {env['tolerance']:g}.
Medians cover {env['repeats']} alternating pairs after a separate first solve per backend and mesh.</p>
<img src="speedup.png" alt="Measured GPU speedup versus degrees of freedom">
<p>{len(results)} validated configurations. Maximum relative CPU/GPU effective-index difference
{max_error:.2e}. Maximum returned-mode residual {max_residual:.2e}.</p>
<table><thead><tr>{''.join('<th>'+s+'</th>' for s in ('Project','Problem','Material case','DOF','Eigenproblem size',
'CPU eigen (s)','GPU eigen (s)','Eigen speedup','CPU public (s)','GPU public (s)','Public speedup',
'New mesh + first solve speedup','Max neff difference'))}</tr></thead><tbody>{''.join(body)}</tbody></table>
{stage_table}{first_table}
<h2>Timing boundaries</h2>
<p>The eigenvalue stage includes fresh sparse factorization, iteration, Ritz work and eigenpair export.
FEM 3D also includes its GPU polynomial residual check. Public solve times include filtering,
field reconstruction, normalization, error estimation and result export. The new mesh comparison
adds assembly once to each first solve. Warm repeats can reuse static geometry. Each solve uses
a fresh factorization and no adaptive refinement.</p>
<p>Waveguide Krylov settings use production defaults. The two backends can use different subspace
sizes. FEM periodic 3D uses ncv=96 on both backends. The FEM quadratic pencil has twice the field DOF.</p>
{('<p>FDFD periodic 2D uses ncv=96. FDFD assembles matrices within each public solve and includes the original-pencil check in eigen time.</p>') if env.get('fdfd') else ''}
{('<h2>Unresolved cases</h2><ul>'+failures+'</ul>') if failures else ''}
<p><a href="summary.csv">Summary CSV</a> · <a href="results.json">Raw paired timings and eigenvalues</a>
· <a href="environment.json">Environment and verified thread pools</a></p></html>'''
    (args.directory/'report.html').write_text(report, encoding='utf-8')
    print(args.directory/'report.html')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Training-only model comparison and measurement-noise sensitivity. Never reads datatest2.txt.

For each model it runs
  1. a full fit on both fitting files (Task 1 parameters, identifiability, Task 3), and
  2. a chronological validation fit (train before --validation-start, predict the rest of
     the fitting files: open-loop coverage, forecast horizons, one-step log score),
then repeats both with sigma_y FIXED at each --sigma-y value (sensitivity runs use only the
primary Task 3 scenario to save time), and finally calls compare_runs.py.

Examples
  python experiments.py --engine laplace                              # all runs; minutes with Numba
  python experiments.py --engine nuts --sigma-y                       # NUTS, two models, no sigma_y sweep
  python experiments.py --engine nuts --models daily-split --sigma-y 5 30
"""
import argparse, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--engine', choices=['laplace', 'nuts'], default='laplace')
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--output-root', type=Path, default=Path('results/experiments'))
    p.add_argument('--models', nargs='+', default=['daily', 'daily-split'])
    p.add_argument('--sigma-y', type=float, nargs='*', default=[1., 5., 15., 30.], help='fixed measurement-noise sd values (ppm); empty = none')
    p.add_argument('--draws', type=int, default=1000); p.add_argument('--tune', type=int, default=1000); p.add_argument('--chains', type=int, default=4)
    p.add_argument('--predictive-draws', type=int, default=500); p.add_argument('--sensitivity-predictive-draws', type=int, default=300)
    p.add_argument('--check-draws', type=int, default=200); p.add_argument('--validation-start', default='2015-02-09')
    p.add_argument('--jobs', type=int, default=1, help='parallel runs (keep 1 for NUTS unless you have spare cores)')
    p.add_argument('--allow-poor-diagnostics', action='store_true'); p.add_argument('--skip-existing', action='store_true')
    a = p.parse_args()
    root = a.output_root; root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for model in a.models:
        common = [sys.executable, 'run.py', '--data-dir', str(a.data_dir), '--engine', a.engine, '--model', model,
                  '--draws', str(a.draws), '--tune', str(a.tune), '--chains', str(a.chains), '--check-draws', str(a.check_draws),
                  '--validation-start', a.validation_start]
        if a.allow_poor_diagnostics: common.append('--allow-poor-diagnostics')
        main_ = common + ['--predictive-draws', str(a.predictive_draws)]
        jobs += [(root / f'{model}_full', main_ + ['--stage', 'fit']), (root / f'{model}_validate', main_ + ['--stage', 'validate'])]
        for s in a.sigma_y:
            sens = common + ['--fixed-sigma-y', f'{s:g}', '--predictive-draws', str(a.sensitivity_predictive_draws), '--ratios', '1', '--high-bias', '0']
            jobs += [(root / f'{model}_sy{s:g}_full', sens + ['--stage', 'fit']), (root / f'{model}_sy{s:g}_validate', sens + ['--stage', 'validate'])]

    def run(job):
        out, cmd = job
        if a.skip_existing and (out / 'manifest.json').exists(): return out, 0, 0.
        t0 = time.time()
        with open(str(out) + '.log', 'w') as log:
            code = subprocess.run(cmd + ['--output', str(out)], stdout=log, stderr=subprocess.STDOUT).returncode
        print(f'{"ok  " if code == 0 else "FAIL"} {out.name} ({time.time() - t0:.0f}s)', flush=True)
        return out, code, time.time() - t0

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        results = list(ex.map(run, jobs))
    failed = [str(o) for o, c, _ in results if c != 0]
    if failed: print('Failed runs (see .log files):', *failed, sep='\n  ')
    done = [str(o) for o, c, _ in results if c == 0]
    if done:
        subprocess.run([sys.executable, 'compare_runs.py', *done, '--output', str(root / 'comparison')], check=False)
    sys.exit(1 if failed else 0)


if __name__ == '__main__': main()

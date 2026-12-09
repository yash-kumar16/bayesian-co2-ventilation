#!/usr/bin/env python3
"""Reproduce the report's physical model, sensitivities, validation and ridge benchmark."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--output', type=Path, default=ROOT/'results'/'final')
    a = p.parse_args()
    data, out = a.data_dir.resolve(), a.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error('Choose a fresh output directory to avoid overwriting previous fits.')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('datatest.txt', 'datatraining.txt', 'datatest2.txt'):
        if not (data/name).is_file():
            p.error(f'Missing data file: {data/name}')
    def call(script, *args):
        cmd = [sys.executable, str(ROOT/script), *map(str,args)]
        print('\n>>>', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    def fit(folder, model, stage='fit', keep=True, centred=False, draws=2000, skip=False):
        opts = ['--data-dir',data,'--output',out/folder,'--stage',stage,'--model',model,
                '--engine','nuts','--draws','1000','--chains','4','--tune','1500' if centred else '1000',
                '--target-accept','0.97' if centred else '0.93','--seed','3924',
                '--predictive-draws',str(draws),'--check-draws','200','--grid-step','0.1']
        if keep: opts += ['--keep-suspects']
        if centred: opts += ['--centred-daily']
        if skip: opts += ['--skip-counterfactual']
        call('run.py', *opts)
        diag=json.loads((out/folder/'sampler_diagnostics.json').read_text())
        if not diag['passes_screen']:
            raise RuntimeError(f'{folder}: sampler diagnostics failed; inspect before interpreting results.')
    # All physical fitting and model comparison precede the third-file prediction.
    fit('validation_shared','daily',stage='validate',centred=True,draws=1000)
    fit('validation_split','daily-split',stage='validate',centred=True,draws=1000)
    fit('primary','daily-split')
    fit('masked_sensitivity','daily-split',keep=False,skip=True)
    fit('shared_sensitivity','daily',centred=True,skip=True)
    for folder in ('masked_sensitivity','shared_sensitivity'):
        call('run.py','--data-dir',data,'--stage','counterfactual','--output',out/folder,
             '--predictive-draws',2000,'--grid-step',0.01,'--seed',3924)
    call('compare_runs.py',out/'primary',out/'masked_sensitivity',out/'shared_sensitivity',
         out/'validation_shared',out/'validation_split','--output',out/'comparison')
    call('run.py','--data-dir',data,'--stage','evaluate','--output',out/'primary',
         '--predictive-draws',1000,'--seed',3924)
    call('sensor_forecast_audit.py','--data-dir',data,'--output',out/'ridge')
    call('summarise_final.py','--output',out)
    print(f'Completed. Results: {out / "summary.json"}')

if __name__ == '__main__': main()

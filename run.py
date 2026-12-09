#!/usr/bin/env python3
"""Reproducible command-line workflow. No held-out read until evaluation stage."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from src.data import FIT_FILES, TEST_FILE, VOLUME, load_segments, slice_segments
from src.bayes import MODELS, fit, load_posterior, day_groups
from src.diagnostics import audit, prior_predictive, posterior_checks, decay_diagnostics, identifiability
from src.prediction import evaluate, one_step_log_score
from src.counterfactual import counterfactual


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data')); p.add_argument('--output', type=Path, default=Path('results/main'))
    p.add_argument('--stage', choices=['fit', 'evaluate', 'all', 'validate', 'counterfactual'], default='fit')
    p.add_argument('--model', choices=MODELS, default='daily'); p.add_argument('--fit-files', nargs='+', default=list(FIT_FILES)); p.add_argument('--test-file', default=TEST_FILE)
    p.add_argument('--engine', choices=['nuts', 'laplace'], default='nuts',
                   help='nuts = PyMC NUTS (final inference); laplace = Gaussian approximation at the posterior mode (fast, approximate)')
    p.add_argument('--volume', type=float, default=VOLUME); p.add_argument('--threshold', type=float, default=1000.); p.add_argument('--probability', type=float, default=.9)
    p.add_argument('--date', default='2015-02-09'); p.add_argument('--validation-start', default='2015-02-09'); p.add_argument('--skip-counterfactual', action='store_true')
    p.add_argument('--draws', type=int, default=1000); p.add_argument('--tune', type=int, default=1000); p.add_argument('--chains', type=int, default=4); p.add_argument('--target-accept', type=float, default=.93)
    p.add_argument('--predictive-draws', type=int, default=500); p.add_argument('--check-draws', type=int, default=200); p.add_argument('--seed', type=int, default=3924)
    p.add_argument('--lambda-median', type=float, default=.5); p.add_argument('--lambda-logsd', type=float, default=.9)
    p.add_argument('--r-logsd', type=float, default=.5, help='split models: log-scale sd of the LogNormal(0, sd) prior on r = lambda_occupied / lambda_empty')
    p.add_argument('--fixed-sigma-y', type=float, default=None, help='sensitivity: fix the measurement-noise sd (ppm) instead of estimating it')
    p.add_argument('--centred-daily', action='store_true', help='NUTS: centred daily generation effects (try if tau_g/g_pop mix poorly or diverge)')
    p.add_argument('--range-multiplier', type=float, default=1.); p.add_argument('--keep-suspects', action='store_true'); p.add_argument('--qc-allowance', type=float, default=40.)
    p.add_argument('--gap-seconds', type=float, default=90.); p.add_argument('--cap', type=float, default=5.); p.add_argument('--grid-step', type=float, default=.1)
    p.add_argument('--high-bias', type=float, default=150., help='structural sensitivity: add up to this ppm to the latent high peak')
    p.add_argument('--ratios', type=float, nargs='+', default=[.5, 1., 2.]); p.add_argument('--allow-poor-diagnostics', action='store_true', help='exploration only; never silently treat as final')
    p.add_argument('--allow-approximate', action='store_true', help='permit held-out evaluation from a Laplace fit (never the final result)')
    return p


def load_fit(args, cfg, before=None):
    return load_segments([args.data_dir / n for n in cfg['fit_files']], volume=cfg['volume'], keep_suspects=cfg['keep_suspects'],
                         range_multiplier=cfg['range_multiplier'], gap_seconds=cfg['gap_seconds'], allowance=cfg['qc_allowance'], before=before)


def main():
    a = parser().parse_args(); out = a.output; out.mkdir(parents=True, exist_ok=True)
    if min(a.draws, a.tune, a.chains, a.predictive_draws, a.check_draws) <= 0 or min(a.lambda_median, a.lambda_logsd, a.r_logsd, a.volume, a.cap, a.grid_step) <= 0 \
            or not 0 < a.probability < 1 or min(a.ratios) <= 0 or (a.fixed_sigma_y is not None and a.fixed_sigma_y <= 0):
        raise ValueError('Positive numerical settings and probability in (0,1) required')
    fresh = a.stage in ('fit', 'all', 'validate'); cfg = vars(a).copy(); cfg.pop('data_dir'); cfg.pop('output')
    if fresh:
        if (out / 'manifest.json').exists(): raise ValueError(f'{out} already contains a fit; use a fresh output folder to preserve the audit trail')
        if a.test_file in a.fit_files: raise ValueError('Test file may not be in fit files')
        cfg['fit_hashes'] = {n: sha(a.data_dir / n) for n in a.fit_files}
        train, events = load_fit(a, cfg, before=a.validation_start if a.stage == 'validate' else None)
        if a.stage == 'validate':
            validation, _ = load_segments([a.data_dir / n for n in a.fit_files], volume=a.volume, historical=False, gap_seconds=a.gap_seconds, since=a.validation_start)
            # Quality flags computed on the validation period alone, only to keep sensor faults out of the log score.
            validation_qc, _ = load_segments([a.data_dir / n for n in a.fit_files], volume=a.volume, gap_seconds=a.gap_seconds,
                                             allowance=a.qc_allowance, since=a.validation_start)
            if not train or not validation: raise ValueError('Validation cutoff must leave data on both sides')
        audit(train, events, out); decay_diagnostics(train, out); prior_predictive(train, cfg, out)
        if a.engine == 'laplace':
            from src.laplace import fit_laplace
            post, groups, diag = fit_laplace(train, cfg, out)
        else:
            post, groups, diag = fit(train, cfg, out)
        vacant = np.concatenate([s.y[(s.o == 0) & s.good] for s in train])
        constant = float(np.median(vacant if len(vacant) else np.concatenate([s.y[s.good] for s in train])))
        cfg['training_constant'] = constant; cfg['days'] = [str(d) for d in post['days']]; cfg['diagnostics_pass'] = diag['passes_screen']
        (out / 'manifest.json').write_text(json.dumps(cfg, indent=2))
        posterior_checks(train, groups, post, out, seed=a.seed + 2, n_draws=a.check_draws)
        identifiability(post, cfg, out, cf_day=a.date)
        if not diag['passes_screen']: print('WARNING: sampler/approximation screen failed. Inspect diagnostics; not a final scientific result.', file=sys.stderr)
        if a.stage == 'validate':
            evaluate(validation, post, out / 'validation', a.seed + 3, a.predictive_draws, a.threshold, constant)
            one_step_log_score(validation_qc, post, out / 'validation', n_draws=a.predictive_draws, seed=a.seed + 6)
            print('Training-only validation done; datatest2 not read.'); return
    else:
        cfg = json.loads((out / 'manifest.json').read_text()); post = load_posterior(out / 'posterior.npz')
        cfg.setdefault('engine', 'nuts'); cfg.setdefault('r_logsd', .5); cfg.setdefault('fixed_sigma_y', None)
        if cfg['stage'] == 'validate': raise ValueError('Validation-only fit cannot be used as the final fit')
        for n, h in cfg['fit_hashes'].items():
            if sha(a.data_dir / n) != h: raise ValueError(f'Fitting file changed: {n}')
        train, events = load_fit(a, cfg); days, groups = day_groups(train, cfg['model'])
        if days != cfg['days']: raise ValueError('Daily groups differ from frozen fit')
        constant = cfg['training_constant']
    permitted = cfg['diagnostics_pass'] or a.allow_poor_diagnostics
    meta = dict(model=cfg['model'], engine=cfg['engine'], fixed_sigma_y=cfg.get('fixed_sigma_y'), r_logsd=cfg.get('r_logsd'))
    if a.stage in ('fit', 'all', 'counterfactual') and not a.skip_counterfactual:
        if not permitted:
            print('Counterfactual skipped: improve diagnostics or use --allow-poor-diagnostics for exploration.')
        else:
            counterfactual(train, groups, post, out / 'counterfactual', a.date, a.threshold, a.probability, cfg['volume'], a.seed + 4,
                           a.predictive_draws, a.cap, a.grid_step, a.ratios, a.high_bias, meta=meta)
    if a.stage in ('evaluate', 'all'):
        if not permitted: raise RuntimeError('Held-out evaluation blocked by sampler screen; inspect diagnostics before freezing.')
        if cfg['engine'] == 'laplace' and not a.allow_approximate:
            raise RuntimeError('Held-out evaluation needs the frozen NUTS posterior; a Laplace fit requires --allow-approximate and is never the final result.')
        # Evaluate uses only frozen fit parameters, raw test dates, occupancy and CO2 initial/origin observations.
        if (a.data_dir / a.test_file).resolve() in {(a.data_dir / n).resolve() for n in cfg['fit_files']}: raise ValueError('Test file equals a fitting file')
        test, _ = load_segments([a.data_dir / a.test_file], volume=cfg['volume'], historical=False, gap_seconds=cfg['gap_seconds'])
        evaluate(test, post, out / 'heldout', a.seed + 5, a.predictive_draws, a.threshold, constant)
        (out / 'heldout' / 'evaluation_manifest.json').write_text(json.dumps(dict(file=a.test_file, sha256=sha(a.data_dir / a.test_file),
                        posterior_sha256=sha(out / 'posterior.npz'), seed=a.seed + 5, threshold=a.threshold, draws=a.predictive_draws,
                        model=cfg['model'], engine=cfg['engine'],
                        protocol='Open loop: first CO2 per segment, timestamps, supplied occupancy; rolling: current CO2 plus supplied future occupancy. No parameter updates.'), indent=2))
    print(f'Outputs: {out.resolve()}')


if __name__ == '__main__': main()

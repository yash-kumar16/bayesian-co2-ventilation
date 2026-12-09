#!/usr/bin/env python3
"""Generate synthetic fixtures, then exercise every non-MCMC stage with known artificial draws.

No actual assignment observations are accessed. The synthetic room ventilates at 0.5 ACH
when empty and 0.35 ACH when occupied (r = 0.7).
  --laplace  runs the whole CLI (fit, counterfactual, held-out evaluation) with the Laplace engine
  --sample   runs it with PyMC NUTS (short chains, exploration only)
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from src.data import load_segments, VOLUME
from src.bayes import day_groups
from src.diagnostics import audit, prior_predictive, posterior_checks, decay_diagnostics, identifiability
from src.prediction import future_path, evaluate, rates
from src.counterfactual import counterfactual

R_TRUE = .7


def generate(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(321)
    for name, date, g in [('datatest.txt', '2015-02-07', 350.), ('datatraining.txt', '2015-02-09', 850.), ('datatest2.txt', '2015-02-11', 450.)]:
        t = pd.date_range(date, periods=1441, freq='min'); dt = np.full(len(t) - 1, 1 / 60)
        o = ((t.hour >= 8) & (t.hour < 18)).astype(float)
        x = future_path(440., dt, o[:-1], rates(o[:-1], .5, R_TRUE), 440., np.full(len(dt), g), 25., rng.normal(size=len(dt)))
        y = x + rng.normal(0, 6, len(t)); f = pd.DataFrame(dict(date=t, CO2=y, Occupancy=o.astype(int), Light=400 * o, HumidityRatio=.005 + o * .0002))
        if name == 'datatraining.txt': f.loc[1331:1334, 'CO2'] = [1365., 894., 1101., 1165.]
        f.to_csv(out / name, index=False)
    return out


def artificial_posterior(days, n, rng, split):
    r = rng.uniform(.6, .8, n) if split else np.ones(n)
    lam = rng.uniform(.4, .6, n)
    return dict(lambda_ach=lam, cout=rng.normal(440, 5, n), sigma_y=np.full(n, 6.), sigma_p=np.full(n, 25.), r_occ=r,
                lambda_occupied=lam * r, g_pop=np.full(n, 450.), tau_g=np.full(n, .3), g_day=np.tile([350., 850.], (n, 1)), days=np.array(days))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, default=Path('synthetic_output'))
    p.add_argument('--sample', action='store_true'); p.add_argument('--laplace', action='store_true'); a = p.parse_args()
    out = a.output; data = generate(out / 'data'); train, ev = load_segments([data / 'datatest.txt', data / 'datatraining.txt']); days, groups = day_groups(train, 'daily')
    rng = np.random.default_rng(42); n = 24
    assert len(days) == 2
    for label, split in (('shared', False), ('split', True)):
        config = dict(model='daily-split' if split else 'daily', volume=VOLUME, lambda_median=.5, lambda_logsd=.9, r_logsd=.5, seed=321)
        post = artificial_posterior(days, n, rng, split)
        res = out / f'synthetic_check_{label}'
        audit(train, ev, res); decay_diagnostics(train, res); prior_predictive(train, config, res, n=20)
        posterior_checks(train, groups, post, res, n_draws=n); identifiability(post, config, res)
        cf = counterfactual(train, groups, post, res / 'counterfactual', n_draws=n, cap=4., grid_step=.25, ratios=(.5, 1., 2.))
        assert cf['primary']['additional_ach'] is not None and cf['primary']['success_fraction'] >= .9
        assert cf['intervention_window']['unoccupied_intervals'] > 0
        test, _ = load_segments([data / 'datatest2.txt'], historical=False); pred = evaluate(test, post, res / 'heldout', n_draws=n)
        assert pred['n'] == 1440 and 0 <= pred['acceptable25'] <= 1
        print(f'{label}: primary +{cf["primary"]["additional_ach"]} ACH, success {cf["primary"]["success_fraction"]:.2f}')
    print('Synthetic audit, prior check, latent reconstruction, prediction, and strict counterfactual constraint passed.')
    print('Artificial draws only; these are NOT fitted posterior or assignment results.')
    for flag, extra in ((a.laplace, ['--engine', 'laplace', '--allow-approximate', '--draws', '250', '--chains', '2']),
                        (a.sample, ['--draws', '40', '--tune', '60', '--chains', '2', '--allow-poor-diagnostics'])):
        if not flag: continue
        engine = extra[1] if extra[0] == '--engine' else 'nuts'
        for model in ('daily', 'daily-split'):
            subprocess.run([sys.executable, 'run.py', '--data-dir', str(data), '--output', str(out / f'cli_{engine}_{model}'), '--stage', 'all',
                            '--model', model, '--predictive-draws', '30', '--check-draws', '20', *extra], check=True)


if __name__ == '__main__': main()

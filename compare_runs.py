#!/usr/bin/env python3
"""Compare completed training-only fits and chronological validations. Never reads the held-out file.

Usage: python compare_runs.py RUN_DIR [RUN_DIR ...] --output results/comparison
Each RUN_DIR is a `run.py --stage fit` (full fitting files) or `--stage validate` folder.

The validation log score column is kept as a record only: the joint score is numerically unreliable over a
long validation block and unsuitable for model selection (V2.1; see selection_check.py).
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def q(x, lo=.05, hi=.95):
    return [float(np.quantile(x, lo)), float(np.median(x)), float(np.quantile(x, hi))]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def summarise(r):
    cfg = json.loads((r / 'manifest.json').read_text()); diag = read_json(r / 'sampler_diagnostics.json')
    with np.load(r / 'posterior.npz', allow_pickle=False) as f: post = {k: f[k] for k in f.files}
    lam = post['lambda_ach']; rr = post['r_occ'] if 'r_occ' in post else np.ones_like(lam)
    days = [str(d) for d in post['days']]; cf_day = cfg.get('date', '2015-02-09')
    row = dict(run=r.name, stage=cfg['stage'], model=cfg['model'], engine=cfg.get('engine', 'nuts'),
               fixed_sigma_y=cfg.get('fixed_sigma_y'), passes_screen=diag.get('passes_screen'))
    for name, x in [('lambda_empty', lam), ('lambda_occupied', lam * rr), ('r_occ', rr), ('sigma_y', post['sigma_y']), ('sigma_p', post['sigma_p'])]:
        lo, md, hi = q(x); row.update({f'{name}_p05': lo, f'{name}_median': md, f'{name}_p95': hi})
    if cf_day in days:
        g = post['g_day'][:, days.index(cf_day)]; lo, md, hi = q(g)
        row.update(g_cf_day_p05=lo, g_cf_day_median=md, g_cf_day_p95=hi)
    ident = read_json(r / 'identifiability.json')
    for k, v in ident.get('key_correlations', {}).items(): row[k] = v
    for k, v in ident.get('prior_to_posterior_contraction', {}).items(): row[f'contraction_{k}'] = v
    pc = r / 'posterior_checks.csv'
    if pc.exists():
        df = pd.read_csv(pc)
        for c in ('replication_coverage90', 'replication_coverage90_occupied', 'innovation_acf1', 'innovation_acf60', 'innovation_acf240'):
            if c in df: row[f'insample_{c}'] = float(df[c].mean())
    cf = read_json(r / 'counterfactual' / 'counterfactual.json')
    for s in cf.get('sensitivities', []):
        row[f'task3_{s["scenario"]}_ach'] = s['additional_ach']
    if cf.get('primary'): row['task3_primary_success'] = cf['primary']['success_fraction']
    alt = r / 'counterfactual' / 'alternative_estimands_summary.csv'
    if alt.exists():
        for _, a_ in pd.read_csv(alt).iterrows(): row[f'task3_alt_{a_.scenario}_ach'] = a_.minimum_ach_bracket
    v = r / 'validation' / 'prediction_metrics.csv'
    if v.exists():
        m = pd.read_csv(v)
        for subset in ('all', 'occupied', 'above_threshold'):
            sel = m.loc[(m.method == 'open_loop') & (m.subset == subset)]
            if subset == 'all': sel = sel.loc[sel.segment == 'ALL']
            if len(sel):
                for k in ('acceptable25', 'mae', 'coverage90', 'mean_interval_width', 'recall'):
                    row[f'val_{subset}_{k}'] = float(sel[k].iloc[0])
        roll = pd.read_csv(r / 'validation' / 'rolling_metrics.csv')
        for (h, meth), g_ in roll.groupby(['horizon_steps', 'method']):
            w = g_['n'].to_numpy(); row[f'val_mae_h{h}_{meth}'] = float(np.sum(g_['mae'] * w) / np.sum(w))
        ls = read_json(r / 'validation' / 'one_step_log_score.json')
        if ls: row['val_log_score_per_obs'] = ls['per_observation']; row['val_log_score_joint'] = ls['joint_log_predictive_density']
    return row, lam, rr, post


def table(frame, cols, title):
    cols = [c for c in cols if c in frame]
    if len(cols) <= 1 or not len(frame): return ''
    lines = [f'### {title}', '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, rw in frame[cols].iterrows():
        lines.append('| ' + ' | '.join('' if pd.isna(v) else (f'{v:.3g}' if isinstance(v, float) else str(v)) for v in rw) + ' |')
    return '\n'.join(lines) + '\n'


LOG_SCORE_NOTE = ('`val_log_score_per_obs` is the joint one-step log score written by run.py (`validation/one_step_log_score.json`). '
                  'It is kept as a record but is numerically unreliable over a long validation block (typically carried by a single '
                  'posterior draw) and unsuitable for model selection; see `selection_check.py`.')


def validation_table(val, ids):
    text = table(val, ids + ['lambda_empty_median', 'r_occ_median', 'val_log_score_per_obs', 'val_all_acceptable25', 'val_all_mae', 'val_all_coverage90',
                             'val_occupied_coverage90', 'val_above_threshold_coverage90', 'val_all_recall'],
                 'Chronological validation (fit before 9 Feb, predict 9-10 Feb)')
    if text and 'val_log_score_per_obs' in val and val['val_log_score_per_obs'].notna().any(): text += '\n' + LOG_SCORE_NOTE + '\n'
    return text


def markdown(df):
    full = df.loc[df.stage != 'validate']; val = df.loc[df.stage == 'validate']
    ids = ['run', 'engine', 'model', 'fixed_sigma_y']
    out = ['# Model comparison (training files only)', '',
           'Generated by compare_runs.py. The engine column says whether numbers come from NUTS or the Laplace approximation.', '',
           table(full, ids + ['lambda_empty_median', 'lambda_empty_p05', 'lambda_empty_p95', 'r_occ_median', 'r_occ_p05', 'r_occ_p95',
                              'lambda_occupied_median', 'g_cf_day_median', 'corr(lambda_occupied,g_2015-02-09)', 'contraction_log_r_occ',
                              'sigma_y_median', 'sigma_p_median'], 'Parameters and identifiability (full fitting files)'),
           table(full, ids + ['task3_posterior_ach', 'task3_primary_success', 'task3_ratio_0.5_ach', 'task3_ratio_1_ach', 'task3_ratio_2_ach',
                              'task3_high_peak_bias_ach', 'task3_alt_historical_daily_generation_ach', 'task3_alt_population_median_generation_ach'],
                 'Task 3: minimum added air changes per hour (90% whole-day)'),
           table(full, ids + ['insample_replication_coverage90', 'insample_replication_coverage90_occupied', 'insample_innovation_acf1',
                              'insample_innovation_acf60', 'insample_innovation_acf240'], 'In-sample model criticism'),
           validation_table(val, ids),
           table(val, ['run', 'model', 'fixed_sigma_y'] + [c for c in val.columns if c.startswith('val_mae_h')],
                 'Validation forecast-horizon MAE (ppm): physical rolling vs persistence')]
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('runs', nargs='+', type=Path); p.add_argument('--output', type=Path, default=Path('results/comparison')); a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True); rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for r in a.runs:
        if not (r / 'manifest.json').exists(): print(f'skipping {r}: no manifest'); continue
        row, lam, rr, _ = summarise(r); rows.append(row)
        axes[0].hist(lam, bins=40, density=True, histtype='step', lw=1.3, label=r.name)
        if np.std(rr) > 0: axes[1].hist(rr, bins=40, density=True, histtype='step', lw=1.3, label=r.name)
    axes[0].set(xlabel='λ unoccupied (h⁻¹)', ylabel='Posterior density', title='Unoccupied ventilation'); axes[0].legend(fontsize=7)
    axes[1].set(xlabel='r = λ occupied / λ unoccupied', title='Occupied/unoccupied ratio (split models)')
    if axes[1].get_legend_handles_labels()[0]: axes[1].legend(fontsize=7)
    fig.savefig(a.output / 'ventilation_posteriors.png', dpi=160); plt.close(fig)
    df = pd.DataFrame(rows); df.to_csv(a.output / 'model_comparison.csv', index=False)
    (a.output / 'model_comparison.md').write_text(markdown(df))
    print((a.output / 'model_comparison.md').read_text())
    print('Compare only like-for-like fits and identical chronological validation splits. Do not choose using datatest2 or the joint log score (see selection_check.py).')


if __name__ == '__main__': main()

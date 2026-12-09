#!/usr/bin/env python3
"""Model-selection check for the chronological validation fits (added in V2.1).

Reads saved `run.py --stage validate` folders and the fitting files they list. It refits nothing,
writes nothing into the run folders, and never reads datatest2.txt: it opens only the files named
under `fit_files` in each manifest, after checking their SHA-256 against the manifest.

Run from any folder; the script imports src/ from its own location. Primary model first:

    python selection_check.py --data-dir ~/tudelft_assignment/data \\
        results/nuts_primary/daily-split_validate results/nuts_primary/daily_validate

Outputs (default --output results/selection_check): selection_check.md (summary), selection_check.json
(all numbers, settings and input hashes) and the repeated validation forecasts under
<output>/<run>/seed_<seed>/. The same inputs and command give the same numbers.

Reported for each run:
1. Joint log score (run.py's one_step_log_score), kept for the record only. Reproduced with run.py's
   own seed and draw count and compared with the saved file, recomputed at the same draw count with
   other seeds, and its likelihood-weight effective sample size, ESS = 1 / sum_s w_s^2 with
   w_s = exp(L_s) / sum_t exp(L_t): how many posterior draws actually carry the number. The ESS is
   given with one new-day generation rate per draw (as run.py draws them) and with the validation
   days' rates integrated out exactly. Given the other parameters the validation log-likelihood is
   exactly quadratic in the daily rates (they shift the predicted means linearly and change no
   variance), so 1 + 2d + d(d-1)/2 filter runs per draw identify it: six for two validation days.
2. Generation-rate diagnostic: where each validation day's best-fitting generation rate sits on the
   training population scale, z = (log g_hat - log g_pop) / tau_g for each draw.
3. Random-seed sensitivity of run.py's validation forecasts (src.prediction.evaluate: open loop and
   rolling), rerun with run.py's own seed (checked against the saved files) and with --seeds.
4. A diagnostic, not a forecast: the rolling forecasts again with each validation day's generation
   rate at its best fit for every draw. If these agree between models while the forecast rows
   differ, the differences come from extrapolating a new day's generation rate, not from the
   ventilation dynamics.
"""
import argparse, hashlib, json, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src._jit import HAVE_NUMBA  # noqa: E402
from src.data import load_segments  # noqa: E402
from src.bayes import load_posterior, r_draws  # noqa: E402
from src.kalman import filter_segment  # noqa: E402
from src.physics import simulate  # noqa: E402
from src.prediction import evaluate, one_step_log_score, rates, rolling_decay  # noqa: E402

VERSION = 'V2.1'
HORIZONS = (1, 15, 60, 240)
UNRELIABLE = ('record only: numerically unreliable over a long validation block (see the ESS row) '
              'and unsuitable for model selection')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lme(x):
    """log of the mean of exp(x)."""
    x = np.asarray(x, float); m = np.max(x)
    return float(m) if not np.isfinite(m) else float(m + np.log(np.mean(np.exp(x - m))))


def ess(logw):
    """Effective sample size of weights proportional to exp(logw)."""
    logw = np.asarray(logw, float); w = np.exp(logw - np.max(logw)); w /= w.sum()
    return float(1 / np.sum(w ** 2))


def log_lognormal(g, mu, tau):
    with np.errstate(divide='ignore', invalid='ignore'):
        out = -np.log(g) - np.log(tau * np.sqrt(2 * np.pi)) - (np.log(g) - mu) ** 2 / (2 * tau ** 2)
    return np.where(g > 0, out, -np.inf)


class Validation:
    """Validation log-likelihood of one posterior draw given one generation rate per calendar day.

    Same readings and convention as one_step_log_score: flagged readings and the first usable
    reading of each segment are excluded. A calendar day split across segments shares one rate
    (one_step_log_score draws one per segment and day; the two agree for a single segment)."""

    def __init__(self, segs):
        self.segs = segs; self.days = sorted({d for s in segs for d in np.unique(s.day[:-1])})
        self.maps, active = [], set()
        for s in segs:
            labels, inv = np.unique(s.day[:-1], return_inverse=True)
            idx = np.array([self.days.index(d) for d in labels]); self.maps.append((idx, inv.astype(np.int64)))
            active |= {int(idx[j]) for j in np.unique(inv[s.o[:-1] == 1.])}
        self.active = np.array(sorted(active), dtype=int)

    def loglik(self, post, rr, i, g_days):
        tot = 0.
        for s, (idx, inv) in zip(self.segs, self.maps):
            p = np.r_[post['lambda_ach'][i], post['cout'][i], post['sigma_y'][i], post['sigma_p'][i], rr[i], g_days[idx]]
            _, _, _, _, vp, inn = filter_segment(s.y, s.dt, s.o[:-1], s.good, s.scale, inv, p)
            ld = -.5 * (np.log(2 * np.pi * (vp + (post['sigma_y'][i] * s.scale) ** 2)) + inn ** 2)
            use = s.good.copy(); use[np.flatnonzero(use)[:1]] = False; tot += float(np.sum(ld[use]))
        return tot

    def quadratic(self, post, rr, i, g0, step):
        """Exact l(g0 + x) = l0 + b.x - x.P.x / 2 in the active days' rates (x has one entry per active day)."""
        d = len(self.active); E = np.eye(d) * step

        def at(x):
            g = np.array(g0, float); g[self.active] += x; return self.loglik(post, rr, i, g)
        l0 = at(np.zeros(d)); lp = np.array([at(E[j]) for j in range(d)]); lm = np.array([at(-E[j]) for j in range(d)])
        b = (lp - lm) / (2 * step); P = np.diag(-(lp - 2 * l0 + lm) / step ** 2)
        for j in range(d):
            for k in range(j + 1, d):
                P[j, k] = P[k, j] = -(at(E[j] + E[k]) - l0 - step * (b[j] + b[k]) + .5 * step ** 2 * (P[j, j] + P[k, k])) / step ** 2
        return l0, b, P


def integrate_rates(l0, b, P, g0, mu, tau, rng, samples=4000):
    """log of the integral of exp(l(g)) times prod_j LogNormal(g_j; mu, tau) over the active days' rates,
    with l(g0 + x) = l0 + b.x - x.P.x / 2. The Gaussian part is integrated analytically and the
    lognormal density averaged over draws from the normalised likelihood N(g_hat, P^-1).
    Returns (log integral, best-fit rates g_hat), or (-inf, None) if P is not positive definite."""
    d = len(b)
    if d == 0: return float(l0), np.empty(0)
    try: L = np.linalg.cholesky(P)
    except np.linalg.LinAlgError: return -np.inf, None
    x = np.linalg.solve(P, b); ghat = np.asarray(g0, float) + x
    log_gauss = l0 + .5 * b @ x + .5 * d * np.log(2 * np.pi) - np.sum(np.log(np.diag(L)))
    gs = ghat[:, None] + np.linalg.solve(L.T, rng.standard_normal((d, samples)))
    return float(log_gauss + lme(np.sum(log_lognormal(gs, mu, tau), axis=0))), ghat


def load_run(run, data_dir):
    cfg = json.loads((run / 'manifest.json').read_text())
    if cfg.get('stage') != 'validate': raise SystemExit(f'{run}: not a run.py --stage validate folder')
    if cfg.get('test_file') in cfg['fit_files']: raise SystemExit(f'{run}: the held-out file is listed among the fitting files')
    hashes = {}
    for name in cfg['fit_files']:
        h = sha256(Path(data_dir) / name); want = cfg.get('fit_hashes', {}).get(name)
        if want is not None and h != want: raise SystemExit(f'{Path(data_dir) / name} is not the file this fit used (SHA-256 mismatch)')
        hashes[name] = h
    files = [Path(data_dir) / n for n in cfg['fit_files']]
    # the same two loads as run.py's validate stage: quality flags only for the log score
    segs_qc, _ = load_segments(files, volume=cfg['volume'], gap_seconds=cfg['gap_seconds'], allowance=cfg['qc_allowance'], since=cfg['validation_start'])
    segs_open, _ = load_segments(files, volume=cfg['volume'], historical=False, gap_seconds=cfg['gap_seconds'], since=cfg['validation_start'])
    return cfg, segs_qc, segs_open, load_posterior(run / 'posterior.npz'), hashes


def log_score_part(run, cfg, segs, post, max_draws, seeds, rng):
    rr = r_draws(post); n_all = len(post['lambda_ach']); val = Validation(segs); act = val.active; d = len(act); ng = len(val.days)
    saved_file = run / 'validation' / 'one_step_log_score.json'
    saved = json.loads(saved_file.read_text())['joint_log_predictive_density'] if saved_file.exists() else None
    rerun = one_step_log_score(segs, post, n_draws=cfg['predictive_draws'], seed=cfg['seed'] + 6)['joint_log_predictive_density']
    draws = np.arange(n_all) if not max_draws or n_all <= max_draws else np.sort(rng.choice(n_all, max_draws, replace=False))
    m = len(draws); mu = np.log(post['g_pop'][draws]); tau = post['tau_g'][draws]
    quads, worst = [], 0.
    for k, i in enumerate(draws):
        g0 = np.full(ng, post['g_pop'][i]); q = val.quadratic(post, rr, i, g0, .25 * post['g_pop'][i]); quads.append((g0, *q))
        if k < 3 and d:  # exactness check of the quadratic at random rates
            x = post['g_pop'][i] * (np.exp(.6 * rng.standard_normal(d)) - 1); g = g0.copy(); g[act] += x
            worst = max(worst, abs(val.loglik(post, rr, i, g) - (q[0] + q[1] @ x - .5 * x @ q[2] @ x)))

    def one_rate_each(sel, gen):  # run.py's estimator on the exact quadratic: one new-day rate per draw and day
        out = []
        for k in sel:
            g0, l0, b, P = quads[k]; x = np.exp(mu[k] + tau[k] * gen.standard_normal(d)) - g0[act]
            out.append(l0 + b @ x - .5 * x @ P @ x)
        return np.array(out)
    joint_all = one_rate_each(range(m), rng); n_run = min(cfg['predictive_draws'], m)
    other = [lme(one_rate_each(np.random.default_rng(s).choice(m, n_run, replace=False), np.random.default_rng(s + 1000))) for s in seeds]
    integ, zpos, best = np.empty(m), np.full((m, d), np.nan), np.empty((m, ng))
    for k in range(m):
        g0, l0, b, P = quads[k]; best[k] = g0
        integ[k], ghat = integrate_rates(l0, b, P, g0[act], mu[k], tau[k], rng)
        if ghat is not None and d:
            best[k, act] = ghat; zpos[k] = (np.log(np.maximum(ghat, 1e-9)) - mu[k]) / tau[k]
    finite = integ[np.isfinite(integ)]
    res = dict(saved=saved, rerun=rerun, draws=n_run, other_seeds=other, n_posterior_draws=int(m),
               ess_one_rate_per_draw=ess(joint_all), ess_rates_integrated=ess(finite),
               spread_rates_integrated_sd=float(np.std(finite)), quadratic_check_max_abs_error=worst,
               best_rate_z={val.days[j]: dict(median=float(np.nanmedian(zpos[:, a])), central90=np.nanpercentile(zpos[:, a], [5, 95]).tolist())
                            for a, j in enumerate(act)})
    return res, dict(draws=draws, rates=best, days=val.days)


def weighted(frame, col):
    return float(np.sum(frame[col] * frame['n']) / np.sum(frame['n'])) if len(frame) and frame['n'].sum() else float('nan')


def forecast_part(run, cfg, segs, post, out, seeds):
    rows, reproduced = [], None
    for k, s in enumerate([cfg['seed'] + 3, *seeds]):
        folder = out / run.name / f'seed_{s}'
        evaluate(segs, post, folder, s, cfg['predictive_draws'], cfg.get('threshold', 1000.), cfg['training_constant'])
        roll = pd.read_csv(folder / 'rolling_metrics.csv'); met = pd.read_csv(folder / 'prediction_metrics.csv')
        if k == 0 and (run / 'validation' / 'rolling_metrics.csv').exists():
            num = lambda f: f.select_dtypes('number').to_numpy()  # noqa: E731
            reproduced = bool(np.allclose(num(roll), num(pd.read_csv(run / 'validation' / 'rolling_metrics.csv')), equal_nan=True)
                              and np.allclose(num(met), num(pd.read_csv(run / 'validation' / 'prediction_metrics.csv')), equal_nan=True))
        row = dict(seed=int(s))
        for h in HORIZONS:
            sub = roll[(roll.horizon_steps == h) & (roll.method == 'physical_rolling')]
            if len(sub): row[f'rolling MAE {h} min'] = weighted(sub, 'mae')
        a = met[(met.segment == 'ALL') & (met.method == 'open_loop')].iloc[0]
        occ = met[(met.subset == 'occupied') & (met.method == 'open_loop')]
        row.update({'open-loop A25': float(a.acceptable25), 'open-loop MAE': float(a.mae), 'coverage90 all': float(a.coverage90),
                    'coverage90 occupied': weighted(occ, 'coverage90'), 'threshold recall': float(a.recall)})
        rows.append(row)
    return rows, reproduced


def rolling_best_rates(segs, post, fitted, n_max, rng):
    """Rolling forecasts as in src.prediction.evaluate, with each day's generation rate at its best fit per draw."""
    rr = r_draws(post); sel = np.arange(len(fitted['draws']))
    if len(sel) > n_max: sel = np.sort(rng.choice(len(sel), n_max, replace=False))
    idx = fitted['draws'][sel]; day_index = {d: j for j, d in enumerate(fitted['days'])}; errs = {h: [] for h in HORIZONS}
    for seg in segs:
        labels, inv = np.unique(seg.day[:-1], return_inverse=True); col = np.array([day_index.get(x, -1) for x in labels])
        o = seg.o[:-1]; means = []
        for k, i in zip(sel, idx):
            g_days = np.r_[fitted['rates'][k], post['g_pop'][i]]  # last entry: a day without a fitted rate
            means.append(simulate(0., seg.dt, rates(o, post['lambda_ach'][i], rr[i]), post['cout'][i], g_days[col][inv] * o))
        means = np.array(means); occ_time = np.r_[0., np.cumsum(o * seg.dt)]
        for h in HORIZONS:
            if h >= len(seg.y): continue
            origin, target = seg.y[:-h], seg.y[h:]
            decay = rolling_decay(post['lambda_ach'][idx], rr[idx], seg.t[h:] - seg.t[:-h], occ_time[h:] - occ_time[:-h])
            pred = np.mean(means[:, h:] + decay * (origin[None, :] - means[:, :-h]), axis=0)
            ok = np.isfinite(origin) & np.isfinite(target); errs[h].append(np.abs(pred - target)[ok])
    return {f'rolling MAE {h} min': float(np.mean(np.concatenate(e))) for h, e in errs.items() if e}


def markdown(results, settings):
    names = [r['name'] for r in results]; L = [r['log_score'] for r in results]
    fmt = lambda v: 'n/a' if v is None else f'{v:.1f}'  # noqa: E731
    row = lambda label, cells: f'| {label} | ' + ' | '.join(cells) + ' |'  # noqa: E731
    section = lambda label: f'| **{label}** |' + ' |' * len(names)  # noqa: E731
    draws_note = 'all saved draws' if not settings['max_draws'] else f"at most {settings['max_draws']} draws"
    numba_note = 'on' if settings['numba'] else 'off (plain Python)'
    lines = ['# Model-selection check (chronological validation, training files only)', '',
             f"selection_check.py {settings['version']}, {settings['date_utc']} UTC. Reads saved validation fits; refits nothing; "
             'datatest2.txt not read.', '', f"Command: `{settings['command']}`", '',
             f"Forecast seeds: run.py seed + 3 (reproduction) and {settings['seeds']}; log-score part: {draws_note}; "
             f"internal seed {settings['seed']}; Numba {numba_note}.", '',
             '| | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names),
             row('model, engine, sampler screen', [f"{r['model']}, {r['engine']}, {'pass' if r['passes_screen'] else 'fail'}" for r in results]),
             row('posterior draws; posterior.npz SHA-256 (first 12)', [f"{r['n_draws_saved']}; {r['posterior_sha256'][:12]}" for r in results]),
             section(f'Joint log score ({UNRELIABLE})'),
             row('run.py seed and draw count: saved / rerun (nats)', [f"{fmt(x['saved'])} / {x['rerun']:.1f}" for x in L]),
             row('same draw count, other seeds (nats)', [', '.join(f'{v:.1f}' for v in x['other_seeds']) for x in L]),
             row('likelihood-weight ESS: one rate per draw / rates integrated', [f"{x['ess_one_rate_per_draw']:.1f} / {x['ess_rates_integrated']:.1f} of {x['n_posterior_draws']}" for x in L]),
             row('SD across draws of the rate-integrated log-likelihood (nats)', [f"{x['spread_rates_integrated_sd']:.0f}" for x in L]),
             row('quadratic exactness check, max abs error (nats)', [f"{x['quadratic_check_max_abs_error']:.1e}" for x in L]),
             section('Generation-rate diagnostic: best-fitting rate per validation day, training-population z, median [central 90%]')]
    for day in L[0]['best_rate_z']:
        lines.append(row(day, [f"{x['best_rate_z'][day]['median']:+.2f} [{x['best_rate_z'][day]['central90'][0]:+.2f}, "
                               f"{x['best_rate_z'][day]['central90'][1]:+.2f}]" if day in x['best_rate_z'] else 'n/a' for x in L]))
    n_seeds = len(results[0]['forecasts'])
    lines += [section(f'Validation forecasts, seed sensitivity: mean [min, max] over {n_seeds} seeds'),
              row('reproduces the saved validation files (run.py seed)', [str(r['forecasts_reproduce_saved']) for r in results])]
    metrics = [k for k in results[0]['forecasts'][0] if k != 'seed']; ranges = {}
    for r in results:
        f = pd.DataFrame(r['forecasts']); ranges[r['name']] = {k: (f[k].mean(), f[k].min(), f[k].max()) for k in metrics if k in f}
    for k in metrics:
        lines.append(row(k, [f'{ranges[n][k][0]:.3g} [{ranges[n][k][1]:.3g}, {ranges[n][k][2]:.3g}]' if k in ranges[n] else 'n/a' for n in names]))
    lines.append(section('Diagnostic, not a forecast: rolling MAE with each validation day at its best-fit generation rate'))
    for k in results[0]['rolling_best_fit_rates']:
        lines.append(row(k, [f"{r['rolling_best_fit_rates'].get(k, float('nan')):.3g}" for r in results]))
    if len(results) > 1:
        lines += ['', 'Forecast metrics whose seed ranges do not overlap between the first run and another:', '']
        found = False
        for k in metrics:
            for n in names[1:]:
                if k not in ranges[names[0]] or k not in ranges[n]: continue
                _, lo0, hi0 = ranges[names[0]][k]; _, lo1, hi1 = ranges[n][k]
                if hi0 < lo1 or hi1 < lo0:
                    found = True; first_better = (hi0 < lo1) == ('MAE' in k)
                    lines.append(f"- {k}: {names[0] if first_better else n} better ({names[0]} vs {n})")
        if not found: lines.append('- none')
    lines += ['', '**How to read this.** The joint log score is a record only: an ESS near 1 means one posterior draw decides it, '
              'so its differences between models and seeds are Monte Carlo noise, and it must not be used to choose a model. '
              'A large |z| means a validation day lies in the tail of the training days, so any forecast of it mainly tests how '
              'each model extrapolates the generation rate. If the best-fit-rate rows agree between models while the forecast '
              'rows differ, the differences come from that extrapolation, not from the ventilation dynamics.', '',
              'Inputs (SHA-256 checked against each manifest):', '']
    for r in results:
        lines.append(f"- {r['name']}: " + ', '.join(f'{k} {v[:12]}' for k, v in r['fit_file_sha256'].items()))
    return '\n'.join(lines) + '\n'


def run_checks(runs, data_dir, output, seeds, max_draws, seed, command):
    output = Path(output); output.mkdir(parents=True, exist_ok=True); results = []
    settings = dict(version=VERSION, date_utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime()), command=command, seeds=list(seeds),
                    max_draws=max_draws, seed=seed, numba=bool(HAVE_NUMBA), numpy=np.__version__, pandas=pd.__version__)
    for run in map(Path, runs):
        t0 = time.time(); rng = np.random.default_rng([seed, zlib.crc32(run.name.encode())])
        cfg, segs_qc, segs_open, post, hashes = load_run(run, data_dir)
        ls, fitted = log_score_part(run, cfg, segs_qc, post, max_draws, seeds, rng)
        fc, reproduced = forecast_part(run, cfg, segs_open, post, output, seeds)
        results.append(dict(run=str(run), name=run.name, model=cfg['model'], engine=cfg.get('engine', 'nuts'),
                            passes_screen=cfg.get('diagnostics_pass'), n_draws_saved=int(len(post['lambda_ach'])),
                            posterior_sha256=sha256(run / 'posterior.npz'), fit_file_sha256=hashes,
                            validation_start=cfg['validation_start'], log_score=ls, forecasts=fc, forecasts_reproduce_saved=reproduced,
                            rolling_best_fit_rates=rolling_best_rates(segs_open, post, fitted, cfg['predictive_draws'], rng),
                            seconds=round(time.time() - t0, 1)))
        print(f'{run.name}: done in {time.time() - t0:.0f}s', flush=True)
    text = markdown(results, settings)
    (output / 'selection_check.md').write_text(text)
    (output / 'selection_check.json').write_text(json.dumps(dict(settings=settings, runs=results), indent=2, default=float))
    return results, text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path, help='run.py --stage validate folders, primary model first')
    p.add_argument('--data-dir', type=Path, required=True, help='folder holding the fitting files named in the manifests')
    p.add_argument('--output', type=Path, default=Path('results/selection_check'))
    p.add_argument('--seeds', type=int, nargs='+', default=[11, 12, 13], help='extra seeds for the repeated forecasts and log score')
    p.add_argument('--max-draws', type=int, default=None, help='cap on posterior draws in the log-score part (default: all)')
    p.add_argument('--seed', type=int, default=0, help='internal seed (draw subsets, random rates, Monte Carlo integration)')
    a = p.parse_args(argv)
    command = 'python selection_check.py ' + ' '.join(sys.argv[1:] if argv is None else argv)
    _, text = run_checks(a.runs, a.data_dir, a.output, a.seeds, a.max_draws, a.seed, command)
    print(text); print(f"wrote {a.output / 'selection_check.md'} and selection_check.json")


if __name__ == '__main__': main()

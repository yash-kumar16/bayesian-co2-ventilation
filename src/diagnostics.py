"""Training-only audit, prior predictive checks, posterior model criticism and identifiability."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .bayes import draw_priors, parameter_vector, sample_indices, r_draws, model_flags
from .prediction import future_path, rates
from .physics import simulate, interval_rates
from .kalman import smooth_draw, filter_segment, INIT_MEAN, INIT_SD


def audit(segs, events, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []; flags = []; daily = []
    for s in segs:
        df = s.frame.copy(); df['segment'] = s.name; df['day'] = s.day
        rows.append(dict(segment=s.name, n=len(df), first=str(df.date.iloc[0]), last=str(df.date.iloc[-1]),
                         min_interval_s=float(s.dt.min() * 3600), max_interval_s=float(s.dt.max() * 3600),
                         missing_co2=int(df.CO2.isna().sum()), suspects=int(df.suspect.sum()),
                         above_range=int(df.above_range.sum()), occupied=int(df.Occupancy.sum()),
                         min_co2=float(df.CO2.min()), max_co2=float(df.CO2.max())))
        flags.append(df.loc[df.suspect | df.above_range | df.CO2.isna(), ['segment', 'date', 'CO2', 'Occupancy', 'suspect', 'above_range', 'usable']])
        for day, d in df.groupby('day'):
            daily.append(dict(segment=s.name, day=day, n=len(d), occupied=int(d.Occupancy.sum()),
                              measured_peak=d.CO2.max(), readings_above_1000=int((d.CO2 > 1000).sum())))
    pd.DataFrame(rows).to_csv(out / 'audit.csv', index=False); events.to_csv(out / 'qc_events.csv', index=False)
    pd.concat(flags, ignore_index=True).to_csv(out / 'flagged_readings.csv', index=False)
    pd.DataFrame(daily).to_csv(out / 'daily_audit.csv', index=False)


def prior_predictive(segs, config, out, n=200):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config['seed'] + 1); p = draw_priors(n, config, rng)
    s = segs[0]; days, inv = np.unique(s.day[:-1], return_inverse=True); paths = []
    for i in range(n):
        g = p['g'][i] * np.exp(p['tau'][i] * rng.normal(size=len(days)))[inv]
        lam_i = rates(s.o[:-1], p['lam'][i], p['r'][i])
        x = future_path(rng.normal(INIT_MEAN, INIT_SD), s.dt, s.o[:-1], lam_i, p['cout'][i], g, p['sp'][i], rng.normal(size=len(s.dt)))
        paths.append(x)
    paths = np.stack(paths); q = np.quantile(paths, [.05, .5, .95], axis=0)
    fig, ax = plt.subplots(figsize=(10, 3.5), layout='constrained'); ax.fill_between(s.frame.date, q[0], q[2], alpha=.2, label='90% prior latent interval')
    ax.plot(s.frame.date, q[1], label='Prior median'); ax.axhline(1000, ls='--', color='0.5'); ax.set(ylabel='CO₂ (ppm)', title='Prior predictive check (no CO₂ readings conditioned on)'); ax.legend()
    fig.savefig(out / 'prior_predictive.png', dpi=150); plt.close(fig)
    (out / 'prior_predictive.json').write_text(json.dumps(dict(draws=n, model=config['model'], fraction_negative=float(np.mean(paths < 0)),
         fraction_above_5000=float(np.mean(paths > 5000)), median_of_peak=float(np.median(paths.max(axis=1))),
         prior_r_occ_90=[float(v) for v in np.quantile(p['r'], [.05, .95])],
         caveat='Gaussian initial state and source discrepancy allow negative tails; assess scale and tighten only with physical justification.'), indent=2))


def acf(x, k):
    if len(x) <= k: return np.nan
    a = x[:-k]; b = x[k:]; good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 3 or np.std(a[good]) == 0 or np.std(b[good]) == 0: return np.nan
    return float(np.corrcoef(a[good], b[good])[0, 1])


def posterior_checks(segs, groups, post, out, seed=42, n_draws=200):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed); idx = sample_indices(post, n_draws, rng)
    rows = []; allrows = []; fig, axes = plt.subplots(len(segs), 1, figsize=(12, max(3.5, 3.5 * len(segs))), squeeze=False, layout='constrained')
    # Use a real joint posterior draw nearest the marginal medians for innovation checks.
    pmat = np.stack([parameter_vector(post, i) for i in range(len(post['lambda_ach']))]); scale = np.maximum(pmat.std(axis=0), 1e-8)
    p = pmat[np.argmin(np.sum(((pmat - np.median(pmat, axis=0)) / scale)**2, axis=1))]
    for j, (s, g) in enumerate(zip(segs, groups)):
        xs = []; sims = []; det = []
        for i in idx:
            v = parameter_vector(post, i); xs.append(smooth_draw(s, g, v, rng))
            lam, cout, sy, sp, r = v[:5]; rate = v[5 + g]
            lam_i = interval_rates(s.o[:-1], lam, r)
            # Replicate observations conditional only on segment initial reading if usable, not future readings.
            if s.good[0]:
                var = 1 / (1 / INIT_SD**2 + 1 / (sy * s.scale[0])**2); mean = var * (INIT_MEAN / INIT_SD**2 + s.y[0] / (sy * s.scale[0])**2)
            else: mean, var = INIT_MEAN, INIT_SD**2
            x0 = mean + np.sqrt(var) * rng.normal(); x = future_path(x0, s.dt, s.o[:-1], lam_i, cout, rate, sp, rng.normal(size=len(s.dt)))
            sims.append(x + sy * s.scale * rng.normal(size=len(s.y)))
            det.append(simulate(mean, s.dt, lam_i, cout, rate * s.o[:-1]))
        xl, xm, xh = np.quantile(xs, [.05, .5, .95], axis=0); rl, rm, rh = np.quantile(sims, [.05, .5, .95], axis=0); dm = np.median(det, axis=0)
        _, _, _, _, _, inn = filter_segment(s.y, s.dt, s.o[:-1], s.good, s.scale, g, p)
        ok = s.good.copy(); ok[0] = False
        occ_obs = np.r_[False, s.o[:-1] == 1] & ok
        rows.append(dict(segment=s.name, innovation_sd=float(np.nanstd(inn)), innovation_mean=float(np.nanmean(inn)),
                         innovation_acf1=acf(inn, 1), innovation_acf60=acf(inn, 60), innovation_acf240=acf(inn, 240),
                         deterministic_rmse=float(np.sqrt(np.mean((dm[ok] - s.y[ok])**2))),
                         replication_coverage90=float(np.mean((s.y[ok] >= rl[ok]) & (s.y[ok] <= rh[ok]))),
                         replication_coverage90_occupied=float(np.mean((s.y[occ_obs] >= rl[occ_obs]) & (s.y[occ_obs] <= rh[occ_obs]))) if occ_obs.any() else np.nan,
                         latent_negative_fraction=float(np.mean(np.asarray(xs) < 0))))
        allrows.append(pd.DataFrame(dict(segment=s.name, date=s.frame.date, measured=s.y, usable=s.good, latent_median=xm, latent_lo=xl, latent_hi=xh,
                                         replicate_median=rm, replicate_lo=rl, replicate_hi=rh, deterministic_median=dm, innovation=inn)))
        ax = axes[j, 0]; ax.plot(s.frame.date, s.y, color='0.5', lw=.65, label='Measured'); ax.plot(s.frame.date, dm, color='#b45309', lw=1, label='Deterministic mean dynamics')
        ax.plot(s.frame.date, xm, color='#087f8c', lw=.8, label='Smoothed latent median (in-sample)'); ax.fill_between(s.frame.date, rl, rh, color='#087f8c', alpha=.12, label='90% replicated reading interval')
        ax.set(title=s.name, ylabel='CO₂ (ppm)'); ax.legend(fontsize=8, ncol=2, loc='upper right')
    pd.DataFrame(rows).to_csv(out / 'posterior_checks.csv', index=False); pd.concat(allrows).to_csv(out / 'training_trajectories.csv', index=False)
    fig.savefig(out / 'training_fit.png', dpi=150); plt.close(fig)


def identifiability(post, config, out, cf_day='2015-02-09'):
    """Posterior spread, prior-to-posterior contraction and dependence between ventilation and generation."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    f = model_flags(config['model']); r = r_draws(post); lam = post['lambda_ach']
    days = [str(d) for d in post['days']]
    cols = {'lambda_empty': lam, 'r_occ': r, 'lambda_occupied': lam * r, 'cout': post['cout'], 'sigma_y': post['sigma_y'],
            'sigma_p': post['sigma_p'], 'g_pop': post['g_pop'], 'tau_g': post['tau_g']}
    for j, d in enumerate(days): cols[f'g_{d}'] = post['g_day'][:, j]
    df = pd.DataFrame(cols)
    varying = [c for c in df if np.std(df[c]) > 0]
    corr = df[varying].corr(); corr.to_csv(out / 'posterior_correlations.csv')
    summary = {c: dict(median=float(df[c].median()), q05=float(df[c].quantile(.05)), q95=float(df[c].quantile(.95)), sd=float(df[c].std()))
               for c in df}
    contraction = {'log_lambda_empty': float(1 - np.var(np.log(lam)) / config['lambda_logsd']**2)}
    if f['split']: contraction['log_r_occ'] = float(1 - np.var(np.log(r)) / config.get('r_logsd', .5)**2)
    gcol = f'g_{cf_day}' if f'g_{cf_day}' in df and f['daily'] else 'g_pop'
    key = {}
    for c in ('lambda_empty', 'lambda_occupied', 'r_occ'):
        key[f'corr({c},{gcol})'] = float(corr.loc[c, gcol]) if c in corr and gcol in corr else None
    key['corr(lambda_empty,r_occ)'] = float(corr.loc['lambda_empty', 'r_occ']) if 'r_occ' in corr else None
    payload = dict(model=config['model'], fixed_sigma_y=config.get('fixed_sigma_y'), draws=int(len(lam)),
                   summary=summary, prior_to_posterior_contraction=contraction, key_correlations=key,
                   note='contraction = 1 - posterior variance / prior variance on the log scale; near 0 means the data add little')
    (out / 'identifiability.json').write_text(json.dumps(payload, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    axes[0].scatter(lam, lam * r, s=4, alpha=.2); axes[0].set(xlabel='λ unoccupied (ACH)', ylabel='λ occupied (ACH)', title='Ventilation rates')
    axes[1].scatter(lam * r, df[gcol], s=4, alpha=.2); axes[1].set(xlabel='λ occupied (ACH)', ylabel=f'{gcol} (ppm/h)', title='Ventilation vs generation')
    fig.savefig(out / 'parameter_dependence.png', dpi=150); plt.close(fig)
    return payload


def decay_diagnostics(segs, out):
    """Descriptive long vacancy decay fits, not extra independent likelihood data."""
    from scipy.optimize import least_squares
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in segs:
        o = s.o; starts = np.flatnonzero(np.diff(np.r_[1., o]) == -1)
        for i in starts:
            e = i + 1
            while e < len(o) and o[e] == 0: e += 1
            if s.t[e - 1] - s.t[i] < 3 or not s.good[i] or s.y[i] < 650: continue
            ix = np.arange(i, e); ix = ix[(s.t[ix] - s.t[i] <= 12) & s.good[ix]]
            t = s.t[ix] - s.t[i]; y = s.y[ix]
            if len(y) < 20: continue
            fit = least_squares(lambda p: p[1] + (p[2] - p[1]) * np.exp(-p[0] * t) - y,
                                [.5, 440, y[0]], bounds=([.001, 200, 250], [10, 1500, 3500]))
            rows.append(dict(segment=s.name, start=str(s.frame.date.iloc[i]), hours=float(t[-1]), n=len(y),
                             lambda_ach=float(fit.x[0]), cout=float(fit.x[1]), initial=float(fit.x[2]),
                             rmse=float(np.sqrt(np.mean(fit.fun**2))), optimizer_success=bool(fit.success)))
    pd.DataFrame(rows, columns=['segment', 'start', 'hours', 'n', 'lambda_ach', 'cout', 'initial', 'rmse', 'optimizer_success']).to_csv(out / 'vacancy_decays.csv', index=False)

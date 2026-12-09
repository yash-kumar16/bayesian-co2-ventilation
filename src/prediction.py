"""Task 2: frozen-parameter conditional prediction; no test-time parameter fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ._jit import njit
from .physics import transition, simulate
from .bayes import sample_indices, r_draws
from .kalman import INIT_MEAN, INIT_SD, filter_segment


@njit(cache=True)
def future_path(c0, dt, occ, lam, cout, g, sp, z):
    """lam: per-interval air-change rates (array); g: per-interval generation (array)."""
    x = np.empty(len(dt) + 1); x[0] = c0
    for i in range(len(dt)):
        a, h = transition(lam[i], dt[i])
        x[i + 1] = cout + (x[i] - cout) * a + h * (g[i] * occ[i] + sp * z[i] / np.sqrt(dt[i]))
    return x


def rates(occ, lam_empty, r):
    """Vectorised per-interval rates: r*lambda_empty while occupied (exact copy of lambda_empty when r = 1)."""
    return lam_empty * np.where(occ == 1, r, 1.)


def new_generation(seg, post, i, rng):
    """New independent daily effects from population, even if dates overlap another room."""
    days, inv = np.unique(seg.day[:-1], return_inverse=True)
    r = post['g_pop'][i] * np.exp(post['tau_g'][i] * rng.standard_normal(len(days)))
    return r[inv]


def initial_moments(y, sy):
    v = 1 / (1 / INIT_SD**2 + 1 / sy**2)
    return v * (INIT_MEAN / INIT_SD**2 + y / sy**2), v


def score(y, p, threshold):
    ok = np.isfinite(y) & np.isfinite(p); y = y[ok]; p = p[ok]
    if not len(y): return dict(n=0, acceptable25=np.nan, mae=np.nan, rmse=np.nan, recall=np.nan, precision=np.nan)
    e = p - y; actual = y > threshold; detected = p > threshold
    return dict(n=len(y), acceptable25=float(np.mean(np.abs(e) <= .25 * y)), mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))), recall=float(np.sum(actual & detected) / actual.sum()) if actual.any() else np.nan,
                precision=float(np.sum(actual & detected) / detected.sum()) if detected.any() else np.nan)


def rolling_decay(lam_empty, r, elapsed, elapsed_occupied):
    """exp(-integral of the rate) between origin and target.

    integral = lambda_empty * (elapsed + (r - 1) * occupied time); with r = 1 the
    correction is exactly zero, so this equals the shared-rate exp(-lambda * elapsed).
    """
    return np.exp(-lam_empty[:, None] * (elapsed[None, :] + (r[:, None] - 1) * elapsed_occupied[None, :]))


def evaluate(segs, post, out, seed=2032, n_draws=500, threshold=1000., constant=450., horizons=(1, 15, 60, 240)):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed)
    idx = sample_indices(post, n_draws, rng); frames = []; rows = []; roll = []
    rr = r_draws(post)
    fig, axes = plt.subplots(len(segs), 1, figsize=(12, max(3.5, 3.5 * len(segs))), squeeze=False, layout='constrained')
    for j, seg in enumerate(segs):
        y = seg.y; dt = seg.dt; o = seg.o; t = seg.t; n = len(y)
        if not np.isfinite(y[0]): raise ValueError('First test observation missing: choose a documented initial condition')
        sims = np.empty((len(idx), n)); means = np.empty_like(sims)
        for k, i in enumerate(idx):
            lam, cout, sy, sp = [post[a][i] for a in ['lambda_ach', 'cout', 'sigma_y', 'sigma_p']]
            lam_i = rates(o[:-1], lam, rr[i])
            g = new_generation(seg, post, i, rng)
            m, v = initial_moments(y[0], sy)
            x = future_path(m + np.sqrt(v) * rng.normal(), dt, o[:-1], lam_i, cout, g, sp, rng.normal(size=n - 1))
            sims[k] = x + sy * rng.normal(size=n)  # predictive readings; nominal range noise, no future y
            means[k] = simulate(0., dt, lam_i, cout, g * o[:-1])
        # primary point prediction = posterior predictive median, intervals for measured CO2
        lo, mid, hi = np.quantile(sims, [.05, .5, .95], axis=0)
        lo[0] = mid[0] = hi[0] = np.nan
        frame = pd.DataFrame(dict(segment=seg.name, date=seg.frame.date, observed=y, occupancy=o,
                                  median=mid, lo90=lo, hi90=hi))
        frames.append(frame)
        for label, mask in [('all', np.ones(n, bool)), ('occupied', o == 1), ('unoccupied', o == 0), ('above_threshold', y > threshold)]:
            mask = mask & np.isfinite(y) & np.isfinite(mid)
            row = score(y[mask], mid[mask], threshold)
            row.update(segment=seg.name, subset=label, method='open_loop', coverage90=float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask]))) if mask.any() else np.nan,
                       mean_interval_width=float(np.mean(hi[mask] - lo[mask])) if mask.any() else np.nan)
            rows.append(row)
        ax = axes[j, 0]; ax.plot(seg.frame.date, y, color='0.25', lw=.8, label='Measured')
        ax.plot(seg.frame.date, mid, color='#087f8c', lw=1, label='Open-loop median')
        ax.fill_between(seg.frame.date, lo, hi, color='#087f8c', alpha=.16, label='90% pointwise predictive interval')
        ax.axhline(threshold, color='#b91c1c', ls='--', lw=1, label='Threshold'); ax.set(title=seg.name, ylabel='CO₂ (ppm)'); ax.legend(loc='upper left', fontsize=8, ncol=2)
        # rolling conditional mean, reset from current y; future observed occupancy is assumed supplied.
        # m[t+h] + exp(-integral of rate)*(y[t]-m[t]) is exact for piecewise-constant rates.
        occ_time = np.r_[0., np.cumsum(o[:-1] * dt)]
        for h in horizons:
            if h >= n: continue
            origin = y[:-h]; target = y[h:]; elapsed = t[h:] - t[:-h]; elapsed_occ = occ_time[h:] - occ_time[:-h]
            predictions = means[:, h:] + rolling_decay(post['lambda_ach'][idx], rr[idx], elapsed, elapsed_occ) * (origin[None, :] - means[:, :-h])
            pred = np.mean(predictions, axis=0); common = np.isfinite(origin) & np.isfinite(target)
            for method, pp in [('physical_rolling', pred), ('persistence', origin)]:
                roll.append(dict(segment=seg.name, horizon_steps=h, median_minutes=float(np.median(elapsed) * 60), method=method,
                                 **score(target[common], pp[common], threshold)))
    df = pd.concat(frames, ignore_index=True); df.to_csv(out / 'predictions.csv', index=False)
    y = df.observed.to_numpy(); p = df['median'].to_numpy(); mask = np.isfinite(y) & np.isfinite(p)
    row = score(y[mask], p[mask], threshold)
    row.update(segment='ALL', subset='all', method='open_loop', coverage90=float(np.mean((y[mask] >= df.lo90.to_numpy()[mask]) & (y[mask] <= df.hi90.to_numpy()[mask]))),
               mean_interval_width=float(np.mean((df.hi90 - df.lo90).to_numpy()[mask])))
    rows.append(row); rows.append(dict(segment='ALL', subset='all', method='training_constant', **score(y[mask], np.full(mask.sum(), constant), threshold)))
    # Descriptive evaluation of baseline drift after predictions frozen, not used as model input.
    vacant = df.loc[(df.occupancy == 0) & (pd.to_datetime(df.date).dt.hour < 7)].copy()
    vacant['day'] = pd.to_datetime(vacant.date).dt.date
    vacant.groupby('day')['observed'].agg(['count', 'median']).to_csv(out / 'overnight_medians.csv')
    # Explain misses with descriptive, post-prediction breakdowns; do not refit on them.
    detail = df.loc[mask].copy()
    detail['day'] = pd.to_datetime(detail.date).dt.date
    detail['error'] = detail['median'] - detail.observed
    detail['acceptable25'] = detail.error.abs() <= .25 * detail.observed
    detail['false_negative'] = (detail.observed > threshold) & (detail['median'] <= threshold)
    detail['big_jump'] = df.groupby('segment')['observed'].diff().abs().gt(100).loc[detail.index]
    detail.groupby(['day', 'occupancy']).agg(n=('observed', 'size'), acceptable25=('acceptable25', 'mean'),
        mean_signed_error=('error', 'mean'), mae=('error', lambda x: x.abs().mean()),
        missed_high=('false_negative', 'sum'), jumps_over_100=('big_jump', 'sum')).to_csv(out / 'misses_by_day_occupancy.csv')
    pd.DataFrame(rows).to_csv(out / 'prediction_metrics.csv', index=False)
    pd.DataFrame(roll).to_csv(out / 'rolling_metrics.csv', index=False)
    fig.savefig(out / 'prediction.png', dpi=160); plt.close(fig)
    return row


def one_step_log_score(segs, post, out=None, n_draws=500, seed=2034):
    """Out-of-sample one-step-ahead log predictive density with frozen parameters.

    For each posterior draw: draw new daily generation rates from the training population,
    run the Kalman filter through the evaluation data (the state is updated by each reading,
    the parameters never are) and sum the log density of each reading given the past.
    The first usable reading of each segment (dominated by the diffuse initial state) and
    flagged readings are excluded. The joint score is log mean_s exp(L_s): the posterior
    predictive density of the whole evaluation sequence. Higher is better.
    """
    rng = np.random.default_rng(seed); idx = sample_indices(post, n_draws, rng); rr = r_draws(post)
    totals = np.zeros(len(idx)); n_obs = 0
    for k, i in enumerate(idx):
        tot = 0.; count = 0
        for seg in segs:
            days, inv = np.unique(seg.day[:-1], return_inverse=True)
            g = post['g_pop'][i] * np.exp(post['tau_g'][i] * rng.standard_normal(len(days)))
            p = np.r_[post['lambda_ach'][i], post['cout'][i], post['sigma_y'][i], post['sigma_p'][i], rr[i], g]
            _, _, _, _, vp, inn = filter_segment(seg.y, seg.dt, seg.o[:-1], seg.good, seg.scale, inv.astype(np.int64), p)
            s = vp + (post['sigma_y'][i] * seg.scale)**2
            ld = -.5 * (np.log(2 * np.pi * s) + inn**2)
            use = seg.good.copy(); use[np.flatnonzero(use)[:1]] = False
            tot += float(np.sum(ld[use])); count += int(use.sum())
        totals[k] = tot; n_obs = count
    mx = totals.max(); joint = float(mx + np.log(np.mean(np.exp(totals - mx))))
    result = dict(n_observations=n_obs, n_draws=int(len(idx)), joint_log_predictive_density=joint,
                  per_observation=joint / n_obs, mean_draw_log_density_per_observation=float(totals.mean() / n_obs),
                  excluded_flagged=int(sum((~s_.good).sum() for s_ in segs)),
                  note='one-step-ahead filtering score, parameters frozen from the training fit; higher is better')
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'one_step_log_score.json').write_text(json.dumps(result, indent=2))
    return result

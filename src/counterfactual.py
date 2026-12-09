"""Task 3: posterior historical abduction, action and prediction.

For each sampled latent day and parameters, infer a constant total source on each
interval, then retain it after an added lambda. For that interpolation, maxima
occur at endpoints, even if effective sources can be negative.

Ventilation: the factual rate on interval i is lambda_empty * (r if occupied else 1)
(r = 1 for shared models). The intervention adds the SAME constant delta to every
interval from the first occupied minute to the end of the calendar day, occupied or not.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ._jit import njit
from .physics import abduct, intervene, simulate, transition
from .kalman import smooth_draw
from .bayes import sample_indices, parameter_vector, r_draws


@njit(cache=True)
def maximum(x, dt, lam, cout, u, start, delta):
    peak = np.max(x[:start + 1]); c = x[start]
    for i in range(start, len(dt)):
        a, h = transition(lam[i] + delta, dt[i]); c = cout + (c - cout) * a + h * u[i]
        peak = max(peak, c)
    return peak


@njit(cache=True)
def thresholds(paths, dt, lams, couts, sources, start, limit, grid, tol):
    n = len(paths); req = np.full(n, np.inf); counts = np.zeros(len(grid), np.int64); violations = 0
    for s in range(n):
        prev = np.inf; monotonic = True
        for j in range(len(grid)):
            v = maximum(paths[s], dt, lams[s], couts[s], sources[s], start, grid[j])
            if v < limit: counts[j] += 1
            if v > prev + 1e-6: monotonic = False
            prev = v
        if not monotonic: violations += 1
        if maximum(paths[s], dt, lams[s], couts[s], sources[s], start, 0.) < limit:
            req[s] = 0.; continue
        if prev >= limit: continue
        lo = 0.; hi = grid[-1]
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if maximum(paths[s], dt, lams[s], couts[s], sources[s], start, mid) < limit: hi = mid
            else: lo = mid
        req[s] = hi  # strict feasible upper bracket
    return req, counts, violations


def locate_day(segs, day):
    target = str(pd.Timestamp(day).date()); found = []
    for j, s in enumerate(segs):
        idx = np.flatnonzero(s.day == target)
        if len(idx): found.append((j, s, idx))
    if len(found) != 1: raise ValueError('Counterfactual date must belong to one contiguous segment')
    j, s, idx = found[0]; dates = s.frame.date.iloc[idx]
    midnight = pd.Timestamp(target)
    if dates.iloc[0] - midnight > pd.Timedelta(seconds=61) or midnight + pd.Timedelta(days=1) - dates.iloc[-1] > pd.Timedelta(seconds=61):
        raise ValueError('Counterfactual day is not fully covered by measurements')
    # Include next midnight if available; otherwise final <=61s to midnight is extrapolated with final occupancy and last inferred source.
    if idx[-1] + 1 < len(s.y) and s.frame.date.iloc[idx[-1] + 1] == midnight + pd.Timedelta(days=1):
        idx = np.r_[idx, idx[-1] + 1]
    occ = s.o[idx]; occupied = np.flatnonzero((occ == 1) & (s.day[idx] == target))
    if not len(occupied): raise ValueError('Counterfactual day has no occupied reading')
    return j, s, idx, int(occupied[0])


def counterfactual(segs, groups, post, out, day='2015-02-09', limit=1000., prob=.9, volume=72.27675,
                   seed=2033, n_draws=500, cap=5., grid_step=.1, ratios=(.5, 1., 2.), high_bias=150., meta=None):
    if not 0 < prob < 1 or cap <= 0 or grid_step <= 0 or limit <= 0: raise ValueError('Invalid intervention settings')
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed)
    j, s, idx, start = locate_day(segs, day); draws = sample_indices(post, n_draws, rng)
    target_group = groups[j][idx[start]] if idx[start] < len(groups[j]) else 0
    raw = s.y[idx]; dates = s.frame.date.iloc[idx].reset_index(drop=True); dt = np.diff(s.t[idx]); occ = s.o[idx][:-1]
    paths = np.stack([smooth_draw(s, groups[j], parameter_vector(post, i), rng)[idx] for i in draws])
    lam0 = post['lambda_ach'][draws]; rdraw = r_draws(post)[draws]; couts = post['cout'][draws]
    # Complete the calendar-day boundaries when timestamps are offset by <=61 seconds.
    midnight = pd.Timestamp(day).normalize(); end = midnight + pd.Timedelta(days=1)
    if dates.iloc[0] > midnight:
        # Pre-start maximum not observed in this short edge interval; assume flat extension, disclose.
        dt = np.r_[(dates.iloc[0] - midnight).total_seconds() / 3600, dt]; paths = np.column_stack([paths[:, 0], paths]); raw = np.r_[np.nan, raw]
        dates = pd.concat([pd.Series([midnight]), dates], ignore_index=True); occ = np.r_[s.o[idx[0]], occ]; start += 1
    if dates.iloc[-1] < end:
        lastdt = (end - dates.iloc[-1]).total_seconds() / 3600
        last_rate = lam0 * np.where(occ[-1] == 1, rdraw, 1.)               # final observed interval
        ext_rate = lam0 * np.where(s.o[idx[-1]] == 1, rdraw, 1.)           # extension interval
        extension = []
        for k in range(len(draws)):
            lastu = abduct(paths[k, -2:], dt[-1:], np.array([last_rate[k]]), couts[k])[0]
            a, h = transition(ext_rate[k], lastdt); extension.append(couts[k] + (paths[k, -1] - couts[k]) * a + h * lastu)
        paths = np.column_stack([paths, extension]); dt = np.r_[dt, lastdt]; raw = np.r_[raw, np.nan]; occ = np.r_[occ, s.o[idx[-1]]]
        dates = pd.concat([dates, pd.Series([end])], ignore_index=True)
    # Factual per-draw, per-interval rates under the fitted model (exactly lambda_empty when r = 1).
    base = lam0[:, None] * np.where(occ[None, :] == 1, rdraw[:, None], 1.)
    window = dict(start=str(dates.iloc[start]), end=str(dates.iloc[-1]), intervals=int(len(dt) - start),
                  unoccupied_intervals=int(np.sum(occ[start:] == 0)), occupied_intervals=int(np.sum(occ[start:] == 1)),
                  rule='delta added to every interval from the first occupied minute to the end of the day, occupied or not')
    grid = np.linspace(0, cap, int(np.ceil(cap / grid_step)) + 1); summary = []; base_row = None
    scenarios = [('posterior', None, paths)] + [(f'ratio_{r:g}', float(r), paths) for r in dict.fromkeys(ratios)]
    if high_bias > 0:
        # Conditional structural sensitivity, not a calibrated posterior: possible under-reading near range.
        scenarios.append(('high_peak_bias', None, paths + high_bias * np.clip((paths - 1800) / 200, 0, 1)))
    for label, r, scenario_paths in scenarios:
        # posterior: fitted occupied/unoccupied ratio per draw; ratio_x: occupied rate forced to x * lambda_empty
        lams = base if r is None else lam0[:, None] * np.where(occ[None, :] == 1, r, 1.) * np.ones((len(draws), len(dt)))
        sources = np.stack([abduct(x, dt, l, c) for x, l, c in zip(scenario_paths, lams, couts)])
        req, counts, violations = thresholds(scenario_paths, dt, lams, couts, sources, start, limit, grid, 1e-4)
        # For non-monotone draws, per-draw bisection is not defensible. Use earliest feasible grid point instead.
        required = int(np.ceil(prob * len(draws)))
        feasible_grid = np.flatnonzero(counts >= required)
        if violations:
            delta = float(grid[feasible_grid[0]]) if len(feasible_grid) else None
            method = 'grid only (monotonicity violations; not continuous global optimum)'
        else:
            q = np.sort(req)[required - 1]
            delta = float(q) if np.isfinite(q) else None
            method = 'empirical quantile of strict feasible brackets; monotonicity checked on grid'
        minimum = delta
        if delta is not None:
            if not violations: delta = min(cap, float(np.ceil(delta * 100 - 1e-10) / 100))
            maxima = np.array([maximum(x, dt, l, c, u, start, delta) for x, l, c, u in zip(scenario_paths, lams, couts, sources)])
            actual = float(np.mean(maxima < limit)); mcse = float(np.sqrt(actual * (1 - actual) / len(draws)))
            if actual < prob: raise RuntimeError('Numerical chance constraint failed verification')
        else: actual = None; mcse = None
        ratio_used = rdraw if r is None else np.full(len(draws), r)
        row = dict(scenario=label, ratio_source='posterior' if r is None else 'fixed', occupied_rate_ratio=float(np.median(ratio_used)),
                   minimum_ach_bracket=minimum, additional_ach=delta, additional_m3_h=None if delta is None else delta * volume,
                   success_fraction=actual, nominal_mcse_iid=mcse, draws=len(draws), max_tested_ach=cap,
                   success_at_cap=float(counts[-1] / len(draws)), preintervention_failure_fraction=float(np.mean(np.max(scenario_paths[:, :start + 1], axis=1) >= limit)),
                   nonmonotone_draws_on_grid=int(violations), method=method, negative_source_fraction=float(np.mean(sources[:, start:] < 0)))
        summary.append(row)
        pd.DataFrame(dict(delta=grid, success=counts / len(draws))).to_csv(out / f'probability_{label}.csv', index=False)
        if label == 'posterior':
            base_row = row
            pd.DataFrame(dict(draw_index=draws, lambda_ach=lam0, r_occ=rdraw, lambda_occupied=lam0 * rdraw, cout=couts,
                              required_delta=req if not violations else np.full_like(req, np.nan))).to_csv(out / 'per_draw_delta.csv', index=False)
            if delta is not None:
                cf = np.stack([intervene(x, dt, l, c, u, start, delta) for x, l, c, u in zip(paths, lams, couts, sources)])
                lo, med, hi = np.quantile(cf, [.05, .5, .95], axis=0)
            else: lo = med = hi = np.full(len(dates), np.nan)
            fl, fm, fh = np.quantile(paths, [.05, .5, .95], axis=0)
            pd.DataFrame(dict(date=dates, observed=raw, factual_lo=fl, factual_median=fm, factual_hi=fh,
                              counterfactual_lo=lo, counterfactual_median=med, counterfactual_hi=hi)).to_csv(out / 'trajectory.csv', index=False)
            fig, ax = plt.subplots(figsize=(10, 4), layout='constrained'); ax.plot(dates, raw, color='0.65', lw=.7, label='Recorded')
            ax.plot(dates, fm, color='0.20', lw=1.1, label='Reconstructed historical concentration')
            if delta is not None:
                ax.plot(dates, med, color='#087f8c', lw=1.7, label=f'With +{delta:.3f} ACH')
                ax.fill_between(dates, lo, hi, color='#087f8c', alpha=.18, label='90% pointwise interval')
            ax.axhline(limit, color='#b91c1c', ls='--', lw=1, label=f'{limit:g} ppm target')
            ax.axvline(dates.iloc[start], color='0.35', ls=':', lw=1, label='Intervention begins')
            ax.set(ylabel='CO₂ (ppm)', xlabel='Time', title=f'{day}: historical counterfactual'); ax.legend(fontsize=8, ncol=2, loc='upper left')
            fig.savefig(out / 'manager_figure.png', dpi=180); plt.close(fig)
    pd.DataFrame(summary).to_csv(out / 'ventilation_sensitivity.csv', index=False)
    # Illustrate different estimand: deterministic daily mean forcing, conditioned at intervention start.
    typical = []
    for k, i in enumerate(draws):
        gpop = post['g_pop'][i]; gday = post['g_day'][i, target_group]
        for label, g in [('population_median_generation', gpop), ('historical_daily_generation', gday)]:
            l = base[k]; u = g * occ
            x = paths[k].copy(); x[start:] = simulate(x[start], dt[start:], l[start:], couts[k], u[start:])
            req, _, _ = thresholds(x[None, :], dt, l[None, :], couts[k:k + 1], u[None, :], start, limit, grid, 1e-4)
            typical.append(dict(draw=int(i), scenario=label, required_delta=req[0]))
    alternatives = pd.DataFrame(typical); alternatives.to_csv(out / 'alternative_estimands.csv', index=False)
    alt_summary = []
    for label, table in alternatives.groupby('scenario'):
        q = np.sort(table.required_delta.to_numpy())[int(np.ceil(prob * len(table))) - 1]
        alt_summary.append(dict(scenario=label, minimum_ach_bracket=float(q) if np.isfinite(q) else None,
                                fraction_unresolved_at_cap=float(np.mean(~np.isfinite(table.required_delta)))))
    pd.DataFrame(alt_summary).to_csv(out / 'alternative_estimands_summary.csv', index=False)
    payload = dict(date=day, intervention_start=str(dates.iloc[start]), threshold=limit, required_probability=prob,
                   meta=meta or {}, intervention_window=window,
                   primary=base_row, sensitivities=summary, assumptions=['piecewise constant inferred total effective source per interval',
                      'same source under intervention; added incoming air has same Cout',
                      'primary uses the fitted ventilation structure (r per posterior draw; r = 1 for shared models); ratio_x rows force the occupied rate to x * lambda_empty and re-abduct: structural sensitivity, not refitted posteriors',
                      'delta is added on every interval from the first occupied minute to the end of the day, including unoccupied intervals',
                      'minute endpoint maximum exact for piecewise constant forcing; brief midnight edge extensions if needed',
                      'no new measurement noise or process shocks for historical counterfactual; sampled latent paths preserve historical uncertainty',
                      f'high_peak_bias adds up to {high_bias:g} ppm to factual latent states between 1800 and 2000 ppm; scenario, not an estimated sensor bias'])
    (out / 'counterfactual.json').write_text(json.dumps(payload, indent=2))
    return payload

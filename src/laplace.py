"""Laplace (Gaussian) approximation to the same posterior that PyMC samples.

Purpose: fast, deterministic development runs, sensitivity sweeps, interview-time
reruns and a cross-check of NUTS. It is an APPROXIMATION and never a substitute for
the final NUTS posterior:

* the posterior mode is found in an unconstrained space (log transforms and the
  interval transform for Cout, as in PyMC, with their Jacobian terms) using the exact
  Kalman likelihood and its analytic gradient. Daily generation effects are CENTRED
  (log g_j ~ N(log g_pop, tau^2)): each day's g is pinned by hundreds of readings, and
  in non-centred coordinates that makes the posterior a curved ridge a Gaussian cannot
  follow (draws of g then leave the data-supported values);
* the covariance is the inverse Hessian at that mode (central differences of the
  analytic gradient);
* skewness, heavy tails and funnels (tau_g; sigma_y near its 1 ppm floor) are ignored.

Outputs use the same posterior.npz keys as NUTS so every downstream stage runs unchanged.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .kalman import pack, loglike_packed, gradient_packed
from .bayes import day_groups, model_flags, prior_center, sigma_y_scale

C_LO, C_HI = 250., 800.


class Spec:
    """Unconstrained parameterisation, log prior (with Jacobians) and chain rule."""

    def __init__(self, config, n_groups):
        self.f = model_flags(config['model']); self.G = n_groups
        self.lam_mu = np.log(config['lambda_median']); self.lam_sd = config['lambda_logsd']
        self.r_sd = config.get('r_logsd', .5); self.fixed_sy = config.get('fixed_sigma_y')
        self.sy_scale = sigma_y_scale(config); self.g_mu = np.log(prior_center(config['volume']))
        names = ['log_lambda', 'cout_logit']
        if self.fixed_sy is None: names.append('log_sigma_y_raw')
        if not self.f['iid']: names.append('log_sigma_p')
        if self.f['split']: names.append('log_r')
        names.append('log_g_pop')
        if self.f['daily']: names += ['log_tau'] + [f'log_g_{j}' for j in range(n_groups)]
        self.names = names; self.ix = {n: i for i, n in enumerate(names)}

    def initial(self, lam0=.5):
        th = np.zeros(len(self.names)); ix = self.ix
        th[ix['log_lambda']] = np.log(lam0)
        th[ix['cout_logit']] = np.log((440 - C_LO) / (C_HI - 440))
        if 'log_sigma_y_raw' in ix: th[ix['log_sigma_y_raw']] = np.log(2.)
        if 'log_sigma_p' in ix: th[ix['log_sigma_p']] = np.log(40.)
        th[ix['log_g_pop']] = self.g_mu
        if 'log_tau' in ix:
            th[ix['log_tau']] = np.log(.3); th[ix['log_g_0']:ix['log_g_0'] + self.G] = self.g_mu
        return th

    def bounds(self):
        b = {'log_lambda': (np.log(.01), np.log(20.)), 'cout_logit': (-12., 12.), 'log_sigma_y_raw': (-14., np.log(400.)),
             'log_sigma_p': (np.log(.1), np.log(5000.)), 'log_r': (np.log(.05), np.log(20.)),
             'log_g_pop': (np.log(5.), np.log(2e4)), 'log_tau': (-9., 2.)}
        return [b.get(n, (-8., 8.)) for n in self.names]

    def unpack(self, th):
        ix = self.ix
        lam = np.exp(th[ix['log_lambda']])
        sg = 1 / (1 + np.exp(-th[ix['cout_logit']])); cout = C_LO + (C_HI - C_LO) * sg
        sy = float(self.fixed_sy) if self.fixed_sy is not None else 1 + np.exp(th[ix['log_sigma_y_raw']])
        sp = 0. if self.f['iid'] else np.exp(th[ix['log_sigma_p']])
        r = np.exp(th[ix['log_r']]) if self.f['split'] else 1.
        gpop = np.exp(th[ix['log_g_pop']])
        if self.f['daily']:
            tau = np.exp(th[ix['log_tau']]); g = np.exp(th[ix['log_g_0']:ix['log_g_0'] + self.G]); z = (np.log(g) - np.log(gpop)) / tau
        else:
            tau = 0.; z = np.zeros(self.G); g = np.full(self.G, gpop)
        return np.r_[lam, cout, sy, sp, r, g], dict(sg=sg, gpop=gpop, tau=tau, z=z, g=g)

    def logprior(self, th, aux):
        ix = self.ix; lp = 0.; d = np.zeros_like(th)
        a = th[ix['log_lambda']]; lp -= (a - self.lam_mu)**2 / (2 * self.lam_sd**2); d[ix['log_lambda']] = -(a - self.lam_mu) / self.lam_sd**2
        b = ix['cout_logit']; sg = aux['sg']; cout = C_LO + (C_HI - C_LO) * sg; dc = (C_HI - C_LO) * sg * (1 - sg)
        lp += -(cout - 420)**2 / (2 * 60**2) + np.log(dc); d[b] = -(cout - 420) / 60**2 * dc + (1 - 2 * sg)
        if 'log_sigma_y_raw' in ix:
            e = th[ix['log_sigma_y_raw']]; raw = np.exp(e)
            lp += -raw**2 / (2 * self.sy_scale**2) + e; d[ix['log_sigma_y_raw']] = -raw**2 / self.sy_scale**2 + 1
        if 'log_sigma_p' in ix:
            f = th[ix['log_sigma_p']]; lp -= (f - np.log(60))**2 / 2; d[ix['log_sigma_p']] = -(f - np.log(60))
        if 'log_r' in ix:
            q = th[ix['log_r']]; lp -= q**2 / (2 * self.r_sd**2); d[ix['log_r']] = -q / self.r_sd**2
        c = th[ix['log_g_pop']]; lp -= (c - self.g_mu)**2 / (2 * .7**2); d[ix['log_g_pop']] = -(c - self.g_mu) / .7**2
        if self.f['daily']:
            # tau ~ HalfNormal(0.6) on log scale (+ Jacobian); log g_j ~ N(log g_pop, tau^2)
            t = th[ix['log_tau']]; tau = np.exp(t); sl = slice(ix['log_g_0'], ix['log_g_0'] + self.G)
            dev = th[sl] - c
            lp += -tau**2 / (2 * .6**2) + t - self.G * t - np.sum(dev**2) / (2 * tau**2)
            d[ix['log_tau']] = -tau**2 / .6**2 + 1 - self.G + np.sum(dev**2) / tau**2
            d[ix['log_g_pop']] += np.sum(dev) / tau**2
            d[sl] = -dev / tau**2
        return lp, d

    def chain(self, th, gp, aux):
        ix = self.ix; d = np.zeros_like(th); p, _ = self.unpack(th)
        d[ix['log_lambda']] = gp[0] * p[0]
        d[ix['cout_logit']] = gp[1] * (C_HI - C_LO) * aux['sg'] * (1 - aux['sg'])
        if 'log_sigma_y_raw' in ix: d[ix['log_sigma_y_raw']] = gp[2] * (p[2] - 1)
        if 'log_sigma_p' in ix: d[ix['log_sigma_p']] = gp[3] * p[3]
        if 'log_r' in ix: d[ix['log_r']] = gp[4] * p[4]
        gg = gp[5:] * aux['g']
        if self.f['daily']:
            d[ix['log_g_0']:ix['log_g_0'] + self.G] = gg   # likelihood depends on g only through each day's g_j
        else:
            d[ix['log_g_pop']] = np.sum(gg)
        return d


def make_objective(spec, data):
    def neg_log_post(th):
        p, aux = spec.unpack(th)
        ll = loglike_packed(*data, p)
        if not np.isfinite(ll): return 1e300, np.zeros_like(th)
        gp = gradient_packed(*data, p)
        lp, dlp = spec.logprior(th, aux)
        return -(ll + lp), -(spec.chain(th, gp, aux) + dlp)
    return neg_log_post


def fit_map(segs, config, starts=(.5, 1.)):
    days, groups = day_groups(segs, config['model']); data = pack(segs, groups)
    spec = Spec(config, len(days)); f = make_objective(spec, data); best = None
    for lam0 in starts:
        res = minimize(f, spec.initial(lam0), jac=True, method='L-BFGS-B', bounds=spec.bounds(),
                       options=dict(maxiter=3000, maxfun=10000, ftol=1e-13, gtol=1e-7))
        if best is None or res.fun < best.fun: best = res
    return spec, f, days, groups, best


def hessian(f, th, rel=1e-4):
    H = np.empty((th.size, th.size))
    for j in range(th.size):
        h = rel * max(abs(th[j]), 1.); a = th.copy(); b = th.copy(); a[j] += h; b[j] -= h
        H[:, j] = (f(a)[1] - f(b)[1]) / (2 * h)
    return (H + H.T) / 2


def fit_laplace(segs, config, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spec, f, days, groups, res = fit_map(segs, config)
    H = hessian(f, res.x)
    eig, vec = np.linalg.eigh(H)
    floored = bool(eig.min() <= 1e-10 * max(eig.max(), 1.))
    eig_used = np.maximum(eig, 1e-10 * max(eig.max(), 1.))
    cov = (vec / eig_used) @ vec.T
    n = int(config['draws']) * int(config['chains'])
    rng = np.random.default_rng(config['seed'])
    th = res.x + rng.standard_normal((n, res.x.size)) @ (vec * np.sqrt(1 / eig_used)).T
    P = np.empty((n, 5 + len(days))); gpop = np.empty(n); tau = np.empty(n)
    for k in range(n):
        P[k], aux = spec.unpack(th[k]); gpop[k] = aux['gpop']; tau[k] = aux['tau']
    post = dict(lambda_ach=P[:, 0], cout=P[:, 1], sigma_y=P[:, 2], sigma_p=P[:, 3], r_occ=P[:, 4],
                lambda_occupied=P[:, 0] * P[:, 4], g_pop=gpop, tau_g=tau, g_day=P[:, 5:],
                days=np.asarray(days, dtype='U32'), chain=np.zeros(n, dtype=int))
    np.savez_compressed(out / 'posterior.npz', **post)
    p_map, aux_map = spec.unpack(res.x)
    rows = []
    scal = dict(lambda_ach=(P[:, 0], p_map[0]), lambda_occupied=(P[:, 0] * P[:, 4], p_map[0] * p_map[4]), r_occ=(P[:, 4], p_map[4]),
                cout=(P[:, 1], p_map[1]), sigma_y=(P[:, 2], p_map[2]), sigma_p=(P[:, 3], p_map[3]), g_pop=(gpop, aux_map['gpop']),
                tau_g=(tau, aux_map['tau']))
    for j, d in enumerate(days): scal[f'g_day[{d}]'] = (P[:, 5 + j], p_map[5 + j])
    for name, (x, m) in scal.items():
        rows.append(dict(parameter=name, map=float(m), mean=float(np.mean(x)), sd=float(np.std(x)),
                         q05=float(np.quantile(x, .05)), q50=float(np.median(x)), q95=float(np.quantile(x, .95))))
    pd.DataFrame(rows).to_csv(out / 'posterior_summary.csv', index=False)
    lo, hi = np.array(spec.bounds()).T
    at_bounds = [nm for nm, v, l, u in zip(spec.names, res.x, lo, hi) if min(v - l, u - v) < 1e-6]
    proj = np.where((res.x <= lo + 1e-9) & (res.jac > 0) | (res.x >= hi - 1e-9) & (res.jac < 0), 0., res.jac)
    diagnostics = dict(engine='laplace', approximate=True, optimizer_success=bool(res.success), optimizer_message=str(res.message),
                       iterations=int(res.nit), function_evaluations=int(res.nfev), neg_log_posterior_at_mode=float(res.fun),
                       max_abs_projected_gradient=float(np.max(np.abs(proj))), hessian_min_eigenvalue=float(eig.min()),
                       hessian_condition_number=float(eig.max() / max(eig.min(), 1e-300)), hessian_eigenvalues_floored=floored,
                       parameters_at_bounds=at_bounds, unconstrained_parameters=spec.names, draws=n,
                       mode_unconstrained=dict(zip(spec.names, map(float, res.x))),
                       laplace_sd_unconstrained=dict(zip(spec.names, map(float, np.sqrt(np.diag(cov))))),
                       passes_screen=bool(res.success and not floored and not at_bounds),
                       note='Gaussian approximation at the posterior mode; no R-hat/ESS exist. Not a substitute for NUTS.')
    (out / 'sampler_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    return post, groups, diagnostics

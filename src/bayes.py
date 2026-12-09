"""PyMC model using a compiled exact marginal Kalman likelihood and analytic gradient.

Models
------
iid, iid-daily      deterministic state, independent residual discrepancy (reference only)
pooled, daily       state-space model, one shared air-change rate
pooled-split,       state-space model, unoccupied rate lambda_empty and occupied rate
daily-split         lambda_occupied = r * lambda_empty, with r ~ LogNormal(0, r_logsd)

Every model uses the same likelihood code and parameter vector
[lambda_empty, Cout, sigma_y, sigma_p, r, g_0, ...]; the shared models fix r = 1,
which reproduces the original shared-ventilation likelihood exactly.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .kalman import pack, loglike_packed, gradient_packed
from .data import VOLUME

MODELS = ('iid', 'iid-daily', 'pooled', 'daily', 'pooled-split', 'daily-split')


def model_flags(model):
    if model not in MODELS: raise ValueError(f'unknown model {model}')
    return dict(iid=model.startswith('iid'), daily=model in ('daily', 'iid-daily', 'daily-split'),
                split=model.endswith('-split'))


def day_groups(segs, model):
    daily = model_flags(model)['daily']
    days = sorted({d for s in segs for d in s.day[:-1][s.o[:-1] == 1]}) if daily else ['pooled']
    if not days: days = ['no-occupied-days']
    mapping = {d: i for i, d in enumerate(days)}
    groups = [np.array([mapping.get(d, 0) for d in s.day[:-1]], dtype=np.int64) for s in segs]
    return days, groups


def prior_center(volume):
    # 0.004 L/s per person at 273 K, 2 nominal occupants, adjusted to 295 K.
    return 2 * .004 * (295 / 273) * 3.6e6 / volume


def sigma_y_scale(config):
    return 200. if model_flags(config['model'])['iid'] else 15.


def free_parameters(config):
    """Names of sampled (not fixed) scalar/vector quantities reported in summaries and screens."""
    f = model_flags(config['model'])
    names = ['lambda_ach', 'cout', 'g_pop']
    if config.get('fixed_sigma_y') is None: names.append('sigma_y')
    if not f['iid']: names.append('sigma_p')
    if f['split']: names += ['r_occ', 'lambda_occupied']
    if f['daily']: names += ['tau_g', 'g_day']
    else: names.append('g_day')
    return names


def likelihood_op(data):
    """Bridge to PyTensor; the gradient is of the marginal log likelihood."""
    import pytensor.tensor as pt
    from pytensor.graph.op import Op
    from pytensor.graph.basic import Apply

    class Grad(Op):
        def make_node(self, p):
            p = pt.as_tensor_variable(p).astype('float64')
            return Apply(self, [p], [pt.dvector()])

        def perform(self, node, inputs, outputs):
            outputs[0][0] = np.asarray(gradient_packed(*data, inputs[0]), dtype='float64')
    grad_op = Grad()

    class Loglike(Op):
        def make_node(self, p):
            p = pt.as_tensor_variable(p).astype('float64')
            return Apply(self, [p], [pt.dscalar()])

        def perform(self, node, inputs, outputs):
            outputs[0][0] = np.asarray(loglike_packed(*data, inputs[0]), dtype='float64')

        def grad(self, inputs, output_grads):
            return [output_grads[0] * grad_op(inputs[0])]
    return Loglike()


def build_model(segs, model, volume=VOLUME, lambda_median=.5, lambda_logsd=.9, r_logsd=.5, fixed_sigma_y=None, centred_daily=False):
    import pymc as pm
    import pytensor.tensor as pt
    f = model_flags(model)
    days, groups = day_groups(segs, model); data = pack(segs, groups)
    likelihood = likelihood_op(data)
    const = lambda v: pt.as_tensor_variable(np.float64(v))
    with pm.Model(coords={'day': days}) as m:
        # lambda_ach is the unoccupied (or, for shared models, the only) air-change rate.
        lam = pm.LogNormal('lambda_ach', mu=np.log(lambda_median), sigma=lambda_logsd)
        cout = pm.TruncatedNormal('cout', mu=420, sigma=60, lower=250, upper=800)
        if fixed_sigma_y is None:
            sy = pm.Deterministic('sigma_y', 1 + pm.HalfNormal('sigma_y_raw', sigma=200 if f['iid'] else 15))
        else:
            sy = pm.Deterministic('sigma_y', const(fixed_sigma_y))
        sp = pm.Deterministic('sigma_p', const(0)) if f['iid'] else pm.LogNormal('sigma_p', mu=np.log(60), sigma=1.)
        r = pm.LogNormal('r_occ', mu=0., sigma=r_logsd) if f['split'] else pm.Deterministic('r_occ', const(1.))
        pm.Deterministic('lambda_occupied', lam * r)
        gpop = pm.LogNormal('g_pop', mu=np.log(prior_center(volume)), sigma=.7)
        if f['daily'] and centred_daily:
            # Centred alternative: often better when every day's g is pinned by hundreds of readings.
            tau = pm.HalfNormal('tau_g', sigma=.6)
            log_g = pm.Normal('log_g_day', mu=pt.log(gpop), sigma=tau, dims='day')
            g = pm.Deterministic('g_day', pt.exp(log_g), dims='day')
        elif f['daily']:
            tau = pm.HalfNormal('tau_g', sigma=.6)
            z = pm.Normal('z_g', 0, 1, dims='day')
            g = pm.Deterministic('g_day', gpop * pt.exp(tau * z), dims='day')
        else:
            pm.Deterministic('tau_g', const(0))
            g = pm.Deterministic('g_day', pt.stack([gpop]), dims='day')
        vec = pt.concatenate([pt.stack([lam, cout, sy, sp, r]), g])
        pm.Potential('co2_likelihood', likelihood(vec))
    return m, days, groups


POSTERIOR_KEYS = ['lambda_ach', 'cout', 'sigma_y', 'sigma_p', 'r_occ', 'lambda_occupied', 'g_pop', 'tau_g', 'g_day']


def fit(segs, config, out):
    import pymc as pm
    import arviz as az
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model, days, groups = build_model(segs, config['model'], config['volume'], config['lambda_median'],
                                      config['lambda_logsd'], config.get('r_logsd', .5), config.get('fixed_sigma_y'),
                                      config.get('centred_daily', False))
    # Sequential chains: local custom Op closures need no multiprocessing pickling.
    with model:
        idata = pm.sample(draws=config['draws'], tune=config['tune'], chains=config['chains'], cores=1,
                          target_accept=config['target_accept'], random_seed=config['seed'],
                          init='adapt_diag', return_inferencedata=True)
    post = idata.posterior
    data = {n: np.asarray(post[n]).reshape((-1,) + tuple(post[n].shape[2:])) for n in POSTERIOR_KEYS}
    data['days'] = np.asarray(days, dtype='U32')
    data['chain'] = np.repeat(np.arange(post.sizes['chain']), post.sizes['draw'])
    np.savez_compressed(out / 'posterior.npz', **data)
    var_names = free_parameters(config)
    summary = az.summary(idata, var_names=var_names, hdi_prob=.9, round_to=5)
    summary.to_csv(out / 'posterior_summary.csv')
    stats = idata.sample_stats
    div = int(np.asarray(stats['diverging']).sum())
    maxr = float(summary.r_hat.max()) if config['chains'] > 1 else None
    ess = float(min(summary.ess_bulk.min(), summary.ess_tail.min())) if config['chains'] > 1 else None
    diagnostics = {'engine': 'nuts', 'divergences': div, 'max_rhat': maxr, 'min_bulk_or_tail_ess': ess,
                   'chains': config['chains'], 'draws_per_chain': config['draws'], 'tune': config['tune'],
                   'screened_parameters': var_names,
                   'passes_screen': bool(maxr is not None and maxr <= 1.01 and ess is not None and ess >= 400 and div == 0)}
    if 'tree_depth' in stats: diagnostics['max_tree_depth_seen'] = int(np.asarray(stats['tree_depth']).max())
    (out / 'sampler_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    import matplotlib.pyplot as plt
    az.plot_trace(idata, var_names=[n for n in var_names if n != 'g_day'], compact=True)
    plt.gcf().tight_layout(); plt.savefig(out / 'trace.png', dpi=140); plt.close('all')
    try: idata.to_netcdf(str(out / 'posterior.nc'))
    except Exception as exc: print('Optional NetCDF export failed:', exc)
    return data, groups, diagnostics


def load_posterior(path):
    with np.load(path, allow_pickle=False) as f: post = {k: f[k] for k in f.files}
    # Posteriors saved before the ventilation split carry no r: they are the r = 1 model.
    n = len(post['lambda_ach'])
    post.setdefault('r_occ', np.ones(n))
    post.setdefault('lambda_occupied', post['lambda_ach'] * post['r_occ'])
    return post


def r_draws(post):
    return post['r_occ'] if 'r_occ' in post else np.ones(len(post['lambda_ach']))


def sample_indices(post, n, rng):
    count = len(post['lambda_ach']); return rng.choice(count, min(count, n), replace=False)


def parameter_vector(post, i):
    return np.r_[post['lambda_ach'][i], post['cout'][i], post['sigma_y'][i], post['sigma_p'][i],
                 r_draws(post)[i], post['g_day'][i]]


def draw_priors(n, config, rng):
    from scipy.stats import truncnorm
    f = model_flags(config['model'])
    fixed = config.get('fixed_sigma_y')
    return dict(lam=rng.lognormal(np.log(config['lambda_median']), config['lambda_logsd'], n),
                cout=truncnorm.rvs((250 - 420) / 60, (800 - 420) / 60, loc=420, scale=60, size=n, random_state=rng),
                sy=np.full(n, float(fixed)) if fixed is not None else 1 + np.abs(rng.normal(0, sigma_y_scale(config), n)),
                sp=np.zeros(n) if f['iid'] else rng.lognormal(np.log(60), 1, n),
                r=rng.lognormal(0., config.get('r_logsd', .5), n) if f['split'] else np.ones(n),
                g=rng.lognormal(np.log(prior_center(config['volume'])), .7, n),
                tau=np.abs(rng.normal(0, .6, n)) if f['daily'] else np.zeros(n))

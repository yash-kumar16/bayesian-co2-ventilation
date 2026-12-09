"""Tests for the occupied/unoccupied ventilation split (lambda_occupied = r * lambda_empty).

1. r = 1 reproduces the original shared-ventilation recursions (verbatim copies below).
2. Kalman likelihood equals a dense Gaussian calculation when r != 1.
3. Analytic gradient (including d/dr) equals finite differences.
4. Backward sampler, prediction and rolling forecasts use per-interval rates.
5. The intervention stays active on unoccupied intervals after occupancy ends.
6. Synthetic data with different occupied/unoccupied rates are recovered.
7. Laplace-engine chain rule and one-step log score.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal
from src.physics import transition, simulate, abduct, intervene, interval_rates
from src.kalman import pack, loglike_packed, gradient_packed, filter_segment, smooth_draw, backward_sample, segment_rates
from src.data import Segment
from src.counterfactual import maximum, counterfactual
from src.prediction import future_path, rates, rolling_decay, one_step_log_score, evaluate
from src.bayes import day_groups


# ----------------------------------------------------------------- original (pre-split) code, verbatim, plain Python
def ref_transition(lam, dt):
    a = np.exp(-lam * dt)
    h = dt if lam == 0. else -np.expm1(-lam * dt) / lam
    return a, h


def ref_loglike(y, dt, o, good, scale, group, starts, p):
    lam, cout, sy, sp = p[:4]; m = 700.; v = 400.**2; ll = 0.
    if lam <= 0 or sy <= 0 or sp < 0: return -np.inf
    for i in range(len(y)):
        if starts[i]: m = 700.; v = 400.**2
        else:
            a, h = ref_transition(lam, dt[i]); g = p[4 + group[i]]
            m = cout + (m - cout) * a + h * g * o[i]
            v = a * a * v + h * h * sp * sp / dt[i]
        if good[i]:
            r = (sy * scale[i])**2; s = v + r; e = y[i] - m
            ll -= .5 * (np.log(2 * np.pi * s) + e * e / s)
            m += v / s * e; v = v * r / s
    return ll


def ref_gradient(y, dt, o, good, scale, group, starts, p):
    lam, cout, sy, sp = p[:4]; k = len(p)
    dm = np.zeros(k); dv = np.zeros(k); grad = np.zeros(k)
    m = 700.; v = 400.**2
    for i in range(len(y)):
        if starts[i]:
            m = 700.; v = 400.**2; dm[:] = 0.; dv[:] = 0.
        else:
            d = dt[i]; a, h = ref_transition(lam, d); da = -d * a
            dh = (-d * d / 2 + lam * d**3 / 3 - lam * lam * d**4 / 8) if abs(lam * d) < 1e-4 else (d * a - h) / lam
            jg = 4 + group[i]; force = p[jg] * o[i]
            oldm = m; oldv = v
            for j in range(k):
                dm[j] *= a; dv[j] *= a * a
            dm[0] += da * (oldm - cout) + dh * force
            dm[1] += 1 - a; dm[jg] += h * o[i]
            dv[0] += 2 * a * da * oldv + 2 * h * dh * sp * sp / d
            dv[3] += 2 * h * h * sp / d
            m = cout + (oldm - cout) * a + h * force
            v = a * a * oldv + h * h * sp * sp / d
        if good[i]:
            r = (sy * scale[i])**2; dr = 2 * sy * scale[i]**2; s = v + r; e = y[i] - m; gain = v / s
            for j in range(k):
                rj = dr if j == 2 else 0.
                ds = dv[j] + rj
                grad[j] += e * dm[j] / s + .5 * (e * e / (s * s) - 1 / s) * ds
                dk = (dv[j] - gain * ds) / s
                dm[j] = (1 - gain) * dm[j] + dk * e
                dv[j] = (dv[j] * r + v * rj) / s - v * r * ds / (s * s)
            m += gain * e; v = v * r / s
    return grad


def ref_filter(y, dt, o, good, scale, group, p):
    lam, cout, sy, sp = p[:4]; n = len(y)
    mf = np.empty(n); vf = np.empty(n); mp = np.empty(n); vp = np.empty(n); inn = np.full(n, np.nan)
    m = 700.; v = 400.**2; ll = 0.
    for i in range(n):
        if i > 0:
            a, h = ref_transition(lam, dt[i - 1]); g = p[4 + group[i - 1]]
            m = cout + (m - cout) * a + h * g * o[i - 1]
            v = a * a * v + h * h * sp * sp / dt[i - 1]
        mp[i] = m; vp[i] = v
        if good[i]:
            r = (sy * scale[i])**2; s = v + r; e = y[i] - m
            ll -= .5 * (np.log(2 * np.pi * s) + e * e / s)
            inn[i] = e / np.sqrt(s)
            k = v / s; m += k * e; v = v * r / s
        mf[i] = m; vf[i] = v
    return ll, mf, vf, mp, vp, inn


def ref_backward(dt, lam, mf, vf, mp, vp, z):
    x = np.empty(len(mf)); x[-1] = mf[-1] + np.sqrt(max(vf[-1], 0.)) * z[-1]
    for i in range(len(x) - 2, -1, -1):
        a, _ = ref_transition(lam, dt[i]); j = vf[i] * a / max(vp[i + 1], 1e-30)
        m = mf[i] + j * (x[i + 1] - mp[i + 1]); v = max(vf[i] - j * j * vp[i + 1], 0.)
        x[i] = m + np.sqrt(v) * z[i]
    return x


def ref_future_path(c0, dt, occ, lam, cout, g, sp, z):
    x = np.empty(len(dt) + 1); x[0] = c0
    for i in range(len(dt)):
        a, h = ref_transition(lam, dt[i])
        x[i + 1] = cout + (x[i] - cout) * a + h * (g[i] * occ[i] + sp * z[i] / np.sqrt(dt[i]))
    return x


# ----------------------------------------------------------------- fixtures
def make_segment(n=80, seed=11, on=10, off=50, lam=.6, r=.6, flagged=(), scale_at=None, start='2015-02-09'):
    rng = np.random.default_rng(seed); dt = np.full(n - 1, 1 / 60)
    o = ((np.arange(n) >= on) & (np.arange(n) < off)).astype(float)
    y = simulate(500., dt, interval_rates(o[:-1], lam, r), 430., 350 * o[:-1]) + rng.normal(0, 5, n)
    f = pd.DataFrame(dict(date=pd.date_range(start, periods=n, freq='min'), CO2=y, Occupancy=o, usable=True, noise_scale=1.))
    for k in flagged: f.loc[k, 'usable'] = False
    if scale_at is not None: f.loc[scale_at, 'noise_scale'] = 3.
    return Segment('synthetic', f)


def old_p(new_p):
    """Map a new-layout vector with r = 1 to the original layout (drop r)."""
    assert new_p[4] == 1.
    return np.r_[new_p[:4], new_p[5:]]


# ----------------------------------------------------------------- 1. r = 1 reproduces the original model
def test_r1_reproduces_original_recursions():
    s1 = make_segment(80, seed=3, flagged=(4, 5), scale_at=30); s2 = make_segment(60, seed=4, on=5, off=40)
    g1 = (np.arange(len(s1.dt)) > 40).astype(np.int64); g2 = np.zeros(len(s2.dt), np.int64)
    data = pack([s1, s2], [g1, g2])
    p = np.array([.6, 430., 5., 40., 1., 350., 450.]); q = old_p(p)
    assert loglike_packed(*data, p) == pytest.approx(ref_loglike(*data, q), rel=1e-13, abs=0)
    gn = gradient_packed(*data, p); go = ref_gradient(*data, q)
    np.testing.assert_allclose(np.r_[gn[:4], gn[5:]], go, rtol=1e-12, atol=1e-12)
    new = filter_segment(s1.y, s1.dt, s1.o[:-1], s1.good, s1.scale, g1, p)
    old = ref_filter(s1.y, s1.dt, s1.o[:-1], s1.good, s1.scale, g1, q)
    assert new[0] == pytest.approx(old[0], rel=1e-13)
    for a_, b_ in zip(new[1:], old[1:]): np.testing.assert_allclose(a_, b_, rtol=1e-12, atol=1e-10, equal_nan=True)
    z = np.random.default_rng(0).standard_normal(len(s1.y))
    np.testing.assert_allclose(backward_sample(s1.dt, segment_rates(s1, p), *new[1:5], z),
                               ref_backward(s1.dt, .6, *old[1:5], z), rtol=1e-12, atol=1e-9)
    gz = np.full(len(s1.dt), 350.); zz = np.random.default_rng(1).standard_normal(len(s1.dt))
    np.testing.assert_allclose(future_path(500., s1.dt, s1.o[:-1], rates(s1.o[:-1], .6, 1.), 430., gz, 40., zz),
                               ref_future_path(500., s1.dt, s1.o[:-1], .6, 430., gz, 40., zz), rtol=1e-12)
    # every per-interval rate equals lambda exactly when r = 1
    assert np.array_equal(interval_rates(s1.o[:-1], .6, 1.), np.full(len(s1.dt), .6))
    assert np.array_equal(rates(s1.o[:-1], .6, 1.), np.full(len(s1.dt), .6))
    # rolling-forecast decay reduces to exp(-lambda * elapsed) exactly
    el = np.array([.1, .2, .3]); eo = np.array([.0, .1, .3])
    assert np.array_equal(rolling_decay(np.array([.6]), np.array([1.]), el, eo), np.exp(-np.array([.6])[:, None] * el[None, :]))


# ----------------------------------------------------------------- 2. dense Gaussian check with r != 1
@pytest.mark.parametrize('r', [.6, 1.7])
def test_split_kalman_equals_dense_gaussian(r):
    s = make_segment(40, on=8, off=28, r=r, flagged=(5, 6), scale_at=9)
    g = np.zeros(len(s.dt), np.int64); p = np.array([.6, 430., 5., 40., r, 350.]); data = pack([s], [g])
    lam_i = interval_rates(s.o[:-1], .6, r); n = len(s.y); mu = np.empty(n); cov = np.zeros((n, n)); mu[0] = 700.; cov[0, 0] = 400.**2
    for i in range(1, n):
        a, h = transition(lam_i[i - 1], s.dt[i - 1]); mu[i] = 430. + (mu[i - 1] - 430.) * a + h * 350. * s.o[i - 1]
        cov[i, :i] = a * cov[i - 1, :i]; cov[:i, i] = cov[i, :i]; cov[i, i] = a * a * cov[i - 1, i - 1] + h * h * 40.**2 / s.dt[i - 1]
    cov += np.diag((5. * s.scale)**2); ix = np.flatnonzero(s.good)
    dense = multivariate_normal.logpdf(s.y[ix], mean=mu[ix], cov=cov[np.ix_(ix, ix)])
    assert np.isclose(loglike_packed(*data, p), dense, atol=1e-8)
    assert np.isclose(filter_segment(s.y, s.dt, s.o[:-1], s.good, s.scale, g, p)[0], dense, atol=1e-8)


# ----------------------------------------------------------------- 3. gradient vs finite differences
@pytest.mark.parametrize('r', [.6, 1., 1.7])
def test_split_gradient_finite_differences(r):
    s1 = make_segment(90, seed=5, on=10, off=60, r=r, flagged=(3,), scale_at=55); s2 = make_segment(70, seed=6, on=20, off=50, r=r)
    g1 = (np.arange(len(s1.dt)) > 40).astype(np.int64); g2 = np.ones(len(s2.dt), np.int64)
    data = pack([s1, s2], [g1, g2]); p = np.array([.6, 430., 5., 40., r, 350., 450.])
    analytic = gradient_packed(*data, p); numeric = []
    for j, x in enumerate(p):
        h = 1e-5 * max(abs(x), 1); a = p.copy(); b = p.copy(); a[j] += h; b[j] -= h
        numeric.append((loglike_packed(*data, a) - loglike_packed(*data, b)) / (2 * h))
    np.testing.assert_allclose(analytic, numeric, rtol=2e-5, atol=2e-5)
    assert abs(analytic[4]) > 0  # the data carry information about r even at r = 1


# ----------------------------------------------------------------- 4. sampler, prediction and rolling forecasts
def test_split_smoother_deterministic_limit():
    s = make_segment(40, r=.5); g = np.zeros(len(s.dt), np.int64); p = np.array([.6, 430., 5., 0., .5, 350.])
    x = smooth_draw(s, g, p, np.random.default_rng(0))
    np.testing.assert_allclose(x, simulate(x[0], s.dt, interval_rates(s.o[:-1], .6, .5), 430., 350. * s.o[:-1]), atol=1e-4)


def test_rolling_decay_matches_explicit_simulation():
    s = make_segment(80, r=.5); lam_i = rates(s.o[:-1], .6, .5); g = 350. * s.o[:-1]
    mean = simulate(0., s.dt, lam_i, 430., g); occ_time = np.r_[0., np.cumsum(s.o[:-1] * s.dt)]
    for t0, h in [(0, 15), (5, 30), (40, 25)]:
        exact = simulate(s.y[t0], s.dt[t0:t0 + h], lam_i[t0:t0 + h], 430., g[t0:t0 + h])[-1]
        decay = rolling_decay(np.array([.6]), np.array([.5]), np.array([s.t[t0 + h] - s.t[t0]]), np.array([occ_time[t0 + h] - occ_time[t0]]))[0, 0]
        assert np.isclose(mean[t0 + h] + decay * (s.y[t0] - mean[t0]), exact, rtol=1e-12)


# ----------------------------------------------------------------- 5. intervention window
def test_intervention_active_after_occupancy_ends():
    n = 70; dt = np.full(n - 1, 1 / 60); o = ((np.arange(n - 1) >= 10) & (np.arange(n - 1) < 30)).astype(float)
    lam = interval_rates(o, .5, .6); x = simulate(900., dt, lam, 430., 1200. * o); u = abduct(x, dt, lam, 430.)
    start = 10; delta = 1.
    z = intervene(x, dt, lam, 430., u, start, delta)
    manual = x.copy()
    for i in range(start, n - 1):
        a, h = transition(lam[i] + delta, dt[i]); manual[i + 1] = 430. + (manual[i] - 430.) * a + h * u[i]
    np.testing.assert_allclose(z, manual, rtol=1e-13)
    np.testing.assert_array_equal(z[:start + 1], x[:start + 1])          # history before the first occupied minute untouched
    evening = slice(31, n)                                               # unoccupied after occupancy ended
    assert np.all(z[evening] < x[evening])                               # extra air still removes CO2 in the evening
    # a delta that switched off when people left would give a different evening path
    off = x.copy()
    for i in range(start, n - 1):
        a, h = transition(lam[i] + (delta if o[i] == 1 else 0.), dt[i]); off[i + 1] = 430. + (off[i] - 430.) * a + h * u[i]
    assert not np.allclose(off[evening], z[evening])
    assert maximum(x, dt, lam, 430., u, start, delta) == pytest.approx(max(x[:start + 1].max(), z[start:].max()), rel=1e-13)


def test_counterfactual_reports_window_and_ratio_rows():
    n = 1441; t = pd.date_range('2015-02-09', periods=n, freq='min')
    o = ((t.hour >= 8) & (t.hour < 18)).astype(float); dt = np.full(n - 1, 1 / 60)
    rng = np.random.default_rng(9)
    y = future_path(440., dt, o[:-1], rates(o[:-1], .5, .7), 440., np.full(n - 1, 700.), 20., rng.normal(size=n - 1)) + rng.normal(0, 2, n)
    seg_ = Segment('day', pd.DataFrame(dict(date=t, CO2=y, Occupancy=o, usable=True, noise_scale=1.)))
    days, groups = day_groups([seg_], 'daily-split'); m = 6
    post = dict(lambda_ach=np.full(m, .5), cout=np.full(m, 440.), sigma_y=np.full(m, 2.), sigma_p=np.full(m, 20.), r_occ=np.full(m, .7),
                lambda_occupied=np.full(m, .35), g_pop=np.full(m, 700.), tau_g=np.full(m, .1), g_day=np.full((m, 1), 700.), days=np.array(days))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pay = counterfactual([seg_], groups, post, d, n_draws=m, cap=3., grid_step=.5, ratios=(.7, 1.), high_bias=0.)
    w = pay['intervention_window']
    assert w['intervals'] == 960 and w['occupied_intervals'] == 600 and w['unoccupied_intervals'] == 360  # 08:00-18:00 occupied, evening empty
    rows = {r_['scenario']: r_ for r_ in pay['sensitivities']}
    # posterior r is 0.7 for every draw, so the fixed ratio_0.7 row must agree with the primary
    assert rows['posterior']['additional_ach'] == rows['ratio_0.7']['additional_ach']
    assert rows['ratio_1']['additional_ach'] > rows['posterior']['additional_ach']


# ----------------------------------------------------------------- 6. recovery of different rates
def synthetic_days(lam_e, r, n_days=3, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range('2015-03-02', periods=n_days * 1440 + 1, freq='min'); dt = np.full(len(t) - 1, 1 / 60)
    hour = t.hour + t.minute / 60
    o = ((hour >= 8) & (hour < 18) & ~((hour >= 12.5) & (hour < 13))).astype(float)
    day_g = rng.uniform(350, 650, n_days)[(np.arange(len(t) - 1) // 1440)]
    x = future_path(430., dt, o[:-1], rates(o[:-1], lam_e, r), 430., day_g, 30., rng.normal(size=len(dt)))
    f = pd.DataFrame(dict(date=t, CO2=x + rng.normal(0, 2, len(t)), Occupancy=o, usable=True, noise_scale=1.))
    return [Segment('synthetic', f)]


@pytest.mark.parametrize('r_true', [.55, 1.6])
def test_recover_occupied_and_unoccupied_rates(r_true):
    from src.laplace import fit_map
    segs = synthetic_days(.6, r_true, seed=int(r_true * 100))
    base = dict(volume=72.27675, lambda_median=.5, lambda_logsd=.9, r_logsd=.5, fixed_sigma_y=None)
    spec, _, _, _, res = fit_map(segs, dict(base, model='daily-split'), starts=(.5,))
    p, _ = spec.unpack(res.x)
    assert abs(np.log(p[0] / .6)) < .15, p[0]            # unoccupied rate within ~15%
    assert abs(np.log(p[4] / r_true)) < .2, p[4]          # ratio within ~20%
    _, _, _, _, shared = fit_map(segs, dict(base, model='daily'), starts=(.5,))
    assert shared.fun - res.fun > 10                      # the split is clearly preferred


# ----------------------------------------------------------------- 7. Laplace chain rule and log score
@pytest.mark.parametrize('model,fixed', [('daily-split', None), ('daily-split', 5.), ('daily', None), ('pooled-split', None), ('iid-daily', None)])
def test_laplace_objective_gradient(model, fixed):
    from src.laplace import Spec, make_objective
    segs = [make_segment(90, seed=7, on=10, off=60, r=.7), make_segment(70, seed=8, on=15, off=45, r=.7, start='2015-02-10')]
    config = dict(model=model, volume=72.27675, lambda_median=.5, lambda_logsd=.9, r_logsd=.5, fixed_sigma_y=fixed)
    days, groups = day_groups(segs, model); spec = Spec(config, len(days)); f = make_objective(spec, pack(segs, groups))
    th = spec.initial(.55) + np.random.default_rng(1).normal(0, .1, len(spec.names))
    val, grad = f(th); numeric = []
    for j in range(th.size):
        h = 1e-6 * max(abs(th[j]), 1); a = th.copy(); b = th.copy(); a[j] += h; b[j] -= h
        numeric.append((f(a)[0] - f(b)[0]) / (2 * h))
    np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-4)


def test_one_step_log_score_single_draw():
    s = make_segment(80, r=.6); post = dict(lambda_ach=np.array([.6]), cout=np.array([430.]), sigma_y=np.array([5.]), sigma_p=np.array([40.]),
                                            r_occ=np.array([.6]), g_pop=np.array([350.]), tau_g=np.array([0.]), g_day=np.array([[350.]]), days=np.array(['x']))
    res = one_step_log_score([s], post, n_draws=1)
    ll, _, _, _, vp, inn = filter_segment(s.y, s.dt, s.o[:-1], s.good, s.scale, np.zeros(len(s.dt), np.int64), np.array([.6, 430., 5., 40., .6, 350.]))
    first = -.5 * (np.log(2 * np.pi * (vp[0] + 25.)) + inn[0]**2)
    assert res['joint_log_predictive_density'] == pytest.approx(ll - first, rel=1e-12)

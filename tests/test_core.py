import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from src.physics import transition, simulate, abduct, intervene
from src.kalman import pack, loglike_packed, gradient_packed, filter_segment, smooth_draw
from src.data import Segment, qc_flags, VOLUME, read_frame
from src.counterfactual import thresholds, maximum
from src.prediction import score

# Parameter vector layout for every model: [lambda_empty, Cout, sigma_y, sigma_p, r, g_0, ...].
# These tests use r = 1 (shared ventilation); tests/test_split.py covers r != 1.


def seg(n=60):
    rng = np.random.default_rng(11); dt = np.full(n - 1, 1 / 60); o = (np.arange(n) > 10).astype(float)
    y = simulate(500., dt, np.full(n - 1, .6), 430., 350 * o[:-1]) + rng.normal(0, 5, n)
    f = pd.DataFrame(dict(date=pd.date_range('2015-02-09', periods=n, freq='min'), CO2=y, Occupancy=o, usable=True, noise_scale=1.))
    return Segment('synthetic', f)


def test_exact_and_zero():
    assert transition(0., .1) == (1., .1)
    dt = np.array([.5, .5]); x = simulate(420., dt, np.full(2, .5), 420., np.full(2, 400.))
    assert np.isclose(x[-1], 420 + 800 * (1 - np.exp(-.5)))
    assert np.isclose(simulate(1200., np.array([3.]), np.array([.5]), 420., np.array([0.]))[-1], 420 + 780 * np.exp(-1.5))


def test_abduction_action():
    d = np.full(60, 1 / 60); l = np.full(60, .5); u = np.full(60, 800.); x = simulate(500., d, l, 420., u)
    inferred = abduct(x, d, l, 420.)
    np.testing.assert_allclose(inferred, u, atol=1e-8)
    np.testing.assert_allclose(intervene(x, d, l, 420., inferred, 0, 0.), x, atol=1e-8)
    z = intervene(x, d, l, 420., inferred, 20, 1.)
    np.testing.assert_allclose(z[:21], x[:21]); assert z[-1] < x[-1]


def test_kalman_dense_likelihood_and_missing():
    s = seg(30); s.frame.loc[5:6, 'usable'] = False; s.frame.loc[9, 'noise_scale'] = 3.
    g = np.zeros(len(s.dt), np.int64); p = np.array([.6, 430., 5., 40., 1., 350.]); data = pack([s], [g])
    lam, c, sy, sp, _, rate = p; n = len(s.y); mu = np.empty(n); cov = np.zeros((n, n)); mu[0] = 700.; cov[0, 0] = 400.**2
    for i in range(1, n):
        a, h = transition(lam, s.dt[i - 1]); mu[i] = c + (mu[i - 1] - c) * a + h * rate * s.o[i - 1]
        cov[i, :i] = a * cov[i - 1, :i]; cov[:i, i] = cov[i, :i]; cov[i, i] = a * a * cov[i - 1, i - 1] + h * h * sp**2 / s.dt[i - 1]
    cov += np.diag((sy * s.scale)**2); ix = np.flatnonzero(s.good)
    dense = multivariate_normal.logpdf(s.y[ix], mean=mu[ix], cov=cov[np.ix_(ix, ix)])
    assert np.isclose(loglike_packed(*data, p), dense, atol=1e-8)
    assert np.isclose(filter_segment(s.y, s.dt, s.o[:-1], s.good, s.scale, g, p)[0], dense, atol=1e-8)


def test_gradient():
    s = seg(80); s.frame.loc[3, 'usable'] = False; s.frame.loc[55, 'noise_scale'] = 4.
    g = (np.arange(len(s.dt)) > 40).astype(np.int64); data = pack([s, s], [g, g]); p = np.array([.6, 430., 5., 40., 1., 350., 450.])
    analytic = gradient_packed(*data, p); numeric = []
    for j, x in enumerate(p):
        h = 1e-5 * max(abs(x), 1); a = p.copy(); b = p.copy(); a[j] += h; b[j] -= h
        numeric.append((loglike_packed(*data, a) - loglike_packed(*data, b)) / (2 * h))
    np.testing.assert_allclose(analytic, numeric, rtol=2e-5, atol=2e-5)


def test_smoother_deterministic_and_segment_reset():
    s = seg(30); g = np.zeros(len(s.dt), np.int64); p = np.array([.6, 430., 5., 0., 1., 350.]); x = smooth_draw(s, g, p, np.random.default_rng(0))
    np.testing.assert_allclose(x, simulate(x[0], s.dt, np.full(len(s.dt), p[0]), p[1], p[5] * s.o[:-1]), atol=1e-4)
    one = loglike_packed(*pack([s], [g]), p); two = loglike_packed(*pack([s, s], [g, g]), p)
    assert np.isclose(two, 2 * one)


def test_strict_and_preintervention_failure():
    dt = np.full(60, 1 / 60); l = np.full(60, .5); u = np.full(60, 1600.); x = simulate(500., dt, l, 420., u)
    req, c, v = thresholds(x[None, :], dt, l[None, :], np.array([420.]), u[None, :], 0, 1000., np.linspace(0, 5, 51), 1e-5)
    assert np.isfinite(req[0]) and v == 0
    assert maximum(x, dt, l, 420., u, 0, req[0]) < 1000
    assert maximum(x, dt, l, 420., u, 0, max(0, req[0] - .001)) >= 1000
    x[0] = 1000.; req, _, _ = thresholds(x[None, :], dt, l[None, :], np.array([420.]), u[None, :], 0, 1000., np.linspace(0, 5, 51), 1e-5)
    assert np.isinf(req[0])


def test_qc_and_metric():
    f = seg(40).frame; f['CO2'] = 500.; f['Occupancy'] = 0; f['Light'] = 0.; f['HumidityRatio'] = .005
    f.loc[12:15, 'CO2'] = [1250, 850, 1100, 1200]
    flags, events = qc_flags(f, VOLUME)
    np.testing.assert_array_equal(np.flatnonzero(flags), [12, 13, 14, 15]); assert events[0]['flagged'] == 4
    f.loc[12, 'Occupancy'] = 1; flags, _ = qc_flags(f, VOLUME); assert not flags.any()
    m = score(np.array([1200.]), np.array([950.]), 1000.); assert m['acceptable25'] == 1 and m['recall'] == 0


def test_mixed_timestamps(tmp_path):
    f = pd.DataFrame({'date': ['2015-02-09 00:00:00', '2015-02-09T00:01:00'], 'CO2': [450., 451.], 'Occupancy': [0, 0]})
    path = tmp_path / 'x.csv'; f.to_csv(path, index=False); assert len(read_frame(path)) == 2


def test_pytensor_bridge():
    import pytest
    pytest.importorskip('pytensor')
    import pytensor
    import pytensor.tensor as pt
    from src.bayes import likelihood_op
    s = seg(20); g = np.zeros(len(s.dt), np.int64); data = pack([s], [g]); vec = pt.dvector('params')
    value = likelihood_op(data)(vec); f = pytensor.function([vec], [value, pt.grad(value, vec)], mode='FAST_COMPILE')
    for p in (np.array([.5, 440., 8., 40., 1., 350.]), np.array([.5, 440., 8., 40., .6, 350.])):
        v, gr = f(p)
        assert np.isclose(v, loglike_packed(*data, p)); np.testing.assert_allclose(gr, gradient_packed(*data, p))

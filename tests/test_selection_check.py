"""Tests for selection_check.py (V2.1 model-selection check). Synthetic data only.

1. The validation log-likelihood is exactly quadratic in the daily generation rates.
2. Validation.loglik follows one_step_log_score's convention exactly.
3. The exact integral over the rates matches brute-force numerical integration.
4. ESS and log-mean-exp behave as defined.
5. End to end on a fake validation folder: run.py's saved score and forecasts are reproduced, the
   summary marks the log score as unreliable, a changed fitting file is refused, and a file named
   datatest2.txt in the data folder is never opened.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import selection_check as sc
from src.data import Segment
from src.bayes import POSTERIOR_KEYS, r_draws
from src.prediction import future_path, rates, one_step_log_score, evaluate


def synthetic_frame(start='2015-02-09 06:00', end='2015-02-10 12:00', seed=3, lam=.55, r=.7, g=(320., 540.)):
    """Minute readings over two days with occupancy 08:00 to 17:00 on the first and 08:00 to 11:30 on the second."""
    rng = np.random.default_rng(seed); t = pd.date_range(start, end, freq='min'); n = len(t); dt = np.full(n - 1, 1 / 60)
    hour = t.hour + t.minute / 60; first = t.normalize() == t[0].normalize()
    o = (((hour >= 8) & (hour < 17) & first) | ((hour >= 8) & (hour < 11.5) & ~first)).astype(float)
    g_int = np.where(first[:-1], g[0], g[1])
    x = future_path(450., dt, o[:-1], rates(o[:-1], lam, r), 430., g_int, 30., rng.normal(size=n - 1))
    return pd.DataFrame(dict(date=t, CO2=np.round(x + rng.normal(0, 2, n), 2), Occupancy=o.astype(int)))


def posterior(n=40, seed=5, tau=.3):
    rng = np.random.default_rng(seed); e = lambda s: np.exp(rng.normal(0, s, n))  # noqa: E731
    lam = .55 * e(.03); rr = .7 * e(.05); g_pop = 350 * e(.1)
    return dict(lambda_ach=lam, cout=430 + rng.normal(0, 3, n), sigma_y=2 * e(.05), sigma_p=30 * e(.05), r_occ=rr,
                lambda_occupied=lam * rr, g_pop=g_pop, tau_g=np.full(n, tau) if tau == 0 else tau * e(.2),
                g_day=g_pop[:, None] * e(.1)[:, None], days=np.array(['2015-02-08']))


def as_segment(frame):
    f = frame.copy(); f['usable'] = True; f['noise_scale'] = 1.; return Segment('synthetic', f)


def test_loglik_is_exactly_quadratic_in_daily_rates():
    seg = as_segment(synthetic_frame()); post = posterior(); rr = r_draws(post); val = sc.Validation([seg])
    assert len(val.active) == 2
    rng = np.random.default_rng(0)
    for i in range(3):
        g0 = np.full(len(val.days), post['g_pop'][i]); l0, b, P = val.quadratic(post, rr, i, g0, 80.)
        assert np.all(np.linalg.eigvalsh(P) > 0)
        for _ in range(3):
            x = rng.normal(0, 200, 2); g = g0.copy(); g[val.active] += x
            assert val.loglik(post, rr, i, g) == pytest.approx(l0 + b @ x - .5 * x @ P @ x, rel=1e-10, abs=1e-6)


def test_loglik_matches_one_step_log_score_convention():
    frame = synthetic_frame(); frame.loc[100:103, 'CO2'] += 300.   # flag four readings by hand
    seg = as_segment(frame); seg.frame.loc[100:103, 'usable'] = False
    post = {k: v[:1] for k, v in posterior(1, tau=0.).items() if k != 'days'}; post['days'] = np.array(['2015-02-08'])
    joint = one_step_log_score([seg], post, n_draws=1, seed=1)['joint_log_predictive_density']
    val = sc.Validation([seg]); g = np.full(len(val.days), post['g_pop'][0])
    assert val.loglik(post, r_draws(post), 0, g) == pytest.approx(joint, rel=1e-12)


def test_integrated_rates_match_brute_force_integration():
    seg = as_segment(synthetic_frame()); post = posterior(); rr = r_draws(post); val = sc.Validation([seg]); i = 0
    g0 = np.full(len(val.days), post['g_pop'][i]); l0, b, P = val.quadratic(post, rr, i, g0, 80.)
    mu, tau = np.log(post['g_pop'][i]), post['tau_g'][i]
    exact, ghat = sc.integrate_rates(l0, b, P, g0[val.active], mu, tau, np.random.default_rng(1), samples=40000)
    sd = np.sqrt(np.diag(np.linalg.inv(P))); axes = [np.linspace(c - 9 * s, c + 9 * s, 401) for c, s in zip(ghat, sd)]
    G1, G2 = np.meshgrid(*axes, indexing='ij'); X = np.stack([G1 - g0[0], G2 - g0[1]], -1)
    ll = l0 + X @ b - .5 * np.einsum('...i,ij,...j->...', X, P, X)
    integrand = ll + sc.log_lognormal(G1, mu, tau) + sc.log_lognormal(G2, mu, tau)
    m = integrand.max(); brute = m + np.log(np.trapezoid(np.trapezoid(np.exp(integrand - m), axes[1], axis=1), axes[0]))
    assert exact == pytest.approx(brute, abs=5e-3)


def test_ess_and_log_mean_exp():
    assert sc.ess(np.zeros(10)) == pytest.approx(10)
    assert sc.ess([0., -50., -50., -60.]) == pytest.approx(1, abs=1e-9)
    assert sc.ess(np.log([1., 1., 2.])) == pytest.approx(16 / 6)
    x = np.array([-1., 0., 2.5]); assert sc.lme(x) == pytest.approx(np.log(np.mean(np.exp(x))))
    assert sc.lme(x - 1e4) == pytest.approx(np.log(np.mean(np.exp(x))) - 1e4)


def make_validate_folder(tmp_path):
    data = tmp_path / 'data'; data.mkdir(); run = tmp_path / 'demo_validate'; (run / 'validation').mkdir(parents=True)
    frame = synthetic_frame(start='2015-02-08 20:00'); frame.to_csv(data / 'fitA.txt', index=False)
    (data / 'datatest2.txt').write_text('sentinel: must never be opened\n')
    post = posterior(60); np.savez_compressed(run / 'posterior.npz', **{k: post[k] for k in POSTERIOR_KEYS + ['days']})
    cfg = dict(stage='validate', model='daily-split', engine='laplace', fit_files=['fitA.txt'], test_file='datatest2.txt',
               fit_hashes={'fitA.txt': sc.sha256(data / 'fitA.txt')}, volume=72.27675, gap_seconds=90., qc_allowance=40.,
               validation_start='2015-02-09 06:00', predictive_draws=30, seed=5, threshold=1000., training_constant=440.,
               diagnostics_pass=True)
    (run / 'manifest.json').write_text(json.dumps(cfg))
    # what run.py's validate stage writes, with its seeds
    _, segs_qc, segs_open, loaded, _ = sc.load_run(run, data)
    evaluate(segs_open, loaded, run / 'validation', cfg['seed'] + 3, cfg['predictive_draws'], 1000., 440.)
    one_step_log_score(segs_qc, loaded, run / 'validation', n_draws=cfg['predictive_draws'], seed=cfg['seed'] + 6)
    return data, run


def test_end_to_end_reproduces_saved_outputs_and_never_opens_held_out(tmp_path, monkeypatch):
    data, run = make_validate_folder(tmp_path)
    touched = []
    read_csv, read_bytes, read_text = pd.read_csv, Path.read_bytes, Path.read_text

    def guard(path):
        if 'datatest2' in str(path): touched.append(str(path)); raise AssertionError(f'held-out file opened: {path}')
    monkeypatch.setattr(pd, 'read_csv', lambda p, *a, **k: (guard(p), read_csv(p, *a, **k))[1])
    monkeypatch.setattr(Path, 'read_bytes', lambda self: (guard(self), read_bytes(self))[1])
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: (guard(self), read_text(self, *a, **k))[1])
    results, text = sc.run_checks([run], data, tmp_path / 'out', seeds=[1], max_draws=None, seed=0, command='test')
    r = results[0]; ls = r['log_score']
    assert not touched
    assert ls['rerun'] == pytest.approx(ls['saved'], rel=1e-12)
    assert r['forecasts_reproduce_saved'] is True
    assert ls['quadratic_check_max_abs_error'] < 1e-6
    assert 1 <= ls['ess_one_rate_per_draw'] <= 60 and 1 <= ls['ess_rates_integrated'] <= 60
    assert set(ls['best_rate_z']) == {'2015-02-09', '2015-02-10'}
    assert len(r['forecasts']) == 2 and set(r['rolling_best_fit_rates']) == {f'rolling MAE {h} min' for h in sc.HORIZONS}
    assert 'numerically unreliable' in text and 'datatest2.txt not read' in text
    assert (tmp_path / 'out' / 'selection_check.json').exists()
    # a different fitting file is refused
    with open(data / 'fitA.txt', 'a') as f: f.write('2015-02-10 12:01:00,700.0,0\n')
    with pytest.raises(SystemExit, match='SHA-256 mismatch'):
        sc.run_checks([run], data, tmp_path / 'out2', seeds=[1], max_draws=None, seed=0, command='test')

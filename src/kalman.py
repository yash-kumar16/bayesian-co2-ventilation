"""Scalar linear Gaussian Kalman filter and backward state sampling.

State: X[i+1] = Cout + a_i*(X[i]-Cout) + h_i*(g*o_i + U[i]),
a_i = exp(-lambda_i dt_i), h_i = (1-a_i)/lambda_i,
lambda_i = lambda_empty * (r if o_i == 1 else 1)          (r = 1: shared ventilation)
U[i] ~ N(0, sigma_p^2 / dt). U is constant within the interval, not white noise.
Y[i] | X[i] ~ N(X[i], (sigma_y*scale[i])^2). Flagged observations skipped.
Initial state N(700, 400^2), independent for each disconnected segment.

Parameter vector p (all models): [lambda_empty, Cout, sigma_y, sigma_p, r, g_0, g_1, ...].
"""
import numpy as np
from ._jit import njit
from .physics import transition, interval_rates

INIT_MEAN = 700.; INIT_SD = 400.
N_FIXED = 5          # number of non-generation parameters at the front of p
IDX_LAMBDA, IDX_COUT, IDX_SIGMA_Y, IDX_SIGMA_P, IDX_R = 0, 1, 2, 3, 4


@njit(cache=True)
def filter_segment(y, dt, o, good, scale, group, p):
    lam = p[0]; cout = p[1]; sy = p[2]; sp = p[3]; rr = p[4]; n = len(y)
    mf = np.empty(n); vf = np.empty(n); mp = np.empty(n); vp = np.empty(n); inn = np.full(n, np.nan)
    m = 700.; v = 400.**2; ll = 0.
    for i in range(n):
        if i > 0:
            li = lam * (rr if o[i - 1] == 1. else 1.)
            a, h = transition(li, dt[i - 1]); g = p[5 + group[i - 1]]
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


@njit(cache=True)
def loglike_packed(y, dt, o, good, scale, group, starts, p):
    """Allocation-free likelihood. dt/o/group indexed by observation; first of each file resets."""
    lam = p[0]; cout = p[1]; sy = p[2]; sp = p[3]; rr = p[4]; m = 700.; v = 400.**2; ll = 0.
    if lam <= 0 or sy <= 0 or sp < 0 or rr <= 0: return -np.inf
    for i in range(len(y)):
        if starts[i]: m = 700.; v = 400.**2
        else:
            li = lam * (rr if o[i] == 1. else 1.)
            a, h = transition(li, dt[i]); g = p[5 + group[i]]
            m = cout + (m - cout) * a + h * g * o[i]
            v = a * a * v + h * h * sp * sp / dt[i]
        if good[i]:
            r = (sy * scale[i])**2; s = v + r; e = y[i] - m
            ll -= .5 * (np.log(2 * np.pi * s) + e * e / s)
            m += v / s * e; v = v * r / s
    return ll


@njit(cache=True)
def gradient_packed(y, dt, o, good, scale, group, starts, p):
    """Analytic forward sensitivity of the scalar Gaussian filter likelihood.

    Parameter order lambda_empty, Cout, sigma_y, sigma_p, r, generation groups.
    The rate on an interval is lambda_i = lambda_empty * kappa_i with kappa_i = r when
    occupied and 1 otherwise, so d/d lambda_empty = kappa_i * d/d lambda_i and
    d/dr = lambda_empty * o_i * d/d lambda_i.
    """
    lam = p[0]; cout = p[1]; sy = p[2]; sp = p[3]; rr = p[4]; k = len(p)
    dm = np.zeros(k); dv = np.zeros(k); grad = np.zeros(k)
    m = 700.; v = 400.**2
    for i in range(len(y)):
        if starts[i]:
            m = 700.; v = 400.**2; dm[:] = 0.; dv[:] = 0.
        else:
            d = dt[i]; occ = o[i]
            kap = rr if occ == 1. else 1.
            li = lam * kap
            a, h = transition(li, d); da = -d * a
            # derivative of h wrt the interval rate: series avoids cancellation for tiny li*d
            dh = (-d * d / 2 + li * d**3 / 3 - li * li * d**4 / 8) if abs(li * d) < 1e-4 else (d * a - h) / li
            jg = 5 + group[i]; force = p[jg] * o[i]
            oldm = m; oldv = v
            for j in range(k):
                dm[j] *= a; dv[j] *= a * a
            dmi = da * (oldm - cout) + dh * force          # explicit d m / d lambda_i
            dvi = 2 * a * da * oldv + 2 * h * dh * sp * sp / d   # explicit d v / d lambda_i
            dm[0] += kap * dmi; dv[0] += kap * dvi
            if occ == 1.:
                dm[4] += lam * dmi; dv[4] += lam * dvi
            dm[1] += 1 - a; dm[jg] += h * o[i]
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


def pack(segments, groups):
    out = [[] for _ in range(7)]
    for seg, grp in zip(segments, groups):
        n = len(seg.y)
        for l, a in zip(out, [seg.y, np.r_[0., seg.dt], np.r_[0., seg.o[:-1]], seg.good, seg.scale,
                              np.r_[0, grp].astype(np.int64), np.r_[True, np.zeros(n - 1, bool)]]): l.append(a)
    return tuple(np.concatenate(l) for l in out)


def segment_rates(seg, p):
    """Per-interval air-change rates for one segment under parameter vector p."""
    return interval_rates(seg.o[:-1], p[0], p[4])


def smooth_draw(seg, group, p, rng):
    """Forward-filter backward-sample one JOINT path, not independent pointwise normals."""
    _, mf, vf, mp, vp, _ = filter_segment(seg.y, seg.dt, seg.o[:-1], seg.good, seg.scale, group, p)
    return backward_sample(seg.dt, segment_rates(seg, p), mf, vf, mp, vp, rng.standard_normal(len(seg.y)))


@njit(cache=True)
def backward_sample(dt, lam, mf, vf, mp, vp, z):
    """lam: per-interval rates (array)."""
    x = np.empty(len(mf)); x[-1] = mf[-1] + np.sqrt(max(vf[-1], 0.)) * z[-1]
    for i in range(len(x) - 2, -1, -1):
        a, _ = transition(lam[i], dt[i]); j = vf[i] * a / max(vp[i + 1], 1e-30)
        m = mf[i] + j * (x[i + 1] - mp[i + 1]); v = max(vf[i] - j * j * vp[i + 1], 0.)
        x[i] = m + np.sqrt(v) * z[i]
    return x

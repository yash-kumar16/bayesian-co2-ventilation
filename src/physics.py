"""Exact transition with piecewise constant forcing, in hours and ppm.

Ventilation may differ between occupied and unoccupied intervals:
lambda_i = lambda_empty * (r if o_i == 1 else 1). With r = 1 every rate equals
lambda_empty exactly (multiplying by 1.0 is exact in IEEE arithmetic), so the
shared-ventilation model is the special case r = 1.
"""
import numpy as np
from ._jit import njit


@njit(cache=True)
def transition(lam, dt):
    a = np.exp(-lam * dt)
    h = dt if lam == 0. else -np.expm1(-lam * dt) / lam
    return a, h


@njit(cache=True)
def interval_rates(occ, lam_empty, r):
    """Air-change rate on each interval: r * lambda_empty while occupied, lambda_empty otherwise."""
    out = np.empty(len(occ))
    for i in range(len(occ)):
        out[i] = lam_empty * (r if occ[i] == 1. else 1.)
    return out


@njit(cache=True)
def simulate(c0, dt, lam, cout, source):
    """lam and source: arrays, one value per interval. source in ppm/hour."""
    out = np.empty(len(dt) + 1)
    out[0] = c0
    for i in range(len(dt)):
        a, h = transition(lam[i], dt[i])
        out[i + 1] = cout + (out[i] - cout) * a + h * source[i]
    return out


@njit(cache=True)
def abduct(x, dt, lam, cout):
    """Infer total effective source rates exactly from factual latent endpoints."""
    u = np.empty(len(dt))
    for i in range(len(dt)):
        a, h = transition(lam[i], dt[i])
        u[i] = (x[i + 1] - cout - (x[i] - cout) * a) / h
    return u


@njit(cache=True)
def intervene(x, dt, lam, cout, u, start, delta):
    """Add delta to the rate on EVERY interval from `start` to the end, occupied or not."""
    z = x.copy()
    for i in range(start, len(dt)):
        a, h = transition(lam[i] + delta, dt[i])
        z[i + 1] = cout + (z[i] - cout) * a + h * u[i]
    return z

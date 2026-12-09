"""Use Numba when available; otherwise run the same functions as plain Python.

Plain Python gives identical arithmetic but is far slower (seconds per likelihood
gradient instead of milliseconds), so NUTS without Numba is impractical. The
fallback exists so tests, the Laplace engine and the counterfactual can still run
on a machine where Numba is missing, and prints a warning once.
"""
import warnings

try:
    from numba import njit  # noqa: F401
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False
    warnings.warn("Numba not installed: compiled recursions run as plain Python (slow).", RuntimeWarning)

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

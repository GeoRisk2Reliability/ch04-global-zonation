"""Nelder-Mead simplex search that reproduces MATLAB's ``fminsearch``.

``scipy.optimize.minimize(method="Nelder-Mead")`` uses the same algorithm but
differs in small details (initial simplex, sorting, stopping rule), which can
lead to a different local optimum when the likelihood surface is flat.  This
port follows MATLAB R2019a ``fminsearch`` step by step so that Python results
match the original MATLAB results.
"""
import numpy as np

_EPS = np.finfo(float).eps


def _matlab_eps(x):
    """MATLAB eps(x): spacing of floating-point numbers at x."""
    x = abs(float(x))
    if not np.isfinite(x):
        return np.nan
    return np.spacing(x) if x > 0 else np.finfo(float).tiny * _EPS


def fminsearch(fun, x0, tolx=1e-4, tolf=1e-4, maxiter=None, maxfev=None):
    """Minimise ``fun`` from ``x0`` with MATLAB's fminsearch algorithm.

    Parameters
    ----------
    fun : callable
        Objective function ``fun(x) -> float``.
    x0 : array_like
        Starting point.
    tolx, tolf : float
        Termination tolerances on x and on the function value (MATLAB
        defaults 1e-4).
    maxiter, maxfev : int, optional
        Maximum iterations and function evaluations (default 200 * n).

    Returns
    -------
    x : ndarray
        Location of the minimum.
    fval : float
        Function value at ``x``.
    """
    x0 = np.asarray(x0, dtype=float).ravel()
    n = x0.size
    maxiter = 200 * n if maxiter is None else maxiter
    maxfev = 200 * n if maxfev is None else maxfev
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5

    v = np.zeros((n + 1, n))
    fv = np.zeros(n + 1)
    v[0] = x0
    fv[0] = fun(x0)
    for j in range(n):
        y = x0.copy()
        y[j] = 1.05 * y[j] if y[j] != 0 else 0.00025
        v[j + 1] = y
        fv[j + 1] = fun(y)
    order = np.argsort(fv, kind="stable")
    v, fv = v[order], fv[order]
    nfev, it = n + 1, 1

    while nfev < maxfev and it < maxiter:
        if (np.max(np.abs(fv[0] - fv[1:])) <= max(tolf, 10 * _matlab_eps(fv[0])) and
                np.max(np.abs(v[1:] - v[0])) <= max(tolx, 10 * _matlab_eps(np.max(v[0])))):
            break
        xbar = v[0].copy()
        for k in range(1, n):          # same summation order as MATLAB
            xbar = xbar + v[k]
        xbar = xbar / n
        xr = (1 + rho) * xbar - rho * v[-1]
        fxr = fun(xr)
        nfev += 1
        shrink = False
        if fxr < fv[0]:
            xe = (1 + rho * chi) * xbar - rho * chi * v[-1]
            fxe = fun(xe)
            nfev += 1
            if fxe < fxr:
                v[-1], fv[-1] = xe, fxe
            else:
                v[-1], fv[-1] = xr, fxr
        elif fxr < fv[n - 1]:
            v[-1], fv[-1] = xr, fxr
        elif fxr < fv[-1]:
            xc = (1 + psi * rho) * xbar - psi * rho * v[-1]
            fxc = fun(xc)
            nfev += 1
            if fxc <= fxr:
                v[-1], fv[-1] = xc, fxc
            else:
                shrink = True
        else:
            xcc = (1 - psi) * xbar + psi * v[-1]
            fxcc = fun(xcc)
            nfev += 1
            if fxcc < fv[-1]:
                v[-1], fv[-1] = xcc, fxcc
            else:
                shrink = True
        if shrink:
            for j in range(1, n + 1):
                v[j] = v[0] + sigma * (v[j] - v[0])
                fv[j] = fun(v[j])
            nfev += n
        order = np.argsort(fv, kind="stable")
        v, fv = v[order], fv[order]
        it += 1
    return v[0].copy(), float(fv[0])

"""Moment method: sample autocovariance and curve fitting (Chapter 3).

Python translation of momentMethod2.m (James Bay data) and MainMoment*.m
(Keswick CPT data).

The sample autocovariance at lag h is the average of the products of the
residuals of all pairs whose separation lies in (h - w/2, h + w/2], where w is
the bandwidth; at lag 0 it is the sample variance.  The autocovariance
function sigma_iv^2 rho(tau) is then fitted to the values at lags > 0 by least
squares (MATLAB lsqcurvefit), and the variance of the measurement noise is
the difference between the sample variance and the fitted sigma_iv^2.
"""
import numpy as np
from scipy.optimize import least_squares

from .noise_mle import correlation, scale_of_fluctuation, distances, acf_name

# Least squares are run to full convergence.  MATLAB lsqcurvefit stops at
# TolFun = TolX = 1e-6; the residual surface is so flat that its result can
# differ by ~0.1 in the last digit of Table 3.x (see VERIFICATION_ch03.md).
_TOL = dict(xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=10000)


def sample_autocovariance(x, z, residuals, lags_, bandwidth):
    """Sample autocovariance at ``lags_`` (the first lag must be 0).

    Pairs are counted once (i < j).  Returns (autocovariance, number of pairs).
    """
    r = np.asarray(residuals, float)
    tau = distances(x, z)
    iu = np.triu_indices(len(r), 1)
    d = tau[iu]
    prod = (r[:, None] * r[None, :])[iu]
    lags_ = np.asarray(lags_, float)
    cov = np.empty(len(lags_))
    npairs = np.empty(len(lags_), int)
    cov[0] = np.var(r, ddof=1)               # MATLAB cov(Cu)
    npairs[0] = len(r)
    for i, h in enumerate(lags_[1:], start=1):
        sel = (d > h - bandwidth / 2) & (d <= h + bandwidth / 2)
        npairs[i] = sel.sum()
        cov[i] = prod[sel].mean() if npairs[i] else np.nan
    return cov, npairs


class MomentFit:
    """Fitted autocovariance: variance, l, (nu,) SoF and noise variance."""

    def __init__(self, acf, params, resnorm, total_var):
        self.acf = acf
        self.params = np.asarray(params, float)
        self.var_iv = self.params[0]
        self.nu = self.params[1] if acf == "matern" else None
        self.l = self.params[-1]
        self.sof = scale_of_fluctuation(self.l, acf, self.nu)
        self.var_mn = total_var - self.var_iv
        self.valid = self.var_mn >= 0          # negative noise variance = invalid
        self.resnorm = resnorm

    def autocovariance(self, tau):
        return self.var_iv * correlation(tau, self.l, self.acf, self.nu)

    def __repr__(self):
        s = "%s: var_iv = %.4g, l = %.4g, SoF = %.4g" % (self.acf, self.var_iv, self.l, self.sof)
        if self.nu is not None:
            s += ", nu = %.4g" % self.nu
        s += ", var_mn = %.4g%s" % (self.var_mn, "" if self.valid else " (invalid)")
        return s


def fit_autocovariance(lags_, autocov, acf="exponential", start=(30.0, 30.0),
                       nu_grid=None, wm_starts=None):
    """Least-squares fit of sigma_iv^2 rho(tau) to the autocovariance at lags > 0.

    For the Whittle-Matern ACF the parameters are [var, nu, l] and the fit is
    repeated from nu = each value of ``nu_grid`` (MATLAB: 0.1:0.1:2, 3:3:50,
    starting from [30, nu, 0.5]); the fit with the smallest residual is kept.
    """
    acf = acf_name(acf)
    h = np.asarray(lags_, float)[1:]
    c = np.asarray(autocov, float)[1:]
    total_var = autocov[0]
    if acf != "matern":
        def res(p):
            return p[0] * correlation(h, p[1], acf) - c
        sol = least_squares(res, start, method="trf", **_TOL)
        return MomentFit(acf, sol.x, 2 * sol.cost, total_var)

    def res_wm(p):
        var, nu, l = p
        if nu <= 0 or l <= 0:
            return np.full_like(c, 1e6)
        r = var * correlation(h, l, "matern", nu) - c
        return r if np.all(np.isfinite(r)) else np.full_like(c, 1e6)
    if wm_starts is None:
        if nu_grid is None:
            nu_grid = np.unique(np.r_[np.arange(1, 21) / 10, np.arange(3, 51, 3)])
        wm_starts = [[30.0, nu0, 0.5] for nu0 in nu_grid]
    best = None
    for s0 in wm_starts:
        sol = least_squares(res_wm, s0, method="trf", **_TOL)
        if best is None or 2 * sol.cost < 2 * best.cost:
            best = sol
    var, nu, l = best.x
    return MomentFit("matern", [var, nu, l], 2 * best.cost, total_var)


def moment_method(x, z, y, lag_step, n_lags, bandwidth, acfs=("exponential", "gaussian"),
                  residuals=None):
    """Complete moment method: constant-mean residuals, autocovariance, fits.

    Returns (lags, autocovariance, npairs, {acf: MomentFit}).
    """
    y = np.asarray(y, float)
    r = y - y.mean() if residuals is None else np.asarray(residuals, float)
    lags_ = np.arange(n_lags) * lag_step
    cov, npairs = sample_autocovariance(x, z, r, lags_, bandwidth)
    fits = {acf_name(a): fit_autocovariance(lags_, cov, a) for a in acfs}
    return lags_, cov, npairs, fits


def fit_correlation(lags_, autocorr, acf="exponential", start=None, include_zero=True):
    """Least-squares fit of rho(tau) to the sample autocorrelation (measurement
    noise ignored; MATLAB MainMoment3.m, 'ACFExp', 'ACFGau', 'ACFWM').

    ``lags_`` and ``autocorr`` exclude lag 0; for the exponential and Gaussian
    ACFs the point (0, 1) is added (``include_zero``), as in MATLAB.  For the
    Whittle-Matern ACF the parameters are [nu, l] (MATLAB start [2, 5]).

    Returns (l, nu or None, SoF, resnorm).
    """
    acf = acf_name(acf)
    h = np.asarray(lags_, float)
    r = np.asarray(autocorr, float)
    if acf != "matern":
        if include_zero:
            h, r = np.r_[0.0, h], np.r_[1.0, r]
        sol = least_squares(lambda p: correlation(h, p[0], acf) - r, [start], method="trf", **_TOL)
        return sol.x[0], None, scale_of_fluctuation(sol.x[0], acf), 2 * sol.cost

    def res(p):
        nu, l = p
        if nu <= 0 or l <= 0:
            return np.full_like(r, 1e6)
        e = correlation(h, l, "matern", nu) - r
        return e if np.all(np.isfinite(e)) else np.full_like(r, 1e6)
    sol = least_squares(res, start, method="trf", **_TOL)
    nu, l = sol.x
    return l, nu, scale_of_fluctuation(l, "matern", nu), 2 * sol.cost

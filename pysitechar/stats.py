"""Data checks and model selection for Section 2.4.1.

* :func:`kendall_test`      - Kendall's tau test for a trend (stationarity)
* :func:`select_trend`      - choose the polynomial trend by BIC
* :func:`bartlett_split_test` - Bartlett's test for equal variance of two parts
* :func:`laplace_evidence`, :func:`select_acf` - Bayesian model class selection
"""
import numpy as np
from scipy import stats

from .mle import fit_mle, trend_matrix, neg_log_likelihood, TREND_MODELS
from .random_field import lags


def kendall_test(values, coordinate, alpha=0.05):
    """Kendall's tau test of a monotonic trend of ``values`` with ``coordinate``.

    Uses the statistic of the MATLAB code, z = 3 tau sqrt(n(n-1) / (2(2n+5))),
    compared with the standard normal quantile.

    Returns
    -------
    dict with tau, z, p-value and 'stationary' (True if no trend detected).
    """
    v = np.asarray(values, float)
    n = v.size
    tau = stats.kendalltau(v, coordinate)[0]
    zstat = 3 * tau * np.sqrt(n * (n - 1) / (2 * (2 * n + 5)))
    p = 2 * stats.norm.sf(abs(zstat))
    return {"tau": tau, "z": zstat, "p": p, "stationary": abs(zstat) <= stats.norm.ppf(1 - alpha / 2)}


def select_trend(x, z, y, acf="exponential", models=(1, 2, 3, 4, 5, 6, 7), verbose=True):
    """Fit each trend model by MLE and rank them by BIC (smallest is best).

    ``models`` are keys of :data:`pysitechar.mle.TREND_MODELS` or formulas.

    Returns
    -------
    list of (trend formula, BIC, MLEResult), sorted by BIC.
    """
    out = []
    for m in models:
        r = fit_mle(x, z, y, acf=acf, trend=m)
        out.append((r.trend, r.bic, r))
        if verbose:
            print("trend %-34s BIC = %9.3f   lx = %.3g, lz = %.3g" % (r.trend, r.bic, r.theta[0], r.theta[1]))
    out.sort(key=lambda t: t[1])
    return out


def residuals(fit, x, z, y):
    """Residuals of the data about the fitted trend (original units)."""
    return np.asarray(y) - trend_matrix(x, z, fit.trend) @ fit.theta[3:]


def bartlett_split_test(x, z, res, alpha=0.05):
    """Bartlett's test of equal variance for the two halves of the data
    split at the median x and, separately, at the median z.

    Returns
    -------
    list of (split description, p-value, equal variance accepted)
    """
    x, z, res = (np.asarray(a, float) for a in (x, z, res))
    out = []
    for name, c in (("vertical boundary at median x", x), ("horizontal boundary at median z", z)):
        cut = np.median(c)
        a, b = res[c <= cut], res[c > cut]
        p = stats.bartlett(a, b)[1]
        out.append((name, p, p > alpha))
    return out


def laplace_evidence(fit, x, z, y, prior_widths, d=1e-3):
    """Log evidence of a fitted model with a Laplace approximation.

    The prior is uniform over a box with the given widths (one per parameter,
    as in the MATLAB code Evidence.m).  The Hessian is taken with respect to
    the parameters themselves.

    ln evidence = ln prior + ln L(MPV) + (k/2) ln(2 pi) - (1/2) ln det H
    """
    X = trend_matrix(x, z, fit.trend)
    dx, dz = lags(x, z)

    def f(t):
        return neg_log_likelihood(t, np.asarray(y, float), dx, dz, X, fit.acf)

    p = fit.theta.copy()
    k = p.size
    H = np.zeros((k, k))
    f0 = f(p)
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = d
            ej[j] = d
            if i == j:
                H[i, i] = (f(p + ei) + f(p - ei) - 2 * f0) / d ** 2
            else:
                H[i, j] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * d * d)
    sign, logdet = np.linalg.slogdet(H)
    if sign <= 0:
        return np.nan
    return -np.sum(np.log(prior_widths)) - fit.nll + 0.5 * k * np.log(2 * np.pi) - 0.5 * logdet


def select_acf(x, z, y, trend="1", models=("exponential", "gaussian"), prior_widths=None,
               verbose=True):
    """Compare autocorrelation models by their (Laplace) evidence.

    With the same uniform prior for all models, the ratio of evidences does
    not depend on the prior widths.

    Returns
    -------
    dict {model: (log evidence, relative evidence, MLEResult)}
    """
    fits = {m: fit_mle(x, z, y, acf=m, trend=trend) for m in models}
    k = next(iter(fits.values())).theta.size
    widths = prior_widths if prior_widths is not None else np.ones(k)
    logev = {m: laplace_evidence(f, x, z, y, widths) for m, f in fits.items()}
    best = max(logev.values())
    out = {m: (logev[m], np.exp(logev[m] - best), fits[m]) for m in models}
    if verbose:
        for m, (le, rel, f) in out.items():
            print("%-12s -lnL = %8.3f   ln evidence = %8.3f   relative evidence = %.3f"
                  % (m, f.nll, le, rel))
    return out

"""Maximum likelihood estimation of random field parameters (Chapter 2).

Python translation of the MATLAB functions negloglike2dLogn0711.m,
negloglike2dLognN60_1709.m, ParaEst0711.m, calHesSVWRTLog.m and
calHesSVWRTLog181203.m.

Parameter vector (same order as the MATLAB code)::

    theta = [lx, lz, sigma, beta_1, beta_2, ...]

where the beta are the coefficients of the trend of the mean (original units).
For a constant mean, beta_1 is the mean.
"""
import re
import numpy as np
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.stats import norm

from .optimize import fminsearch
from .random_field import lags, correlation, lognormal_params, _acf_name

_PENALTY = 1e7          # value returned for inadmissible parameters (MATLAB: 10^7)

# Trend models 1-7 of the MATLAB code (Main2SelTrendOrder.m)
TREND_MODELS = {
    0: "1",
    1: "1 + x + z",
    2: "1 + x + z + x^2",
    3: "1 + x + z + z^2",
    4: "1 + x + z + x^2 + z^2",
    5: "1 + x + z + x^2 + z^2 + x^3",
    6: "1 + x + z + x^2 + z^2 + z^3",
    7: "1 + x + z + x^2 + z^2 + x^3 + z^3",
}


def parse_trend(trend):
    """Convert a trend formula such as ``"1 + x + z + z^2"`` into exponents.

    Returns a list of (power of x, power of z) pairs, one per trend term.
    Products such as ``x*z`` are allowed.
    """
    if isinstance(trend, int):
        trend = TREND_MODELS[trend]
    terms = []
    for term in trend.replace(" ", "").split("+"):
        if term == "1":
            terms.append((0, 0))
            continue
        px = pz = 0
        for factor in term.split("*"):
            m = re.fullmatch(r"([xz])(?:\^(\d+))?", factor)
            if m is None:
                raise ValueError("cannot read trend term %r" % term)
            power = int(m.group(2) or 1)
            if m.group(1) == "x":
                px += power
            else:
                pz += power
        terms.append((px, pz))
    return terms


def trend_matrix(x, z, trend):
    """Design matrix of the trend: one column per term."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    return np.column_stack([x ** px * z ** pz for px, pz in parse_trend(trend)])


def _nll_mvnpdf(ly, m_ln, s_ln, rho, sum_fn):
    """-log(mvnpdf(log(y), mu, corr2cov(s, rho))), step by step as MATLAB."""
    cov = rho * (s_ln[:, None] * s_ln[None, :])          # corr2cov
    R = cholesky(cov, lower=False, check_finite=False)   # cholcov -> chol
    xRinv = solve_triangular(R, ly - m_ln, trans="T", check_finite=False)   # X0 / R
    quad = sum_fn(xRinv ** 2)
    logdet = sum_fn(np.log(np.diag(R)))
    n = ly.size
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        return float(-np.log(np.exp(-0.5 * quad - logdet - n * np.log(2 * np.pi) / 2)))


def _nll_cholinv(ly, m_ln, s_ln, rho, sum_fn):
    """VerCPT/negloglike2dLogn0711.m, branch sigForNorm <= 1."""
    s = s_ln[0]
    vec = ly - m_ln
    inv_rho = np.linalg.inv(rho)
    L = cholesky(rho, lower=True, check_finite=False)
    logdet = 2 * sum_fn(np.log(np.diag(L)))
    n = ly.size
    return float(n / 2 * np.log(2 * np.pi) + 0.5 * logdet + 0.5 * n * np.log(s ** 2)
                 + 0.5 * (vec @ inv_rho @ vec) / s ** 2)


def _seq_sum(a):
    t = 0.0
    for v in np.ravel(a):
        t += v
    return t


# How -ln L is evaluated.  All give the same value up to rounding; the MATLAB
# variants repeat the operations of the original code so that fminsearch
# follows the same path even where the likelihood is flat.
NLL_FORMULA = "default"      # log-domain Cholesky; stable for large n (mvnpdf overflows for n ~ 1000)


def neg_log_likelihood(theta, y, dx, dz, X, acf="exponential", formula=None):
    """Negative log-likelihood of a lognormal random field, Eq. (2.3).

    Parameters
    ----------
    theta : array_like
        [lx, lz, sigma, beta...].
    y : ndarray
        Observations (original units, must be positive).
    dx, dz : ndarray
        Separation matrices from :func:`pysitechar.random_field.lags`.
    X : ndarray
        Trend design matrix from :func:`trend_matrix`.
    acf : {'exponential', 'gaussian'}
    """
    lx, lz, sigma = theta[0], theta[1], theta[2]
    if lx < 0 or lz < 0 or sigma < 0:
        return _PENALTY
    mean = X @ np.asarray(theta[3:], float)
    if np.min(mean) < 0:
        return _PENALTY
    m_ln, s_ln = lognormal_params(mean, sigma)
    rho = correlation(dx, dz, lx, lz, acf)
    if not np.all(np.isfinite(rho)):
        return _PENALTY
    formula = formula or NLL_FORMULA
    ly = np.log(y)
    try:
        if formula == "cholinv" and s_ln[0] <= 1 and np.ptp(s_ln) == 0:
            return _nll_cholinv(ly, m_ln, s_ln, rho, np.sum)
        if formula in ("mvnpdf", "cholinv"):
            return _nll_mvnpdf(ly, m_ln, s_ln, rho, np.sum)
        if formula == "mvnpdf_seq":
            return _nll_mvnpdf(ly, m_ln, s_ln, rho, _seq_sum)
        cov = (s_ln[:, None] * s_ln[None, :]) * rho
        R = cholesky(cov, lower=False, check_finite=False)
        r = solve_triangular(R, ly - m_ln, trans="T", check_finite=False)
        return float(0.5 * r @ r + np.sum(np.log(np.diag(R))) + 0.5 * len(y) * np.log(2 * np.pi))
    except (LinAlgError, ValueError):
        return _PENALTY


def hessian_log(fun, theta, d=0.01, n_log=3):
    """Finite-difference Hessian of ``fun`` (MATLAB calHesSVWRTLog.m).

    Derivatives are taken with respect to ln(theta_i) for the first ``n_log``
    parameters (lx, lz, sigma) and with respect to theta_i for the others.

    ``d`` is a scalar step (as in MATLAB) or one step per parameter.
    """
    theta = np.asarray(theta, float)
    k = theta.size
    d = np.broadcast_to(np.asarray(d, float), (k,))

    def step(t, i, sign):
        t = t.copy()
        if i < n_log:
            t[i] = t[i] * np.exp(d[i]) if sign > 0 else t[i] / np.exp(d[i])
        else:
            t[i] = t[i] + d[i] if sign > 0 else t[i] - d[i]
        return t

    f0 = fun(theta)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                H[i, i] = (fun(step(theta, i, 1)) + fun(step(theta, i, -1)) - 2 * f0) / d[i] ** 2
            else:
                A = fun(step(step(theta, i, 1), j, 1))
                B = fun(step(step(theta, i, 1), j, -1))
                C = fun(step(step(theta, i, -1), j, 1))
                D = fun(step(step(theta, i, -1), j, -1))
                H[i, j] = (A - B - C + D) / (4 * d[i] * d[j])
    return H


def hessian_steps(X, d=0.01):
    """Steps for :func:`hessian_log`.

    ``d`` for ln(lx), ln(lz), ln(sigma).  For a trend coefficient, the step is
    scaled so that it changes the mean by at most ``d``: d / max|X_j|.  For a
    constant mean this is ``d``, as in the MATLAB code.  (The MATLAB code used
    ``d`` for every trend coefficient, which is too large for coefficients of
    x^2 or z^2 and can make the Hessian indefinite.)
    """
    return np.r_[[d] * 3, d / np.max(np.abs(X), axis=0)]


class MLEResult:
    """Result of :func:`fit_mle`.

    Attributes
    ----------
    theta : ndarray
        Estimated [lx, lz, sigma, beta...].
    params : dict
        Named estimates: 'lx', 'lz', 'sigma', and 'mu' (constant trend) or
        'beta' (non-constant trend).
    nll : float
        Minimum negative log-likelihood.
    bic : float
        Bayesian information criterion, ln(n) k + 2 nll.
    std_log : ndarray
        Standard deviations of [ln lx, ln lz, ln sigma, beta...] from the
        inverse Hessian (NaN where the variance is negative).
    valid : dict
        True if the standard deviation of ln(lx) / ln(lz) is finite and
        <= ``max_std_log``.  If False, the estimate lies in a flat part of
        the likelihood and its value is arbitrary (see the Notes of
        :func:`fit_mle`).
    """

    def __init__(self, theta, nll, hessian, n, trend, acf, max_std_log=10.0):
        self.theta = np.asarray(theta, float)
        self.nll = nll
        self.hessian = hessian
        self.n = n
        self.trend = trend
        self.acf = acf
        k = self.theta.size
        self.bic = np.log(n) * k + 2 * nll
        self.var_log = _inverse_diagonal(hessian)
        with np.errstate(invalid="ignore"):
            self.std_log = np.where(self.var_log > 0, np.sqrt(np.abs(self.var_log)), np.nan)
        ok = np.isfinite(self.std_log) & (self.std_log <= max_std_log)
        self.valid = {"lx": bool(ok[0]), "lz": bool(ok[1])}
        beta = self.theta[3:]
        self.params = {"lx": self.theta[0], "lz": self.theta[1], "sigma": self.theta[2]}
        if len(beta) == 1:
            self.params["mu"] = beta[0]
        else:
            self.params["beta"] = beta

    def ci(self, level=0.95, method="paper"):
        """Confidence intervals of lx, lz and sigma (lognormal assumption).

        method='paper' (default) reproduces the journal paper: est * exp(+-2 / sqrt(H_ii));
        method='wald' uses the diagonal of the inverse Hessian (standard, uses ``level``);
        method='conditional' uses 1/sqrt(H_ii), i.e. each parameter varies
        with the others fixed at their estimates (narrower).
        """
        q = norm.ppf(0.5 + level / 2)
        if method == "wald":
            sd = self.std_log
        elif method in ("conditional", "paper"):
            h = np.diag(self.hessian)
            with np.errstate(divide="ignore", invalid="ignore"):
                sd = np.where(h > 0, 1 / np.sqrt(np.abs(h)), np.nan)
            if method == "paper":            # est * exp(+-2 SD), as in the journal paper
                q = 2.0
        else:
            raise ValueError("method must be 'wald', 'conditional' or 'paper'")
        out = {}
        for i, name in enumerate(("lx", "lz", "sigma")):
            s = sd[i]
            if np.isfinite(s) and s <= 10:
                out[name] = (self.theta[i] * np.exp(-q * s), self.theta[i] * np.exp(q * s))
            else:
                out[name] = (0.0, np.inf)
        return out

    def summary(self):
        ci = self.ci()
        lines = ["MLE of random field parameters (%s ACF, trend: %s, n = %d)"
                 % (self.acf, self.trend, self.n),
                 "%-8s %12s %22s %8s" % ("param", "estimate", "95% CI (+-2 SD)", "valid")]
        for name in ("lx", "lz", "sigma"):
            lo, hi = ci[name]
            v = self.valid.get(name, True)
            lines.append("%-8s %12.4g   [%8.4g, %8.4g] %8s" % (name, self.params[name], lo, hi,
                                                            "yes" if v else "NO"))

        for i, b in enumerate(self.theta[3:]):
            name = "mu" if len(self.theta) == 4 else "beta_%d" % (i + 1)
            lines.append("%-8s %12.4g" % (name, b))
        if not all(self.valid.values()):
            lines.append("NOTE: an invalid ACD lies in a flat part of the likelihood; its value is "
                         "arbitrary\n      (it may differ between software) - use the resampling method.")
        lines.append("-ln L = %.4f,  BIC = %.4f" % (self.nll, self.bic))
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


def _inverse_diagonal(H, flat_tol=1e-6):
    """Diagonal of inv(H), as MATLAB ``diag(H^(-1))``.

    If H is exactly singular because a parameter has no influence on the
    likelihood (its row of H is ~0, e.g. lx -> 0), that parameter gets an
    infinite variance and the remaining block is inverted on its own.  (MATLAB
    would return Inf for all parameters in this case.)
    """
    k = H.shape[0]
    try:
        return np.diag(np.linalg.inv(H)).copy()
    except LinAlgError:
        pass
    flat = np.max(np.abs(H), axis=1) < flat_tol
    var = np.full(k, np.inf)
    keep = ~flat
    if keep.any():
        try:
            var[keep] = np.diag(np.linalg.inv(H[np.ix_(keep, keep)]))
        except LinAlgError:
            var[keep] = np.inf
    return var


def _default_starts(y, X, trend_terms):
    """Starting points used in the MATLAB code."""
    if trend_terms == [(0, 0)]:
        s, m = np.std(y, ddof=1), np.mean(y)
        return [[25, 2, s, m], [15, 2, s, m], [3, 1, s, m]]      # ParaEst0711.m
    beta0 = np.linalg.lstsq(X, y, rcond=None)[0]
    return [[1, 1, 15, *beta0], [5, 2, 15, *beta0], [15, 5, 15, *beta0]]  # Main2SelTrendOrder.m


def fit_mle(x, z=None, y=None, acf="exponential", trend="1", starts=None,
            hessian_step=0.01, max_std_log=10.0):
    """Maximum likelihood estimates of lx, lz, sigma and the trend.

    Parameters
    ----------
    x, z, y : array_like
        Coordinates (m) and observations.  Alternatively pass a DataFrame with
        columns ``x``, ``z`` and ``value`` as the first argument.
    acf : {'exponential', 'gaussian'}
        Autocorrelation model, Eq. (2.2a) or (2.2b).
    trend : str or int
        Trend of the mean, e.g. ``"1"`` (constant) or ``"1 + x + z + z^2"``;
        an integer 1-7 selects the MATLAB trend models.
    starts : list of array_like, optional
        Starting points [lx, lz, sigma, beta...].  Default: those of the
        original MATLAB code.
    hessian_step : float
        Step for the finite-difference Hessian (MATLAB: 0.01).
    max_std_log : float
        An ACD is invalid if the standard deviation of its logarithm exceeds
        this value or cannot be computed.

    Returns
    -------
    MLEResult

    Notes
    -----
    Flat likelihood and invalid ACDs.  When the data contain almost no
    information about an ACD (typically lx when boreholes are far apart), the
    log-likelihood is practically flat over a range of values, e.g. lx from 0
    to about 0.4 m (Figure 2.6).  Every value in that range fits the data
    equally well, so the value at which the Nelder-Mead search stops depends
    on the last digits of the floating-point arithmetic.  Different software
    (MATLAB and Python), computers or library versions can therefore return
    different values in the flat range, for example lx = 0.30 m in Python and
    0.46 m in MATLAB for SPT layout scheme 2 (Section 2.4.1).  Such an
    estimate has an infinite (or > 10) standard deviation of ln(ACD) and is
    flagged in ``result.valid``.  Do not use its value; report the ACD as
    invalid and apply the resampling method (Section 2.3).  Estimates of
    valid ACDs are reproducible: they agree with the original MATLAB code to
    better than 1e-6 (see verification/VERIFICATION_ch02.md).
    """
    if z is None and y is None:                       # DataFrame input
        df = x
        x, z, y = df["x"].values, df["z"].values, df["value"].values
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    acf = _acf_name(acf)
    trend_str = TREND_MODELS[trend] if isinstance(trend, int) else trend
    terms = parse_trend(trend_str)
    X = trend_matrix(x, z, terms_to_str(terms))
    dx, dz = lags(x, z)

    def fun(theta):
        return neg_log_likelihood(theta, y, dx, dz, X, acf)

    if starts is None:
        starts = _default_starts(y, X, terms)
    constant = terms == [(0, 0)]
    best_x, best_f = None, 1e6 if constant else 1e7
    for s in starts:
        xs, fs = fminsearch(fun, s)          # run twice to ensure convergence,
        xs, fs = fminsearch(fun, xs)         # as in the MATLAB code
        if (fs <= best_f) if constant else (fs < best_f):
            best_x, best_f = xs, fs
    H = hessian_log(fun, best_x, hessian_steps(X, hessian_step), n_log=3)
    return MLEResult(best_x, best_f, H, len(y), trend_str, acf, max_std_log)


def terms_to_str(terms):
    parts = []
    for px, pz in terms:
        if px == 0 and pz == 0:
            parts.append("1")
            continue
        f = []
        if px:
            f.append("x" if px == 1 else "x^%d" % px)
        if pz:
            f.append("z" if pz == 1 else "z^%d" % pz)
        parts.append("*".join(f))
    return " + ".join(parts)

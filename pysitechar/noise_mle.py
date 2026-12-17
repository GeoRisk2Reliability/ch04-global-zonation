"""MLE of a normal random field with measurement noise (Chapter 3).

Python translation of the MATLAB functions NLL2dNormISOCMNCT.m,
negloglike2dNormISOCMNConTrend181107.m and negloglike2dNormISOCMN.m, and of
the drivers main3MLEmethod.m / main3MLEmethodConsTrend2.m (James Bay data).

Model::

    Y(x) = t(x) + e(x) + n(x)

t(x) is the trend (constant or polynomial), e(x) a zero-mean normal random
field with standard deviation sigma_iv and an isotropic autocorrelation
function rho(tau) of the Euclidean distance tau, and n(x) independent
measurement noise with standard deviation sigma_mn.  The covariance matrix is

    C = sigma_iv^2 R(tau) + sigma_mn^2 I.

Parameter vector::

    theta = [l, sigma_iv, sigma_mn, (nu,) beta_1, beta_2, ...]

``l`` is the ACF parameter (not the scale of fluctuation, see
:func:`scale_of_fluctuation`); ``nu`` (smoothness) is present only for the
Whittle-Matern ACF.  For a constant mean, beta_1 is the mean.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.special import gammaln, kv

from .optimize import fminsearch
from .mle import trend_matrix

_PENALTY = 1e7          # value returned for inadmissible parameters (MATLAB: 10^7)

ACFS = ("exponential", "gaussian", "matern")


def acf_name(acf):
    a = acf.lower()
    if a in ("exp", "exponential", "singleexp", "single exponential"):
        return "exponential"
    if a in ("gau", "gaussian", "squared exponential"):
        return "gaussian"
    if a in ("wm", "matern", "whittle-matern", "whittle-matérn"):
        return "matern"
    raise ValueError("unknown ACF %r" % acf)


def correlation(tau, l, acf="exponential", nu=None):
    """Autocorrelation coefficient at distance ``tau`` (Eqs 3.x).

    exponential: exp(-tau / l)
    gaussian:    exp(-(tau / l)^2)
    matern:      2^(1-nu) / Gamma(nu) (tau/l)^nu K_nu(tau/l), and 1 at tau = 0
    """
    tau = np.abs(np.asarray(tau, float))
    acf = acf_name(acf)
    if acf == "exponential":
        return np.exp(-tau / l)
    if acf == "gaussian":
        return np.exp(-(tau / l) ** 2)
    h = tau / l
    # log form: 2^(1-nu)/Gamma(nu) and K_nu overflow separately for large nu
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        r = np.exp((1 - nu) * np.log(2) - gammaln(nu) + nu * np.log(h) + np.log(kv(nu, h)))
    return np.where(h == 0, 1.0, r)


def scale_of_fluctuation(l, acf="exponential", nu=None):
    """Scale of fluctuation (SoF) from the ACF parameter ``l``.

    exponential: 2 l;  gaussian: sqrt(pi) l;
    matern: 2 sqrt(pi) Gamma(nu + 1/2) / Gamma(nu) l  (Eq. 4 of the paper).
    """
    acf = acf_name(acf)
    if acf == "exponential":
        return 2 * l
    if acf == "gaussian":
        return np.sqrt(np.pi) * l
    return l * 2 * np.sqrt(np.pi) * np.exp(gammaln(nu + 0.5) - gammaln(nu))


def distances(x, z=None):
    """Matrix of Euclidean distances between the points (x, z)."""
    x = np.asarray(x, float)
    dx = x[:, None] - x[None, :]
    if z is None:
        return np.abs(dx)
    z = np.asarray(z, float)
    dz = z[:, None] - z[None, :]
    return np.sqrt(dx ** 2 + dz ** 2)


def n_acf_params(acf):
    return 4 if acf_name(acf) == "matern" else 3


def neg_log_likelihood(theta, y, tau, X, acf="exponential", rho_fn=None):
    """-ln L of the normal random field with measurement noise.

    Same value as MATLAB ``-log(mvnpdf(y, mean, C))``; evaluated in the log
    domain with a Cholesky factor.
    """
    acf = acf_name(acf)
    k = n_acf_params(acf)
    l, s_iv, s_mn = theta[0], theta[1], theta[2]
    nu = theta[3] if acf == "matern" else None
    if l < 0 or s_iv < 0 or s_mn < 0 or (nu is not None and nu <= 0):
        return _PENALTY
    mean = X @ np.asarray(theta[k:], float)
    rho = correlation(tau, l, acf, nu) if rho_fn is None else rho_fn(l, nu)
    if not np.all(np.isfinite(rho)):
        return _PENALTY
    C = s_iv ** 2 * rho
    C[np.diag_indices_from(C)] += s_mn ** 2
    try:
        R = cholesky(C, lower=False, check_finite=False)
    except (LinAlgError, ValueError):
        return _PENALTY
    r = solve_triangular(R, y - mean, trans="T", check_finite=False)
    return float(0.5 * r @ r + np.sum(np.log(np.diag(R))) + 0.5 * len(y) * np.log(2 * np.pi))


class NoiseNLL:
    """-ln L as a picklable callable of theta (for parallel profiles)."""

    def __init__(self, x, z, y, acf="exponential", trend="1", sof_param=False):
        """``sof_param=True``: theta[0] is the scale of fluctuation instead of
        the ACF parameter l (as in the MATLAB W-M code), so that a profile over
        theta[0] holds SoF fixed while nu varies."""
        self.sof_param = sof_param
        self.acf = acf_name(acf)
        self.trend = trend
        x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        zz = np.zeros_like(x) if z is None else np.asarray(z, float)
        self.X = trend_matrix(x, zz, trend)
        self.tau = distances(x, z)
        # distinct distances: the ACF (a Bessel function for W-M) is evaluated
        # once per distinct value (few on a regular grid)
        self._tau_u, self._tau_inv = np.unique(self.tau, return_inverse=True)
        self.k = n_acf_params(self.acf)

    def rho(self, l, nu=None):
        if self.sof_param:
            l = l / scale_of_fluctuation(1.0, self.acf, nu)
        return correlation(self._tau_u, l, self.acf, nu)[self._tau_inv].reshape(self.tau.shape)

    def __call__(self, theta):
        return neg_log_likelihood(theta, self.y, self.tau, self.X, self.acf, rho_fn=self.rho)

    def gls(self, cov_params):
        """Trend coefficients maximising L for given [l, sigma_iv, sigma_mn, (nu)]
        (generalised least squares), and the resulting -ln L."""
        l, s_iv, s_mn = cov_params[0], cov_params[1], cov_params[2]
        nu = cov_params[3] if self.acf == "matern" else None
        if l <= 0 or s_iv < 0 or s_mn < 0 or (nu is not None and nu <= 0):
            return None, _PENALTY
        rho = self.rho(l, nu)
        if not np.all(np.isfinite(rho)):
            return None, _PENALTY
        C = s_iv ** 2 * rho
        C[np.diag_indices_from(C)] += s_mn ** 2
        try:
            R = cholesky(C, lower=False, check_finite=False)
        except (LinAlgError, ValueError):
            return None, _PENALTY
        Xw = solve_triangular(R, self.X, trans="T", check_finite=False)
        yw = solve_triangular(R, self.y, trans="T", check_finite=False)
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        r = yw - Xw @ beta
        nll = float(0.5 * r @ r + np.sum(np.log(np.diag(R))) + 0.5 * len(self.y) * np.log(2 * np.pi))
        return beta, nll

    def concentrated(self, cov_params):
        return self.gls(cov_params)[1]


class NoiseMLEResult:
    """Result of :func:`fit_noise_mle`."""

    def __init__(self, theta, nll, n, acf, trend, fun=None):
        self.fun = fun
        self.theta = np.asarray(theta, float)
        self.nll = float(nll)
        self.n = n
        self.acf = acf
        self.trend = trend
        k = n_acf_params(acf)
        self.k = k
        self.sigma_iv = self.theta[1]
        self.sigma_mn = self.theta[2]
        self.nu = self.theta[3] if acf == "matern" else None
        self.beta = self.theta[k:]
        if fun is not None and fun.sof_param:
            self.sof = self.theta[0]
            self.l = self.sof / scale_of_fluctuation(1.0, acf, self.nu)
        else:
            self.l = self.theta[0]
            self.sof = scale_of_fluctuation(self.l, acf, self.nu)
        self.bic = np.log(n) * self.theta.size + 2 * self.nll
        self.loglik = -self.nll

    def summary(self):
        lines = ["MLE, normal random field with measurement noise (%s ACF, trend: %s, n = %d)"
                 % (self.acf, self.trend, self.n),
                 "  l = %.4g, SoF = %.4g" % (self.l, self.sof)]
        if self.nu is not None:
            lines.append("  nu = %.4g" % self.nu)
        lines += ["  sigma_iv = %.4g (var %.4g)" % (self.sigma_iv, self.sigma_iv ** 2),
                  "  sigma_mn = %.4g (var %.4g)" % (self.sigma_mn, self.sigma_mn ** 2),
                  "  beta = %s" % np.array2string(self.beta, precision=6),
                  "  ln L = %.4f, BIC = %.4f" % (self.loglik, self.bic)]
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


def fit_noise_mle(x, z=None, y=None, acf="exponential", trend="1", starts=None,
                  n_restarts=3, fixed=None, gls=False, sof_param=False):
    """Maximum likelihood estimates of [l, sigma_iv, sigma_mn, (nu,) beta...].

    Parameters
    ----------
    x, z : array_like
        Coordinates.  ``z=None`` for one-dimensional data.
    y : array_like
        Observations.
    acf : {'exponential', 'gaussian', 'matern'}
    trend : str
        Trend of the mean in x and z, e.g. ``"1"`` or ``"1 + x + z"``
        (for 1D data use x only, e.g. ``"1 + x + x^2"``).
    starts : list of array_like, optional
        Starting points.  Default: those of the MATLAB drivers
        (l = 1, 10, 30, 50, 100; sigma_iv = SD of y; sigma_mn = 10;
        trend from least squares).
    n_restarts : int
        fminsearch is restarted from its own result this many times in total
        (MATLAB: 3).
    fixed : dict, optional
        {index: value} of parameters held fixed (e.g. {3: 37.665} fixes the
        mean, as in main3MLEmethodConsFixedTrend.m).
    gls : bool
        If True, only the covariance parameters are searched and the trend
        coefficients are the generalised-least-squares estimates (the exact
        maximum over the trend).  ``starts`` then needs only the covariance
        parameters.  Recommended when trend coefficients are badly scaled
        (e.g. x^2 with x in mm), where Nelder-Mead over all parameters
        converges poorly.
    sof_param : bool
        If True, theta[0] (and the starting points) are the scale of
        fluctuation instead of l (MATLAB W-M code).
    """
    nll = NoiseNLL(x, z, y, acf, trend, sof_param=sof_param)
    y = nll.y
    if starts is None:
        beta0 = np.linalg.lstsq(nll.X, y, rcond=None)[0]
        sd = np.std(y, ddof=1)
        extra = [1.0] if nll.acf == "matern" else []
        starts = [[l0, sd, 10.0, *extra, *beta0] for l0 in (1, 10, 30, 50, 100)]
    if gls:
        # search over the covariance parameters only; the trend is the GLS
        # estimate for each covariance (exact concentrated likelihood)
        k = nll.k
        best_t, best_f = None, np.inf
        for s in starts:
            t = np.asarray(s, float)[:k]
            for _ in range(n_restarts):
                t, f = fminsearch(nll.concentrated, t)
            if f < best_f:
                best_t, best_f = t, f
        beta, best_f = nll.gls(best_t)
        return NoiseMLEResult(np.r_[best_t, beta], best_f, len(y), nll.acf, trend, fun=nll)
    fixed = fixed or {}
    best_t, best_f = None, np.inf
    for s in starts:
        t, f = _minimise_with_fixed(nll, s, fixed, n_restarts)
        if f < best_f:
            best_t, best_f = t, f
    return NoiseMLEResult(best_t, best_f, len(y), nll.acf, trend, fun=nll)


def _minimise_with_fixed(fun, start, fixed, n_restarts):
    """fminsearch over the free parameters (MATLAB NLL2dNormISOCMNCT.m + FixValue)."""
    start = np.asarray(start, float)
    free = [i for i in range(len(start)) if i not in fixed]
    t = start.copy()
    for i, v in fixed.items():
        t[i] = v

    def f_free(tf):
        tt = t.copy()
        tt[free] = tf
        return fun(tt)

    tf = start[free]
    for _ in range(n_restarts):
        tf, f = fminsearch(f_free, tf)
    t[free] = tf
    return t, f


# ---------------------------------------------------------------------------
# Confidence intervals: Wald test (WT) and likelihood ratio test (LRT)
# ---------------------------------------------------------------------------

def wald_ci(res, q=2.0, d=0.01, gls=False):
    """Wald-test CIs (MATLAB calHesSVWRTLog181107.m).

    The Hessian of -ln L is taken with respect to ln(l), ln(sigma_iv),
    ln(sigma_mn) (and ln(nu)) and to the trend coefficients; the CI of a
    positive parameter is est * exp(+-q SD), that of a trend coefficient
    est +- q SD.  q = 2 as in the paper (1.96 for an exact 95% interval).

    gls=True: the Hessian of the concentrated likelihood (trend profiled out
    by GLS) over the covariance parameters only.  Its inverse equals the
    covariance-parameter block of the full inverse Hessian, and it avoids
    finite-difference steps on badly scaled trend coefficients.

    Returns {name: (low, high)} and the standard deviations.
    """
    from .mle import hessian_log
    if gls:
        H = hessian_log(res.fun.concentrated, res.theta[:res.k], d, n_log=res.k)
    else:
        H = hessian_log(res.fun, res.theta, d, n_log=res.k)
    with np.errstate(invalid="ignore"):
        var = np.diag(np.linalg.inv(H))
        sd = np.where(var > 0, np.sqrt(np.abs(var)), np.nan)
    out = {}
    names = param_names(res.acf, len(res.theta))
    if res.fun.sof_param:
        names[0] = "sof"
    for i, name in enumerate(names[:len(sd)]):
        if i < res.k:
            out[name] = (res.theta[i] * np.exp(-q * sd[i]), res.theta[i] * np.exp(q * sd[i]))
        else:
            out[name] = (res.theta[i] - q * sd[i], res.theta[i] + q * sd[i])
    return out, sd


def param_names(acf, n):
    names = ["l", "sigma_iv", "sigma_mn"] + (["nu"] if acf_name(acf) == "matern" else [])
    nb = n - len(names)
    return names + (["mu"] if nb == 1 else ["beta_%d" % (i + 1) for i in range(nb)])


def _profile_point(args):
    fun, theta_hat, idx, vals, starts, n_restarts = args
    fixed = dict(zip(idx, vals))
    best_t, best_f = None, np.inf
    for s in [theta_hat] + list(starts or []):
        t, f = _minimise_with_fixed(fun, s, fixed, n_restarts)
        if f < best_f:
            best_t, best_f = t, f
    return best_t, -best_f


def profile_loglik(res, idx, grids, starts=None, n_restarts=2, n_jobs=1, gls=False):
    """Profile log-likelihood (MATLAB ProfileLL.m).

    Parameters
    ----------
    res : NoiseMLEResult
    idx : int or (int, int)
        Index (indices) of the parameter(s) held fixed, in the order of theta.
    grids : array or (array, array)
        Values of the fixed parameter(s).
    starts : list of theta, optional
        Extra starting points; the MLE is always used (as in MATLAB), and the
        largest likelihood is kept.
    n_restarts : int
        fminsearch runs per start (MATLAB: 2).
    gls : bool
        Search only the covariance parameters; the trend is the GLS estimate
        at each point (exact).  ``idx`` and ``starts`` then refer to the
        covariance parameters, and ``thetas`` holds them only.

    Returns
    -------
    pll : ndarray, shape (n,) or (n2, n1) as in MATLAB
    thetas : ndarray, optimal full parameter vectors, one row per grid point
    """
    fun, theta_hat = res.fun, res.theta
    if gls:
        fun, theta_hat = res.fun.concentrated, res.theta[:res.k]
    one = np.isscalar(idx)
    if one:
        pts = [(v,) for v in np.asarray(grids, float)]
        idx = (idx,)
    else:
        g1, g2 = (np.asarray(g, float) for g in grids)
        pts = [(a, b) for a in g1 for b in g2]           # MATLAB order: P1 outer, P2 inner
    args = [(fun, theta_hat, idx, p, starts, n_restarts) for p in pts]
    if n_jobs > 1:
        from multiprocessing import Pool
        with Pool(n_jobs) as pool:
            out = pool.map(_profile_point, args, chunksize=max(1, len(args) // (8 * n_jobs)))
    else:
        out = [_profile_point(a) for a in args]
    thetas = np.array([o[0] for o in out])
    pll = np.array([o[1] for o in out])
    if not one:
        pll = pll.reshape(len(g1), len(g2)).T
    return pll, thetas


def lrt_threshold(max_loglik, level=0.95, dof=1):
    """Profile log-likelihood threshold of the LRT CI/CR (Eq. 1)."""
    from scipy.stats import chi2
    return max_loglik - 0.5 * chi2.ppf(level, dof)


def lrt_ci(grid, pll, max_loglik, level=0.95):
    """LRT confidence interval from a 1D profile.

    The bounds are interpolated linearly where the profile crosses the
    threshold.  A bound is returned as the grid end with ``open`` = True
    when the profile is still above the threshold there (the interval is
    unbounded within the grid, e.g. an infinite upper bound).
    """
    grid = np.asarray(grid, float)
    pll = np.asarray(pll, float)
    thr = lrt_threshold(max_loglik, level)
    above = pll >= thr
    i_best = int(np.argmax(pll))
    lo = i_best
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = i_best
    while hi < len(grid) - 1 and above[hi + 1]:
        hi += 1

    def cross(i, j):
        return grid[i] + (thr - pll[i]) * (grid[j] - grid[i]) / (pll[j] - pll[i])

    low = grid[0] if lo == 0 else cross(lo - 1, lo)
    high = grid[-1] if hi == len(grid) - 1 else cross(hi, hi + 1)
    return low, high, (lo == 0, hi == len(grid) - 1)


def lrt_bounds(res, idx, level=0.95, gls=True, rel_tol=1e-3, step=1.25, max_factor=100.0,
               n_restarts=2):
    """95% LRT CI of the positive parameter theta[idx] by bracketing and bisection.

    Much cheaper than a dense profile grid (MATLAB evaluated a coarse grid and
    re-evaluated it densely near the threshold, see VerCPT/1d/note.txt).
    Moving outwards from the MLE in steps of ``step`` (x or /), the profile is
    maximised with the previous optimum and the MLE as starting points; the
    crossing of the threshold is then located by bisection on ln(theta[idx])
    to a relative tolerance ``rel_tol``.  A bound is None if the profile is
    still above the threshold at ``max_factor`` times (or 1/``max_factor``)
    the estimate (unbounded CI).
    """
    thr = lrt_threshold(res.loglik, level)
    if gls:
        fun, theta_hat = res.fun.concentrated, np.asarray(res.theta[:res.k], float)
    else:
        fun, theta_hat = res.fun, np.asarray(res.theta, float)

    def prof(v, start):
        best_t, best_f = None, np.inf
        for s in (start, theta_hat):
            t, f = _minimise_with_fixed(fun, s, {idx: v}, n_restarts)
            if f < best_f:
                best_t, best_f = t, f
        return -best_f, best_t

    v0 = theta_hat[idx]
    bounds = []
    for direction in (-1, 1):
        inside, start, outside = v0, theta_hat, None
        v = v0 * step ** direction
        while abs(np.log(v / v0)) <= np.log(max_factor):
            ll, t = prof(v, start)
            if ll < thr:
                outside = v
                break
            inside, start = v, t
            v = v * step ** direction
        if outside is None:
            bounds.append(None)
            continue
        while abs(np.log(outside / inside)) > rel_tol:
            mid = np.sqrt(inside * outside)
            ll, t = prof(mid, start)
            if ll < thr:
                outside = mid
            else:
                inside, start = mid, t
        bounds.append(np.sqrt(inside * outside))
    return bounds[0], bounds[1]


class SeparableNoiseNLL:
    """-ln L of a 2D normal random field with a separable ACF and measurement
    noise (MATLAB VerCPT/multipleBH_WM/NLL2dNorm.m, ACFt = 'WM').

    rho(dx, dz) = rho_x(|dx|) rho_z(|dz|).  Covariance parameters
    theta[:k] = [a_x, a_z, sigma_iv, sigma_mn, (nu_x, nu_z)], where a is the
    SoF (``sof_param=True``, as in MATLAB) or the ACF parameter l.  The ACF is
    evaluated on the distinct |dx| and |dz| only.
    """

    def __init__(self, x, z, y, acf="matern", trend="1", sof_param=True):
        self.acf = acf_name(acf)
        self.trend = trend
        self.sof_param = sof_param
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        self.y = np.asarray(y, float)
        self.X = trend_matrix(x, z, trend)
        dx = np.abs(x[:, None] - x[None, :])
        self._dx_u, inv = np.unique(dx, return_inverse=True)
        self._dx_inv = inv.astype(np.int32).reshape(dx.shape)
        del dx
        dz = np.round(np.abs(z[:, None] - z[None, :]), 9)
        self._dz_u, inv = np.unique(dz, return_inverse=True)
        self._dz_inv = inv.astype(np.int32).reshape(dz.shape)
        del dz, inv
        self.k = 6 if self.acf == "matern" else 4

    def _rho1(self, d, a, nu):
        l = a / scale_of_fluctuation(1.0, self.acf, nu) if self.sof_param else a
        return correlation(d, l, self.acf, nu)

    def gls(self, cp):
        ax, az, s_iv, s_mn = cp[0], cp[1], cp[2], cp[3]
        nux, nuz = (cp[4], cp[5]) if self.acf == "matern" else (None, None)
        if min(ax, az) <= 0 or s_iv < 0 or s_mn < 0 or (nux is not None and min(nux, nuz) <= 0):
            return None, _PENALTY
        rx = self._rho1(self._dx_u, ax, nux)
        rz = self._rho1(self._dz_u, az, nuz)
        if not (np.all(np.isfinite(rx)) and np.all(np.isfinite(rz))):
            return None, _PENALTY
        C = rx[self._dx_inv]
        C *= rz[self._dz_inv]
        C *= s_iv ** 2
        C[np.diag_indices_from(C)] += s_mn ** 2
        try:
            R = cholesky(C, lower=False, overwrite_a=True, check_finite=False)
        except (LinAlgError, ValueError):
            return None, _PENALTY
        Xw = solve_triangular(R, self.X, trans="T", check_finite=False)
        yw = solve_triangular(R, self.y, trans="T", check_finite=False)
        beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        r = yw - Xw @ beta
        nll = float(0.5 * r @ r + np.sum(np.log(np.diag(R))) + 0.5 * len(self.y) * np.log(2 * np.pi))
        return beta, nll

    def concentrated(self, cp):
        return self.gls(cp)[1]


def fit_separable_mle(x, z, y, starts, acf="matern", trend="1", n_restarts=1, sof_param=True,
                      verbose=False):
    """MLE for :class:`SeparableNoiseNLL` (trend by GLS).

    ``starts``: covariance parameters [a_x, a_z, sigma_iv, sigma_mn, (nu_x, nu_z)].
    MATLAB (Main3EstParaSampleBH.m) ran fminsearch once from each start.
    Returns a dict with theta (covariance parameters), beta, loglik, bic.
    """
    f = SeparableNoiseNLL(x, z, y, acf, trend, sof_param)
    best_t, best_f = None, np.inf
    for s in starts:
        t = np.asarray(s, float)
        for _ in range(n_restarts):
            t, fv = fminsearch(f.concentrated, t)
            if verbose:
                print("  start %s -> %s, -lnL %.3f" % (np.round(s, 3), np.round(t, 4), fv), flush=True)
        if fv < best_f:
            best_t, best_f = t, fv
    beta, nll = f.gls(best_t)
    n = len(f.y)
    kpar = best_t.size + beta.size
    return {"theta": best_t, "beta": beta, "loglik": -nll, "n": n,
            "bic": np.log(n) * kpar + 2 * nll, "n_params": kpar}


class KroneckerNoiseNLL:
    """-ln L of a separable 2D random field with measurement noise on a
    complete grid (all soundings sampled at the same depths).

    With Y[i, j] the reading at x_i, z_j, the covariance of vec(Y) (z varying
    fastest) is  C = sigma_iv^2 (R_x kron R_z) + sigma_mn^2 I.  With the
    eigen-decompositions R_x = Q_x L_x Q_x', R_z = Q_z L_z Q_z', the
    likelihood is exact and costs O(nx^3 + nz^3) instead of O((nx nz)^3):
        ln det C = sum_ij ln(sigma_iv^2 lx_i lz_j + sigma_mn^2)
        r' C^-1 r = sum_ij (Q_x' R Q_z)_ij^2 / (sigma_iv^2 lx_i lz_j + sigma_mn^2)
    The mean is constant and estimated by GLS.  Parameters as
    :class:`SeparableNoiseNLL`: [a_x, a_z, sigma_iv, sigma_mn, (nu_x, nu_z)].
    """

    def __init__(self, xg, zg, Y, acf="matern", sof_param=True):
        self.acf = acf_name(acf)
        self.sof_param = sof_param
        self.xg = np.asarray(xg, float)
        self.zg = np.asarray(zg, float)
        self.Y = np.asarray(Y, float)
        assert self.Y.shape == (len(self.xg), len(self.zg))
        self.y = self.Y.ravel()
        self._dx = np.abs(self.xg[:, None] - self.xg[None, :])
        self._dz = np.abs(self.zg[:, None] - self.zg[None, :])
        self.k = 6 if self.acf == "matern" else 4

    def _rho1(self, d, a, nu):
        l = a / scale_of_fluctuation(1.0, self.acf, nu) if self.sof_param else a
        return correlation(d, l, self.acf, nu)

    def gls(self, cp):
        ax, az, s_iv, s_mn = cp[0], cp[1], cp[2], cp[3]
        nux, nuz = (cp[4], cp[5]) if self.acf == "matern" else (None, None)
        if min(ax, az) <= 0 or s_iv < 0 or s_mn < 0 or (nux is not None and min(nux, nuz) <= 0):
            return None, _PENALTY
        Rx = self._rho1(self._dx, ax, nux)
        Rz = self._rho1(self._dz, az, nuz)
        if not (np.all(np.isfinite(Rx)) and np.all(np.isfinite(Rz))):
            return None, _PENALTY
        lx, Qx = np.linalg.eigh(Rx)
        lz, Qz = np.linalg.eigh(Rz)
        D = s_iv ** 2 * np.outer(np.clip(lx, 0, None), np.clip(lz, 0, None)) + s_mn ** 2
        if np.any(D <= 0):
            return None, _PENALTY
        Yt = Qx.T @ self.Y @ Qz
        Ut = np.outer(Qx.sum(axis=0), Qz.sum(axis=0))        # Q_x' 1 1' Q_z
        mu = np.sum(Ut * Yt / D) / np.sum(Ut ** 2 / D)
        Rt = Yt - mu * Ut
        n = self.Y.size
        nll = float(0.5 * np.sum(np.log(D)) + 0.5 * np.sum(Rt ** 2 / D) + 0.5 * n * np.log(2 * np.pi))
        return np.array([mu]), nll

    def concentrated(self, cp):
        return self.gls(cp)[1]


def fit_kronecker_mle(xg, zg, Y, starts, acf="matern", n_restarts=2, sof_param=True):
    """MLE for :class:`KroneckerNoiseNLL` (complete grid, constant mean)."""
    f = KroneckerNoiseNLL(xg, zg, Y, acf, sof_param)
    best_t, best_f = None, np.inf
    for s in starts:
        t = np.asarray(s, float)
        for _ in range(n_restarts):
            t, fv = fminsearch(f.concentrated, t)
        if fv < best_f:
            best_t, best_f = t, fv
    beta, nll = f.gls(best_t)
    n = f.Y.size
    kpar = best_t.size + 1
    return {"theta": best_t, "mu": float(beta[0]), "loglik": -nll, "n": n,
            "bic": np.log(n) * kpar + 2 * nll, "n_params": kpar, "fun": f}

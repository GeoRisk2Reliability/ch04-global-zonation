"""Improved global zonation method (Chapter 4).

Python translation of the MATLAB code of Qi and Liu (Engineering Geology):
``ModelSel2.m`` (choice of the trend of each zone by MLE and BIC),
``homoVarTest2.m`` (Bartlett's test), and ``Mainzonation2dCAC_rev.m`` /
``Mainzonation2dCACN60_rev2.m`` (global zonation with vertical boundaries).

The data are a two-dimensional cross-section: projection distance ``x``,
elevation ``z`` and a lognormal property ``y``.  Points with the same ``x``
belong to the same borehole.  A zone boundary is a vertical line half way
between two neighbouring boreholes.

Main functions
--------------
* :func:`fit_trend_models` - MLE of the seven trend models of Eq. (4.1) and choice by BIC
* :func:`bartlett_equal_variance` - Bartlett's test of equal variance of two zones
* :func:`global_zonation` - the zonation itself (Section 4.1)
* :func:`simulate_zoned_field`, :func:`zonation_replicates`, :func:`boundary_frequencies` -
  uncertainty of the boundaries by a parametric bootstrap (Section 4.3)
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize

from .optimize import fminsearch
from . import mle as _mle
from .mle import neg_log_likelihood, trend_matrix, TREND_MODELS
from .random_field import lags, lognormal_params, _acf_name

#: number of trend coefficients of the models 1-7 (MATLAB k = [3 4 4 5 6 6 7])
N_COEF = {m: len(TREND_MODELS[m].split("+")) for m in range(1, 8)}

#: starting values of (lx, lz) of the rock example (ModelSel2.m, rock version)
ACD_STARTS = ((1, 1), (10, 1), (10, 10), (50, 1), (100, 1), (500, 1), (1000, 1))

_PENALTY = 1e7


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
def _acf(acf):
    a = acf.lower()
    if a in ("none", "independent", "iid"):
        return "none"
    return _acf_name(a)


def nll_independent(theta, y, X):
    """-ln L of independent lognormal data: theta = [sigma, beta...]."""
    sigma = theta[0]
    if not sigma > 0:
        return _PENALTY
    mean = X @ np.asarray(theta[1:], float)
    if np.min(mean) <= 0:
        return _PENALTY
    m_ln, s_ln = lognormal_params(mean, sigma)
    ly = np.log(y)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = float(np.sum(0.5 * ((ly - m_ln) / s_ln) ** 2 + np.log(s_ln)) + 0.5 * len(y) * np.log(2 * np.pi))
    return v if np.isfinite(v) else _PENALTY


class FastNLL:
    """-ln L of a lognormal random field with constant sigma (Eq. 2.3), for
    repeated evaluation: squared lags precomputed, LAPACK Cholesky without checks.

    Gives the same value as :func:`pysitechar.mle.neg_log_likelihood` up to
    rounding (it is used unless ``mle.NLL_FORMULA`` asks for the MATLAB
    arithmetic, as the verification scripts do).
    """

    def __init__(self, x, z, y, X, acf="exponential"):
        from scipy.linalg import lapack
        self._potrf, self._trtrs = lapack.dpotrf, lapack.dtrtrs
        dx, dz = lags(x, z)
        self.dx2, self.dz2 = dx ** 2, dz ** 2
        self.ly = np.log(np.asarray(y, float))
        self.X = X
        self.gauss = _acf_name(acf) == "gaussian"
        self.c = 0.5 * len(y) * np.log(2 * np.pi)

    def __call__(self, t):
        lx, lz, sigma = t[0], t[1], t[2]
        if lx < 0 or lz < 0 or sigma < 0:
            return _PENALTY
        mean = self.X @ t[3:]
        if mean.min() < 0:
            return _PENALTY
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            s2 = np.log1p((sigma / mean) ** 2)
            s = np.sqrt(s2)
            m = np.log(mean) - 0.5 * s2
            h = self.dx2 / (lx * lx) + self.dz2 / (lz * lz)
            R = np.exp(-h) if self.gauss else np.exp(-np.sqrt(h))
        C = R * np.outer(s, s)
        L, info = self._potrf(C, lower=1, clean=0, overwrite_a=1)
        if info != 0:
            return _PENALTY
        r, info = self._trtrs(L, self.ly - m, lower=1)
        d = np.diag(L)
        if info != 0 or not np.all(d > 0):
            return _PENALTY
        return float(0.5 * r @ r + np.log(d).sum() + self.c)


def positive_least_squares(X, y):
    """Least-squares trend coefficients with a positive trend at all data points.

    MATLAB: ``regress`` followed by ``fmincon(@squError, p0, ..., @myfun)``,
    where ``myfun`` keeps min(trend) >= 0 (the trend is the mean of a
    lognormal variable and must be positive).
    """
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    if np.min(X @ b) >= 0:
        return b
    res = minimize(lambda p: np.sum((X @ p - y) ** 2), b, jac=lambda p: 2 * X.T @ (X @ p - y),
                   constraints=[{"type": "ineq", "fun": lambda p: X @ p, "jac": lambda p: X}],
                   method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
    return res.x


class TrendFit:
    """MLE of one trend model in one zone.

    Attributes
    ----------
    model : int
        Trend model 1-7 (Eq. 4.1a-g).
    theta : ndarray
        [lx, lz, sigma, beta...] (or [sigma, beta...] for ``acf='none'``).
    x0 : float
        Origin of x used for the trend coefficients (x - x0).
    nll, bic : float
    """

    def __init__(self, model, theta, nll, n, x0, acf):
        self.model, self.theta, self.nll, self.n, self.x0, self.acf = model, theta, nll, n, x0, acf
        self.k = theta.size
        self.bic = np.log(n) * self.k + 2 * nll

    @property
    def beta(self):
        return self.theta[1:] if self.acf == "none" else self.theta[3:]

    @property
    def sigma(self):
        return self.theta[0] if self.acf == "none" else self.theta[2]

    def trend(self, x, z):
        return trend_matrix(np.asarray(x, float) - self.x0, z, TREND_MODELS[self.model]) @ self.beta

    def __repr__(self):
        return "TrendFit(model=%d, BIC=%.2f, theta=%s)" % (self.model, self.bic, np.round(self.theta, 4))


class TrendSelection:
    """Result of :func:`fit_trend_models`.

    Attributes
    ----------
    fits : dict {model: TrendFit}
    model : int
        Model with the smallest BIC.
    best : TrendFit
    residuals : ndarray
        y minus the trend of the best model (original units).
    sd : float
        Standard deviation of the residuals (MATLAB ``std``).
    """

    def __init__(self, fits, x, z, y):
        self.fits = fits
        self.model = min(fits, key=lambda m: (fits[m].bic, m))
        self.best = fits[self.model]
        self.residuals = np.asarray(y, float) - self.best.trend(x, z)
        self.sd = float(np.std(self.residuals, ddof=1))
        self.n = len(y)

    def bic_table(self):
        return {m: f.bic for m, f in sorted(self.fits.items())}

    def __repr__(self):
        return "TrendSelection(model=%d, n=%d, sd=%.3f, BIC=%s)" % (
            self.model, self.n, self.sd, {m: round(b, 2) for m, b in self.bic_table().items()})


def fit_trend(x, z, y, model, acf="exponential", acd_starts=ACD_STARTS, sigma0=None, extra_starts=(),
              n_rounds=2, x_origin="min", positive_start=True):
    """MLE of one trend model (one zone).

    Parameters
    ----------
    x, z, y : array_like
        Projection distance, elevation and property values of the zone.
    model : int
        Trend model 1-7.
    acf : {'exponential', 'gaussian', 'none'}
        Autocorrelation model; 'none' ignores the spatial correlation.
    acd_starts : sequence of (lx, lz) or (lx, lz, sigma)
        Starting values of the autocorrelation distances (and of sigma).  The
        trend coefficients start at the least-squares fit.
    sigma0 : float, optional
        Starting value of the standard deviation when ``acd_starts`` gives
        only (lx, lz) (default: SD of the least-squares residuals).
    extra_starts : sequence of (theta, x0)
        Further full starting vectors with their x origin (MATLAB ModelSel2.m
        of the SPT example used starts from an earlier analysis).
    n_rounds : int
        fminsearch is restarted from its own result (MATLAB: twice).
    x_origin : 'min' or float or callable
        Origin of x for the trend coefficients: min(x) of the zone (MATLAB
        ModelSel2.m), a number, or a function of x (the simulation study used
        floor(min(x)/100)*100).  The MLE does not depend on it, but the path
        of the Nelder-Mead search does.
    positive_start : bool
        Make the least-squares start positive at all points (ModelSel2.m:
        fmincon); False uses the plain least-squares fit (ModelSel.m).
    """
    x, z, y = (np.asarray(a, float) for a in (x, z, y))
    acf = _acf(acf)
    if x_origin == "min":
        x0 = float(np.min(x))
    elif x_origin == "floor100":                       # simulation study (ModelSel.m)
        x0 = float(np.floor(np.min(x) / 100) * 100)
    elif callable(x_origin):
        x0 = float(x_origin(x))
    else:
        x0 = float(x_origin)
    X = trend_matrix(x - x0, z, TREND_MODELS[model])
    p0 = positive_least_squares(X, y) if positive_start else np.linalg.lstsq(X, y, rcond=None)[0]
    s0 = float(np.std(y - X @ p0, ddof=1)) if sigma0 is None else float(sigma0)
    if acf == "none":
        starts = [(np.r_[s0, p0], x0)]
    else:
        starts = [(np.r_[s[0], s[1], s[2] if len(s) > 2 else s0, p0], x0) for s in acd_starts]
        starts += [(np.asarray(t, float), o) for t, o in extra_starts]
    dx, dz = lags(x, z) if acf != "none" else (None, None)
    best = None
    for theta0, origin in starts:
        Xo = trend_matrix(x - origin, z, TREND_MODELS[model])
        if acf == "none":
            fun = lambda t, Xo=Xo: nll_independent(t, y, Xo)
        elif _mle.NLL_FORMULA == "default":
            fun = FastNLL(x, z, y, Xo, acf)
        else:                                       # MATLAB arithmetic (verification)
            fun = lambda t, Xo=Xo: neg_log_likelihood(t, y, dx, dz, Xo, acf)
        t = theta0
        for _ in range(n_rounds):
            t, f = fminsearch(fun, t)
        if best is None or f < best[1]:            # MATLAB: if fval < minNLL (first wins ties)
            best = (t, f, origin)
    return TrendFit(model, best[0], best[1], len(y), best[2], acf)


def fit_trend_models(x, z, y, models=(1, 2, 3, 4, 5, 6, 7), acf="exponential", acd_starts=ACD_STARTS,
                     sigma0=None, extra_starts=None, n_rounds=2, x_origin="min", positive_start=True):
    """Fit the trend models by MLE and choose the one with the smallest BIC.

    ``extra_starts`` is an optional dict {model: [(theta, x0), ...]}; the
    other arguments are those of :func:`fit_trend`.

    Returns
    -------
    TrendSelection
    """
    extra_starts = extra_starts or {}
    fits = {m: fit_trend(x, z, y, m, acf, acd_starts, sigma0, extra_starts.get(m, ()), n_rounds,
                         x_origin, positive_start)
            for m in models}
    return TrendSelection(fits, x, z, y)


class ConstantMean:
    """'Trend selection' with a constant mean only (simulation case 1, ModelSelConTrend.m)."""

    def __init__(self, x, z, y):
        y = np.asarray(y, float)
        self.model = 0
        self.residuals = y - np.mean(y)
        self.sd = float(np.std(self.residuals, ddof=1))
        self.n = len(y)

    def __repr__(self):
        return "ConstantMean(n=%d, sd=%.3f)" % (self.n, self.sd)


# ---------------------------------------------------------------------------
# Tests and the zonation index
# ---------------------------------------------------------------------------
def bartlett_equal_variance(res_a, res_b, alpha=0.05):
    """Bartlett's test of equal variance (MATLAB vartestn, 'Bartlett').

    Returns (equal, p): ``equal`` is True if the null hypothesis of equal
    variances is not rejected at the level ``alpha``.
    """
    p = stats.bartlett(res_a, res_b)[1]
    return bool(p >= alpha), float(p)


def zonation_index(ss_within, between, n, m):
    """ZI = 1 - W / B, Eq. (4.2a), with W = SS_within / (n - m) and B = between / (m - 1)."""
    if between <= 0:
        return 0.0
    return 1.0 - (ss_within / (n - m)) / (between / (m - 1))


class ZonationRound:
    """One round of the zonation: the index of every candidate boundary."""

    def __init__(self, ends, x_boundary, ss, between, zi, eligible, n_points):
        self.ends = np.asarray(ends)              # candidate: last borehole of the left part (1-based)
        self.x = np.asarray(x_boundary)           # position of the candidate boundary
        self.ss, self.between, self.zi = (np.asarray(a, float) for a in (ss, between, zi))
        self.eligible = np.asarray(eligible, bool)
        self.n_points = np.asarray(n_points)      # points in the two new zones
        ok = self.eligible & (self.zi > 0)
        self.best = int(np.argmax(np.where(ok, self.zi, -np.inf))) if ok.any() else None

    @property
    def zi_max(self):
        return float(self.zi[self.best]) if self.best is not None else 0.0


class ZonationResult:
    """Result of :func:`global_zonation`.

    Attributes
    ----------
    ends : list of int
        Last borehole (1-based, boreholes ordered by x) of each zone.
    x_boundaries : ndarray
        x of the boundaries (half way between boreholes).
    zone : ndarray of int
        Zone of each data point, 1, 2, ... from left to right.
    selections : list of TrendSelection
        Trend model, residuals and SD of each zone (left to right).
    zi : list of float
        Maximum zonation index of each accepted round.
    rounds : list of ZonationRound
        All rounds, including the last one that did not increase ZI.
    """

    def __init__(self, ends, xb, zone, selections, zi, rounds, all_data):
        self.ends, self.x_boundaries, self.zone = ends, xb, zone
        self.selections, self.zi, self.rounds, self.all_data = selections, zi, rounds, all_data

    @property
    def n_zones(self):
        return len(self.ends)

    def summary(self):
        lines = ["All data: trend model %d, SD of residuals %.3f" % (self.all_data.model, self.all_data.sd),
                 "Zones: %d, max ZI per round: %s" % (self.n_zones, ", ".join("%.4f" % v for v in self.zi))]
        start = 1
        for k, (e, s) in enumerate(zip(self.ends, self.selections)):
            lines.append("zone %d: boreholes %d-%d, %d points, trend model %d, SD %.3f"
                         % (k + 1, start, e, s.n, s.model, s.sd))
            start = e + 1
        return "\n".join(lines)

    __repr__ = summary


def _select_subset(args):
    idx, x, z, y, kw = args
    kw = dict(kw)
    i = list(idx)
    if kw.pop("trend", "mle") == "mean":
        return idx, ConstantMean(x[i], z[i], y[i])
    return idx, fit_trend_models(x[i], z[i], y[i], **kw)


def _same(sel_a, res_a, sel_b, res_b, alpha):
    """True if two neighbouring zones have the same trend model and equal variance."""
    return sel_a.model == sel_b.model and bartlett_equal_variance(res_a, res_b, alpha)[0]


def global_zonation(x, z, y, min_points=12, max_zones=4, candidate_ends=None, alpha=0.05, n_jobs=1,
                    neighbour_residuals="current", cache=None, verbose=False, **select_kw):
    """Improved global zonation with vertical boundaries (Section 4.1).

    Parameters
    ----------
    x, z, y : array_like
        Projection distance, elevation and property of all data points.
    min_points : int
        Minimum number of data points in a zone (12 for the UCS data and 50
        for the SPT data in the book).
    max_zones : int
        Maximum number of zones (MATLAB: Nzon = 3 rounds, i.e. 4 zones).
    candidate_ends : sequence of int, optional
        Boreholes (1-based) that may end a zone in a new split (MATLAB
        FirEndBH:LasEndBH).  Default: all boreholes except the last.
    alpha : float
        Significance level of Bartlett's test.
    n_jobs : int
        Number of processes for the trend fits.
    neighbour_residuals : {'current', 'initial'}
        Residuals of the neighbouring zones used in Bartlett's test from the
        second round on.  'current' uses the zone's own residuals; 'initial'
        repeats the MATLAB code, which used the residuals about the trend of
        all the data (linear indexing of a matrix).
    cache : dict, optional
        Trend selections already computed, keyed by the tuple of point indices
        (shared between runs, e.g. in the bootstrap).
    **select_kw
        Passed to :func:`fit_trend_models` (acf, acd_starts, sigma0,
        extra_starts, ...).  ``trend='mean'`` uses a constant mean in every
        zone instead (no MLE; Gill's original method, simulation case 1).

    Returns
    -------
    ZonationResult
    """
    x, z, y = (np.asarray(a, float) for a in (x, z, y))
    n = len(y)
    order = np.argsort(x, kind="stable")
    if np.any(order != np.arange(n)):
        raise ValueError("sort the data by x first (stable sort), as in the MATLAB code")
    xx = np.unique(x)
    nbh = len(xx)
    loc = np.searchsorted(xx, x) + 1                       # borehole number of each point (1-based)
    if candidate_ends is None:
        candidate_ends = range(1, nbh)
    candidate_ends = list(candidate_ends)
    cache = {} if cache is None else cache

    def pts(b1, b2):
        return tuple(np.flatnonzero((loc >= b1) & (loc <= b2)))

    def ensure(subsets):
        todo = [s for s in dict.fromkeys(subsets) if s not in cache]
        if not todo:
            return
        args = [(s, x, z, y, select_kw) for s in todo]
        if n_jobs > 1 and len(todo) > 1:
            from multiprocessing import Pool
            with Pool(min(n_jobs, len(todo))) as pool:
                for s, sel in pool.imap_unordered(_select_subset, args):
                    cache[s] = sel
        else:
            for a in args:
                s, sel = _select_subset(a)
                cache[s] = sel

    all_idx = tuple(range(n))
    ensure([all_idx])
    sel_all = cache[all_idx]
    grand = y - sel_all.residuals                          # trend of all the data ("grand mean")
    ends = [nbh]
    sels = [sel_all]
    res = sel_all.residuals.copy()                          # current residuals of every point
    ss_zone = [float(np.sum(sel_all.residuals ** 2))]
    zi_hist, rounds = [], []
    zi_prev = 0.0

    while len(ends) < max_zones:
        m = len(ends) + 1
        # candidate splits and the subsets they need
        cands = []
        for i in candidate_ends:
            if i in ends:
                continue
            g = next(k for k, e in enumerate(ends) if i < e)
            start = ends[g - 1] + 1 if g > 0 else 1
            p1, p2 = pts(start, i), pts(i + 1, ends[g])
            cands.append((i, g, p1, p2))
        ensure([s for c in cands if len(c[2]) >= min_points and len(c[3]) >= min_points
                for s in (c[2], c[3])])
        ss_tot = float(np.sum(ss_zone))
        out = {"ends": [], "x": [], "ss": [], "b": [], "zi": [], "ok": [], "np": []}
        for i, g, p1, p2 in cands:
            out["ends"].append(i)
            out["x"].append(0.5 * (xx[i - 1] + xx[i]))
            out["np"].append((len(p1), len(p2)))
            if len(p1) < min_points or len(p2) < min_points:
                out["ss"].append(ss_tot), out["b"].append(0.0), out["zi"].append(0.0), out["ok"].append(False)
                continue
            s1, s2 = cache[p1], cache[p2]
            ok = not _same(s1, s1.residuals, s2, s2.residuals, alpha)
            if ok and g > 0:
                prev = list(pts(ends[g - 2] + 1 if g > 1 else 1, ends[g - 1]))
                r_prev = sel_all.residuals[prev] if neighbour_residuals == "initial" else res[prev]
                ok = not _same(sels[g - 1], r_prev, s1, s1.residuals, alpha)
            if ok and g < len(ends) - 1:
                nxt = list(pts(ends[g] + 1, ends[g + 1]))
                r_next = sel_all.residuals[nxt] if neighbour_residuals == "initial" else res[nxt]
                ok = not _same(s2, s2.residuals, sels[g + 1], r_next, alpha)
            if not ok:
                out["ss"].append(ss_tot), out["b"].append(0.0), out["zi"].append(0.0), out["ok"].append(False)
                continue
            ss = ss_tot - ss_zone[g] + np.sum(s1.residuals ** 2) + np.sum(s2.residuals ** 2)
            r = res.copy()
            r[list(p1)] = s1.residuals
            r[list(p2)] = s2.residuals
            between = float(np.sum((grand - (y - r)) ** 2))
            out["ss"].append(ss), out["b"].append(between / (m - 1))
            out["zi"].append(zonation_index(ss, between, n, m)), out["ok"].append(True)
        rnd = ZonationRound(out["ends"], out["x"], out["ss"], out["b"], out["zi"], out["ok"], out["np"])
        rounds.append(rnd)
        if verbose:
            print("round %d: max ZI = %.5f at end borehole %s" % (
                m - 1, rnd.zi_max, rnd.ends[rnd.best] if rnd.best is not None else "-"))
        if rnd.best is None or rnd.zi_max <= zi_prev:
            break
        i = int(rnd.ends[rnd.best])
        _, g, p1, p2 = next(c for c in cands if c[0] == i)
        s1, s2 = cache[p1], cache[p2]
        res[list(p1)] = s1.residuals
        res[list(p2)] = s2.residuals
        ends.insert(g, i)
        sels[g:g + 1] = [s1, s2]
        ss_zone[g:g + 1] = [float(np.sum(s1.residuals ** 2)), float(np.sum(s2.residuals ** 2))]
        zi_hist.append(rnd.zi_max)
        zi_prev = rnd.zi_max

    zone = np.searchsorted(np.asarray(ends), loc) + 1
    xb = np.array([0.5 * (xx[e - 1] + xx[e]) for e in ends[:-1]])
    return ZonationResult(ends, xb, zone, sels, zi_hist, rounds, sel_all)


# ---------------------------------------------------------------------------
# Uncertainty of the boundaries
# ---------------------------------------------------------------------------
def simulate_zoned_field(result, x, z, n, seed=0):
    """Simulate data sets from a fitted zonation (parametric bootstrap).

    Each zone is an independent lognormal random field with the trend,
    standard deviation and autocorrelation distances estimated for it
    (the best trend model of the zone); the values are simulated at the
    original data points.

    Returns
    -------
    ndarray (n, number of points)
    """
    from .random_field import correlation
    x, z = np.asarray(x, float), np.asarray(z, float)
    rng = np.random.default_rng(seed)
    Y = np.empty((n, len(x)))
    for k, sel in enumerate(result.selections):
        m = result.zone == k + 1
        f = sel.best
        lx, lz, sigma = f.theta[:3]
        T = f.trend(x[m], z[m])
        m_ln, s_ln = lognormal_params(T, sigma)
        dx, dz = lags(x[m], z[m])
        R = correlation(dx, dz, lx, lz, f.acf)
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4):      # lx -> infinity makes R singular
            try:
                L = np.linalg.cholesky(R + jitter * np.eye(m.sum()))
                break
            except np.linalg.LinAlgError:
                continue
        Y[:, m] = np.exp(m_ln + s_ln * (L @ rng.standard_normal((m.sum(), n))).T)
    return Y


def _zonation_job(args):
    k, x, z, y, kw = args
    return k, global_zonation(x, z, y, **kw)


def zonation_replicates(x, z, Y=None, subsets=None, y=None, n_jobs=1, **zon_kw):
    """Run :func:`global_zonation` on many data sets, in parallel.

    Either ``Y`` (one row of values per data set, same points) or
    ``subsets`` (point indices of each data set, values ``y``) is given.
    Returns the list of ZonationResult in the order of the data sets.
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    if Y is not None:
        args = [(k, x, z, Y[k], zon_kw) for k in range(len(Y))]
    else:
        y = np.asarray(y, float)
        args = [(k, x[s], z[s], y[s], zon_kw) for k, s in enumerate(subsets)]
    out = [None] * len(args)
    if n_jobs > 1:
        from multiprocessing import Pool
        with Pool(n_jobs) as pool:
            for k, r in pool.imap_unordered(_zonation_job, args):
                out[k] = r
    else:
        for a in args:
            k, r = _zonation_job(a)
            out[k] = r
    return out


def random_subsets(n_points, n, fraction=0.9, seed=0):
    """Random subsets of the points (sampling without replacement), as the
    90% subsets used in the paper to check the stability of the boundary."""
    rng = np.random.default_rng(seed)
    m = int(round(fraction * n_points))
    return [np.sort(rng.choice(n_points, m, replace=False)) for _ in range(n)]


def boundary_frequencies(results, x_boreholes):
    """Frequency of each boundary position (between boreholes k and k+1 of
    the original data, 1-based) over replicate zonations, and of the number of zones.

    The boundary of a replicate is mapped to the gap of the original boreholes
    that contains its x position.
    """
    xx = np.unique(np.asarray(x_boreholes, float))
    mids = 0.5 * (xx[:-1] + xx[1:])
    gaps, nzones = {}, {}
    for r in results:
        nzones[r.n_zones] = nzones.get(r.n_zones, 0) + 1
        for xb in r.x_boundaries:
            g = int(np.searchsorted(xx, xb))          # boundary between boreholes g and g+1
            gaps[g] = gaps.get(g, 0) + 1
    return dict(sorted(gaps.items())), dict(sorted(nzones.items())), mids

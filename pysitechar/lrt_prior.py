"""Prior distribution of random field parameters from the likelihood ratio test
(Chapter 3; Qi, Geo-Risk 2023).

Python translation of the MATLAB code in 'Bayesian Statistical uncertainty':
Main2SplineInterpolation.m (marginal PDFs), main3contourLL2.m (copula rho),
main4RFPsimV2.m (sampling), BayUpd2D.m and BayUpd2DLRTPrior.m (MCMC).

Marginal PDF of a parameter theta from its profile log-likelihood PLL(theta)
(Section 3.4):  t = S(theta) = 2 (ln L_max - PLL(theta)) is approximately
chi-square(1), hence  f(theta) = chi2pdf(t, 1) |S'(theta)|,  with PLL
interpolated by a cubic spline.  Where one value of t corresponds to one
value of theta only (beyond the level of the profile at the lower end of the
grid) f is doubled; f is then normalised on the grid.

Joint prior:  f(theta) = prod f_i(theta_i) * c(F_1(theta_1), ..., F_4(theta_4); R),
c = Gaussian copula density with correlation matrix R.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import chi2, norm


# ---------------------------------------------------------------------------
# Marginal PDFs
# ---------------------------------------------------------------------------

class Marginal:
    """Tabulated marginal PDF / CDF on a regular grid ``z`` (step dz)."""

    def __init__(self, z, pdf, name=""):
        self.z = np.asarray(z, float)
        self.pdf = np.asarray(pdf, float)
        self.dz = self.z[1] - self.z[0]
        self.cdf = np.cumsum(self.pdf * self.dz)                 # MATLAB cumsum(zPDF*dz)
        self.name = name
        with np.errstate(divide="ignore"):
            self.logpdf_tab = np.log(self.pdf)

    @property
    def mean(self):
        return float(np.sum(self.z * self.dz * self.pdf))

    @property
    def var(self):
        return float(np.sum(self.z ** 2 * self.dz * self.pdf) - self.mean ** 2)

    def cdf_at(self, v):
        """F(v) by linear interpolation (NaN outside the grid, as MATLAB interp1)."""
        zu, i = np.unique(self.z, return_index=True)
        return np.interp(v, zu, self.cdf[i], left=np.nan, right=np.nan)

    def logpdf_at(self, v):
        return np.interp(v, self.z, self.logpdf_tab, left=np.nan, right=np.nan)

    def ppf(self, u):
        """Inverse CDF (MATLAB interp1(CDF, z, u) on the unique CDF values)."""
        cu, i = np.unique(self.cdf, return_index=True)
        return np.interp(u, cu, self.z[i], left=np.nan, right=np.nan)


def marginal_from_profile(grid, pll, mpv, max_loglik, dz, upper=None, name=""):
    """Marginal PDF from a 1D profile log-likelihood (MATLAB Main2SplineInterpolation.m).

    Parameters
    ----------
    grid, pll : profile (values of the parameter, profile log-likelihood)
    mpv, max_loglik : MLE of the parameter and the maximum log-likelihood
        (inserted into the profile if not on the grid)
    dz : step of the PDF grid (MATLAB 0.15 for lx and lz, 0.14 for sigma, mu)
    upper : grid values >= upper are dropped (MATLAB XBD = 80, 50, 30, 150)
    """
    x = np.asarray(grid, float)
    y = np.asarray(pll, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if upper is not None:
        keep = x < upper
        x, y = x[keep], y[keep]
    if not np.any(np.abs(x - mpv) < 1e-4):
        loc = np.where(x < mpv)[0]
        if len(loc):
            k = loc[-1] + 1
            x = np.insert(x, k, mpv)
            y = np.insert(y, k, max_loglik)
    order = np.argsort(x)
    x, y = x[order], y[order]
    pp = CubicSpline(x, y)                                     # MATLAB spline (not-a-knot)
    z = np.arange(x.min(), x.max() + 1e-9, dz)
    lrts = 2 * (max_loglik - pp(z))
    lrts = np.where(lrts < 0, 0.0, lrts)
    der = pp(z, 1)
    pdf = chi2.pdf(lrts, 1) * np.abs(der)
    if lrts[0] < 10:                                           # one-branch part: double
        pdf = np.where(lrts > lrts[0], 2 * pdf, pdf)
    pdf = pdf / np.sum(dz * pdf)
    return Marginal(z, pdf, name)


# ---------------------------------------------------------------------------
# Gaussian copula
# ---------------------------------------------------------------------------

def rho_matrix(r):
    """4x4 correlation matrix from [r12, r13, r14, r23, r24, r34] (MATLAB rhoMat)."""
    r = list(r)
    return np.array([[1, r[0], r[1], r[2]],
                     [r[0], 1, r[3], r[4]],
                     [r[1], r[3], 1, r[5]],
                     [r[2], r[4], r[5], 1.0]])


def gaussian_copula_logpdf(u, R):
    """ln c(u; R) of the Gaussian copula (MATLAB copulapdf('Gaussian', ...))."""
    u = np.atleast_2d(u)
    q = norm.ppf(u)
    Ri = np.linalg.inv(R)
    sign, logdet = np.linalg.slogdet(R)
    quad = np.einsum("ij,jk,ik->i", q, Ri - np.eye(len(R)), q)
    return -0.5 * logdet - 0.5 * quad


class LRTPrior:
    """Joint prior: marginals + Gaussian copula."""

    def __init__(self, marginals, R):
        self.marginals = list(marginals)
        self.R = np.asarray(R, float)
        if np.any(np.linalg.eigvalsh(self.R) <= 0):
            raise ValueError("correlation matrix is not positive definite")

    def logpdf(self, theta):
        u = np.array([m.cdf_at(t) for m, t in zip(self.marginals, theta)])
        lm = np.array([m.logpdf_at(t) for m, t in zip(self.marginals, theta)])
        if np.any(np.isnan(u)) or np.any(~np.isfinite(lm)) or np.any(u <= 0) or np.any(u >= 1):
            return -np.inf
        return float(gaussian_copula_logpdf(u, self.R)[0] + lm.sum())

    def sample(self, n, rng):
        """Samples: Gaussian-copula uniforms mapped by the inverse marginal CDFs
        (MATLAB copularnd + interp1, main4RFPsimV2.m)."""
        L = np.linalg.cholesky(self.R)
        u = norm.cdf(rng.standard_normal((n, len(self.R))) @ L.T)
        return np.column_stack([m.ppf(u[:, i]) for i, m in enumerate(self.marginals)]), u


def copula_rho_fit(u_boundaries, levels, rhos=np.round(np.arange(-0.99, 0.991, 0.01), 2), du=0.01):
    """Correlation of a bivariate Gaussian copula from LRT confidence regions
    (MATLAB main3contourLL2.m, Section 3.4 step 2).

    ``u_boundaries``: for each level (e.g. 0.25, 0.5, 0.75), the boundary of the
    LRT region transformed to (U1, U2) by the marginal CDFs (closed polygon).
    For each trial rho, the copula density is integrated over each region on
    a du grid; the rho minimising the RMSE of (integral - level) is returned.
    """
    from matplotlib.path import Path
    g = np.arange(du / 2, 1, du)
    U1, U2 = np.meshgrid(g, g)
    pts = np.column_stack([U1.ravel(), U2.ravel()])
    ints = np.zeros((len(rhos), len(levels)))
    q = norm.ppf(pts)
    for j, poly in enumerate(u_boundaries):
        inside = Path(poly).contains_points(pts)
        qi = q[inside]
        for i, r in enumerate(rhos):
            R = np.array([[1, r], [r, 1.0]])
            ints[i, j] = np.exp(gaussian_copula_logpdf(norm.cdf(qi), R)).sum() * du * du
    rmse = np.sqrt(np.mean((ints - np.asarray(levels)) ** 2, axis=1))
    return rhos[int(np.argmin(rmse))], rhos, ints, rmse


# ---------------------------------------------------------------------------
# MCMC
# ---------------------------------------------------------------------------

def metropolis(logpost, theta0, prop_cov, n, burn, rng, bounds=None):
    """Random-walk Metropolis-Hastings (MATLAB BayUpd2D.m / BayUpd2DLRTPrior.m).

    Proposal N(theta_current, prop_cov); ``bounds`` = (lower, upper) of a
    uniform prior (a candidate outside is rejected).  The first ``burn``
    samples are discarded.  Returns chain (n x k), log-posterior, acceptance rate.
    """
    theta = np.asarray(theta0, float)
    q0 = logpost(theta)
    L = np.linalg.cholesky(prop_cov)
    k = len(theta)
    chain = np.empty((n, k))
    lp = np.empty(n)
    acc = 0
    z = rng.standard_normal((n + burn, k)) @ L.T
    uu = rng.random(n + burn)
    for i in range(n + burn):
        cand = theta + z[i]
        ok = True
        if bounds is not None:
            ok = np.all(cand > bounds[0]) and np.all(cand < bounds[1])
        if ok:
            q1 = logpost(cand)
            if np.isfinite(q1) and np.exp(min(0.0, q1 - q0)) > uu[i]:
                theta, q0 = cand, q1
                acc += 1
        if i >= burn:
            chain[i - burn] = theta
            lp[i - burn] = q0
    return chain, lp, acc / (n + burn)


def region_2d(samples_or_mean, cov=None, i=0, j=1, log=(True, True), level=0.95, n=400):
    """Boundary of a 2D Gaussian (marginal) confidence region in ln scale where
    ``log`` is True, back-transformed.  Either samples (MCMC chain: mean and
    covariance of [ln lx, ln lz, ln sigma, mu]) or a mean vector + covariance."""
    if cov is None:
        S = np.asarray(samples_or_mean, float)
        T = np.column_stack([np.log(S[:, :3]), S[:, 3]])
        mu = T.mean(0)
        C = np.cov(T.T)
    else:
        mu, C = np.asarray(samples_or_mean, float), np.asarray(cov, float)
    Cij = C[np.ix_([i, j], [i, j])]
    a = np.linspace(0, 2 * np.pi, n)
    e = np.linalg.cholesky(Cij) @ np.vstack([np.cos(a), np.sin(a)]) * np.sqrt(chi2.ppf(level, 2))
    e = e + mu[[i, j]][:, None]
    return (np.exp(e[0]) if log[0] else e[0]), (np.exp(e[1]) if log[1] else e[1])

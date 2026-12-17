"""Evidence of a random field model for Bayesian model class selection (Section 4.3).

The evidence (marginal likelihood) of a model M is

    p(D | M) = integral of L(theta) p(theta | M) d theta,

with a uniform prior p(theta | M) on a box: lx in [0, w1], lz in [0, w2],
sigma in [0, w3] and each trend coefficient within +-w/2 of its MLE.

Two estimators are provided:

* :func:`laplace_log_evidence` - Laplace (Gaussian) approximation at the MLE;
* :func:`mcmc_log_evidence` - the estimator of the MATLAB code Evidence.m:
  posterior samples by a random-walk Metropolis algorithm, a density estimate
  of the posterior (kernel densities of the marginals joined by a Gaussian
  copula), and ln p(D) = mean[ln L(theta_i) - ln q(theta_i)] + ln prior,
  where q is the estimated posterior density (Gelfand and Dey 1994; Cao and
  Wang 2014).

Both depend on the prior widths; the comparison of two autocorrelation
models with the same prior box is meaningful, an absolute value is not.
"""
import numpy as np
from scipy import stats


def _box(theta, widths):
    theta, widths = np.asarray(theta, float), np.asarray(widths, float)
    lo = np.r_[np.zeros(3), theta[3:] - widths[3:] / 2]
    hi = np.r_[widths[:3], theta[3:] + widths[3:] / 2]
    return lo, hi


def laplace_log_evidence(nll, theta, widths, d=1e-3):
    """Laplace approximation of ln p(D | M).

    ``nll`` is the negative log-likelihood function, ``theta`` its minimiser.
    The Hessian is computed by central differences with relative steps ``d``.
    """
    p = np.asarray(theta, float)
    k = p.size
    h = d * np.maximum(np.abs(p), 1e-8)
    H = np.zeros((k, k))
    f0 = nll(p)
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            if i == j:
                H[i, i] = (nll(p + ei) + nll(p - ei) - 2 * f0) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (nll(p + ei + ej) - nll(p + ei - ej) - nll(p - ei + ej)
                                     + nll(p - ei - ej)) / (4 * h[i] * h[j])
    sign, logdet = np.linalg.slogdet(H)
    if sign <= 0:
        return np.nan
    return -np.sum(np.log(widths)) - f0 + 0.5 * k * np.log(2 * np.pi) - 0.5 * logdet


def metropolis(nll, theta0, widths, n, scale, burn=2000, seed=0):
    """Random-walk Metropolis samples of the posterior (uniform prior box).

    Proposal: normal with covariance scale * diag(widths^2 / 12), as Evidence.m.
    Returns (chain, acceptance rate, ln L of every sample).
    """
    rng = np.random.default_rng(seed)
    lo, hi = _box(theta0, widths)
    sd = np.sqrt(scale * np.asarray(widths, float) ** 2 / 12)
    # start inside the box (an autocorrelation distance whose likelihood keeps
    # rising to infinity has an MLE outside any finite prior range)
    th = np.clip(np.asarray(theta0, float), lo + 1e-6 * (hi - lo), hi - 1e-3 * (hi - lo))
    ll = -nll(th)
    k = th.size
    chain = np.empty((n, k))
    lls = np.empty(n)
    acc = 0
    for i in range(burn + n):
        cand = th + sd * rng.standard_normal(k)
        if np.all(cand >= lo) and np.all(cand <= hi):
            llc = -nll(cand)
            if np.log(rng.random()) < llc - ll:
                th, ll = cand, llc
                acc += 1
        if i >= burn:
            chain[i - burn] = th
            lls[i - burn] = ll
    return chain, acc / (burn + n), lls


def _kde_pdf_cdf(x, ngrid=4096):
    """Normal-kernel density and distribution function of the sample x at
    the points x (MATLAB ksdensity defaults: bandwidth from the median
    absolute deviation), evaluated on a fine grid and interpolated."""
    n = x.size
    sig = np.median(np.abs(x - np.median(x))) / 0.6745
    if sig <= 0:
        sig = np.std(x)
    bw = sig * (4 / (3 * n)) ** 0.2
    g = np.linspace(x.min() - 4 * bw, x.max() + 4 * bw, ngrid)
    dg = g[1] - g[0]
    counts = np.histogram(x, bins=ngrid, range=(g[0] - dg / 2, g[-1] + dg / 2))[0] / n
    m = int(np.ceil(6 * bw / dg))
    off = np.arange(-m, m + 1) * dg
    # sum_j c_j K(g_k - g_j) for |k - j| <= m, as a convolution
    pdf = np.convolve(counts, stats.norm.pdf(off, scale=bw))[m:m + ngrid]
    cdf = np.convolve(counts, stats.norm.cdf(off, scale=bw))[m:m + ngrid]
    cum = np.cumsum(counts)
    k = np.arange(ngrid) - m - 1                     # points further than m cells to the left count fully
    cdf[k >= 0] += cum[k[k >= 0]]
    return np.interp(x, g, pdf), np.clip(np.interp(x, g, cdf), 1e-12, 1 - 1e-12)


def copula_posterior_logpdf(chain):
    """ln of the posterior density estimate at the samples: kernel marginals
    joined by a Gaussian copula (MATLAB ksdensity + copulafit + copulapdf)."""
    n, k = chain.shape
    logpdf = np.zeros(n)
    U = np.empty((n, k))
    for j in range(k):
        p, c = _kde_pdf_cdf(chain[:, j])
        logpdf += np.log(p)
        U[:, j] = c
    Z = stats.norm.ppf(U)
    R = np.corrcoef(Z, rowvar=False)
    Rinv = np.linalg.inv(R)
    logc = -0.5 * np.linalg.slogdet(R)[1] - 0.5 * np.einsum("ij,jk,ik->i", Z, Rinv - np.eye(k), Z)
    return logpdf + logc


def mcmc_log_evidence(nll, theta, widths, n=100000, scale=1e-3, burn=2000, seed=0):
    """MCMC estimate of ln p(D | M) (MATLAB Evidence.m, 'LogEvi4B').

    Returns (ln evidence, acceptance rate, chain).
    """
    chain, acc, lls = metropolis(nll, theta, widths, n, scale, burn, seed)
    logq = copula_posterior_logpdf(chain)
    return float(np.mean(lls - logq) - np.sum(np.log(widths))), acc, chain

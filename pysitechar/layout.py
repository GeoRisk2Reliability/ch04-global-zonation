"""Borehole layout design by simulation (Sections 2.1 and 2.2).

Python translation of mainEstiUseSingRealA1.m (full-data part) and of the
RMSRE post-processing in RMSRE_Result.xlsx.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .mle import fit_mle
from .random_field import simulate_lognormal_field, borehole_layout

# Borehole x-coordinates (m) of the schemes in Figure 2.5 / Table 2.3
# (8 boreholes, 6 points each at z = 1, 3, ..., 11 m).
SCHEMES = {
    "A": [0, 3, 6, 9, 174, 177, 180, 183],          # 2 clusters, spacing 3 m
    "B": [0, 5, 10, 15, 170, 175, 180, 185],        # 2 clusters, spacing 5 m
    "C": [0, 10, 20, 30, 160, 170, 180, 190],       # 2 clusters, spacing 10 m
    "D": [0, 3, 60, 63, 120, 123, 180, 183],        # 4 clusters, spacing 3 m
    "E": [0, 5, 60, 65, 120, 125, 180, 185],        # 4 clusters, spacing 5 m
    "F": [0, 10, 60, 70, 120, 130, 180, 190],       # 4 clusters, spacing 10 m
    "G": [0, 3, 60, 70, 120, 123, 180, 190],        # 4 clusters, spacing 3 m and 10 m
    "H": [0, 25, 50, 75, 100, 125, 150, 175],       # equally spaced, 25 m
}
SCHEME_DEPTHS = [1, 3, 5, 7, 9, 11]


def rmsre(estimates, true):
    """Root mean squared relative error, Eq. (2.7)."""
    e = np.asarray(estimates, float)
    return float(np.sqrt(np.mean(((e - true) / true) ** 2)))


def _fit_row(args):
    x, z, y, acf, fit_acf = args
    r = fit_mle(x, z, y, acf=fit_acf)
    return np.r_[r.theta, r.std_log, r.nll]


def fit_realisations(x, z, realisations, acf="exponential", n_jobs=1):
    """Fit every realisation (rows of ``realisations``) by MLE.

    Returns an array with columns lx, lz, sigma, mu, the four standard
    deviations of [ln lx, ln lz, ln sigma, mu] and -ln L.
    """
    jobs = [(x, z, y, None, acf) for y in realisations]
    if n_jobs == 1:
        out = [_fit_row(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            out = list(ex.map(_fit_row, jobs, chunksize=5))
    return np.array(out)


class LayoutStudy:
    """Result of :func:`layout_study`."""

    def __init__(self, cases):
        self.cases = cases          # list of dicts

    def rmsre_table(self):
        lines = ["%8s %8s %8s %8s %8s %8s %8s %9s" % ("true lx", "layout", "lx", "lz", "sigma",
                                                      "mu", "average", "invalid"),]
        for c in self.cases:
            r = c["rmsre"]
            lines.append("%8.3g %8s %8.2f %8.2f %8.2f %8.3f %8.2f %8.0f%%" % (
                c["lx"], c["layout"], r["lx"], r["lz"], r["sigma"], r["mu"], r["average"],
                100 * c["invalid_lx"]))
        return "\n".join(lines)

    def __repr__(self):
        return self.rmsre_table()


def layout_study(layouts, mu=50.0, sigma=10.0, lx=10.0, lz=2.0, depths=SCHEME_DEPTHS,
                 acf="exponential", fit_acf=None, n_realisations=500, seed=None,
                 n_jobs=1):
    """Test borehole layouts by simulation (Section 2.1.1).

    Parameters
    ----------
    layouts : dict
        {name: list of borehole x-coordinates}.  Use ``SCHEMES`` for the
        layouts of Figure 2.5.
    mu, sigma, lz : float
        True mean, standard deviation and vertical ACD.
    lx : float or list of float
        True horizontal ACD(s).
    depths : list of float
        Depths of the data points in every borehole.
    acf : str
        ACF used to simulate the data.
    fit_acf : str, optional
        ACF assumed by the estimator (default: same as ``acf``); use a
        different one to study the effect of a wrong model (Section 2.1.3).
    n_realisations : int
    seed : int, optional
    n_jobs : int

    Returns
    -------
    LayoutStudy
    """
    fit_acf = fit_acf or acf
    rng = np.random.default_rng(seed)
    cases = []
    for lx_true in np.atleast_1d(lx):
        for name, xb in layouts.items():
            x, z = borehole_layout(xb, depths)
            sims = simulate_lognormal_field(x, z, mu, sigma, lx_true, lz, acf,
                                            n_realisations, seed=rng).T
            est = fit_realisations(x, z, sims, fit_acf, n_jobs)
            cases.append(summarise(est, name, lx_true, lz, sigma, mu))
    return LayoutStudy(cases)


def summarise(est, name, lx, lz, sigma, mu):
    """RMSRE of each parameter and the share of invalid lx from fitted rows."""
    r = {"lx": rmsre(est[:, 0], lx), "lz": rmsre(est[:, 1], lz),
         "sigma": rmsre(est[:, 2], sigma), "mu": rmsre(est[:, 3], mu)}
    r["average"] = np.mean([r["lx"], r["lz"], r["sigma"], r["mu"]])
    sd = est[:, 4]
    invalid = ~np.isfinite(sd) | (sd > 10)
    return {"layout": name, "lx": lx, "rmsre": r, "invalid_lx": float(invalid.mean()),
            "estimates": est}

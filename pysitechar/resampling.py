"""Resampling method for autocorrelation distances (Section 2.3).

Python translation of mainEstiUseSingRealA1.m (resampling part),
IndConLev.m and IndConLevAllRFP.m.
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .mle import fit_mle
from .random_field import simulate_lognormal_field

PARAMS = ("lx", "lz", "sigma")
DEFAULT_NCL = np.r_[np.round(np.arange(0.65, 0.995, 0.01), 2), 0.995]   # IndConLev.m


def quantile_matlab(x, p):
    """Quantiles computed exactly as MATLAB ``quantile`` (Statistics Toolbox).

    MATLAB places the sorted values at probabilities (i - 0.5)/n and
    interpolates linearly; values beyond the first/last point take the
    minimum/maximum.  (numpy's default method gives slightly different values.)
    """
    x = np.sort(np.asarray(x, float))
    n = x.size
    p = np.atleast_1d(np.asarray(p, float))
    if n == 0:
        return np.full(p.shape, np.nan)
    pos = n * p + 0.5            # 1-based position in the sorted sample
    out = np.interp(pos, np.arange(1, n + 1), x)
    return out


def _round_half_away(v):
    return int(math.floor(v + 0.5))


def n_resampled(n, rp):
    """Number of points drawn: round(rp * n), as MATLAB round(0.01*percent*n)."""
    return _round_half_away(rp * n)


def _fit_subset(args):
    x, z, y, idx, acf, trend = args
    r = fit_mle(x[idx], z[idx], y[idx], acf=acf, trend=trend)
    return np.r_[r.theta[:3], r.theta[3:4]], r.valid["lx"], r.valid["lz"]


def resample_fits(x, z, y, rp, n_resample=500, acf="exponential", trend="1",
                  seed=None, n_jobs=1, indices=None):
    """Fit the random field parameters to ``n_resample`` random subsets.

    Each subset contains round(rp * n) points drawn without replacement; the
    coordinates of each point are kept.

    Parameters
    ----------
    x, z, y : array_like
        Coordinates and data.
    rp : float
        Resampling percentage as a fraction (e.g. 0.6).
    n_resample : int
    acf, trend : see :func:`pysitechar.fit_mle`.
    seed : int, optional
    n_jobs : int
        Number of parallel processes (use > 1 to speed up; on Windows call
        from within ``if __name__ == "__main__":``).
    indices : list of arrays, optional
        Point indices (0-based) of each subset, e.g. exported from MATLAB.

    Returns
    -------
    dict with arrays 'lx', 'lz', 'sigma', 'valid_lx', 'valid_lz' and
    'indices'.
    """
    x, z, y = (np.asarray(a, float) for a in (x, z, y))
    n = len(y)
    if indices is None:
        rng = np.random.default_rng(seed)
        m = n_resampled(n, rp)
        indices = [np.sort(rng.permutation(n)[:m]) for _ in range(n_resample)]
    jobs = [(x, z, y, idx, acf, trend) for idx in indices]
    if n_jobs == 1:
        res = [_fit_subset(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            res = list(ex.map(_fit_subset, jobs, chunksize=10))
    est = np.array([r[0] for r in res])
    return {"lx": est[:, 0], "lz": est[:, 1], "sigma": est[:, 2],
            "valid_lx": np.array([r[1] for r in res]),
            "valid_lz": np.array([r[2] for r in res]),
            "indices": indices}


def truth_quantile(values, true_value):
    """Quantile level at which ``true_value`` lies among ``values``.

    The inverse of :func:`quantile_matlab`: 0 if the true value is below all
    values, 1 if above all, otherwise linear interpolation between the
    plotting positions (i - 0.5)/n.
    """
    v = np.sort(np.asarray(values, float))
    n = v.size
    if n == 0:
        return np.nan
    return float(np.interp(true_value, v, (np.arange(1, n + 1) - 0.5) / n, left=0.0, right=1.0))


class ResamplingEstimate:
    """Point estimate (median), mean and CI from resampled fits.

    Attributes
    ----------
    median : float
        Median of the valid resampled estimates, the point estimate of the
        book (Section 2.3.2).
    mpv : float
        Mean of the valid resampled estimates, for comparison. It is pulled
        upwards by the long right tail of the estimates.
    point : float or None
        Corrected point estimate: the ``point_quantile`` quantile of the valid
        estimates (Section 2.3.3, Step 6), if ``point_quantile`` is given.
    ci : (float, float)
        Quantiles (1 - ncl)/2 and 1 - (1 - ncl)/2 of the valid estimates.
    """

    def __init__(self, values, valid, ncl, param, point_quantile=None):
        self.param = param
        self.values = np.asarray(values)
        self.valid = np.asarray(valid, bool)
        self.valid_values = self.values[self.valid]
        self.n_valid = int(self.valid.sum())
        self.ncl = ncl
        self.mpv = float(np.mean(self.valid_values)) if self.n_valid else np.nan
        self.median = float(np.median(self.valid_values)) if self.n_valid else np.nan
        lo, hi = quantile_matlab(self.valid_values, [(1 - ncl) / 2, 1 - (1 - ncl) / 2])
        self.ci = (float(lo), float(hi))
        self.point_quantile = point_quantile
        self.point = (float(quantile_matlab(self.valid_values, point_quantile)[0])
                      if point_quantile is not None and self.n_valid else None)

    def summary(self):
        s = ("%s: point estimate (median of the valid estimates) = %.3g, CI (NCL %.0f%%) = [%.3g, %.3g], "
             "mean = %.3g, valid resamples = %d / %d" % (self.param, self.median, 100 * self.ncl,
                                                        self.ci[0], self.ci[1], self.mpv,
                                                        self.n_valid, len(self.values)))
        if self.point is not None:
            s += "\n    corrected point estimate (%.0f%% quantile of the valid estimates) = %.3g" % (
                100 * self.point_quantile, self.point)
        return s

    def __repr__(self):
        return self.summary()


def resampling_estimate(x, z, y, rp, ncl=0.95, param="lx", n_resample=500,
                        acf="exponential", trend="1", seed=None, n_jobs=1,
                        point_quantile=None):
    """Step 7 of the resampling method: point estimate (median) and CI of an ACD.

    ``ncl`` is the calibrated nominal confidence level and ``point_quantile``
    the calibrated quantile level for the corrected point estimate
    (``Calibration.best_point_quantile``; Section 2.3.3).

    Note: the subsets are drawn at random, so the results change a little from
    run to run (from seed to seed).  The CI bounds are tail quantiles of the
    valid estimates and are the least stable: they rest on the few most
    extreme estimates.  Fix ``seed`` to make a result repeatable, and increase
    ``n_resample`` to reduce the run-to-run variation (it decreases roughly as
    1/sqrt(n_resample)).
    """
    fits = resample_fits(x, z, y, rp, n_resample, acf, trend, seed, n_jobs)
    return ResamplingEstimate(fits[param], fits["valid_" + param], ncl, param, point_quantile)


def interval_table(values, valid, ncl=DEFAULT_NCL):
    """Mean of the valid values and their lower/upper quantiles for each NCL
    (one row of the MATLAB IndConLev.m output)."""
    v = np.asarray(values)[np.asarray(valid, bool)]
    ncl = np.asarray(ncl)
    if v.size == 0:
        nan = np.full(ncl.size, np.nan)
        return np.nan, nan, nan
    return float(np.mean(v)), quantile_matlab(v, (1 - ncl) / 2), quantile_matlab(v, 1 - (1 - ncl) / 2)


def coverage(lows, ups, true_value):
    """Coverage percentage of each NCL and the mean width of the intervals.

    ``lows`` and ``ups`` have shape (n_realisations, n_levels).  Realisations
    without any valid resample (NaN) are ignored in the mean width but count
    as not covering the true value (as in IndConLevAllRFP.m).
    """
    lows, ups = np.asarray(lows), np.asarray(ups)
    with np.errstate(invalid="ignore"):
        cover = (lows < true_value) & (ups > true_value)
    return cover.mean(axis=0), np.nanmean(ups - lows, axis=0)


def choose_ncl(cp, ncl=DEFAULT_NCL, target=0.95, rule="at_least"):
    """Nominal confidence level giving the target coverage percentage.

    rule='at_least': smallest NCL with CP >= target (None if not reached).
    rule='paper'   : largest NCL whose CP is still below the target, i.e. the
                     level just before the CP crosses the target; used in the
                     original journal paper.

    Both rules return None if no NCL reaches the target.
    """
    cp = np.asarray(cp)
    ok = np.where(cp >= target - 1e-12)[0]
    if ok.size == 0:
        return None
    if rule == "at_least":
        return int(ok[0])
    if rule == "paper":
        return int(max(ok[0] - 1, 0))
    raise ValueError("rule must be 'at_least' or 'paper'")


class Calibration:
    """Result of :func:`calibrate_resampling`."""

    def __init__(self, rps, ncl, cp, width, target, rule, param, truth_q=None):
        self.rps, self.ncl_grid, self.cp, self.width = rps, ncl, cp, width
        self.target, self.rule, self.param = target, rule, param
        # truth_q[i, j]: quantile level of the true value among the valid
        # estimates of problem realisation j at RP i; its median over the
        # realisations is the calibrated level for the corrected point estimate
        self.truth_q = None if truth_q is None else np.asarray(truth_q, float)
        self.point_quantile = (None if self.truth_q is None
                               else np.nanmedian(self.truth_q, axis=1))
        self.rows = []
        for i, rp in enumerate(rps):
            k = choose_ncl(cp[i], ncl, target, rule)
            if k is None:
                self.rows.append((rp, None, None))
            else:
                self.rows.append((rp, float(ncl[k]), float(width[i][k])))
        feasible = [r for r in self.rows if r[1] is not None]
        best = min(feasible, key=lambda r: r[2]) if feasible else (None, None, None)
        self.best_rp, self.best_ncl, self.best_width = best
        self.best_point_quantile = None
        if self.point_quantile is not None and self.best_rp is not None:
            self.best_point_quantile = float(self.point_quantile[list(rps).index(self.best_rp)])

    def table(self):
        pq = getattr(self, "point_quantile", None)
        lines = ["Calibration for %s (target coverage %.0f%%, rule '%s')"
                 % (self.param, 100 * self.target, self.rule),
                 "%6s %10s %16s %22s" % ("RP", "NCL", "mean CI width", "quantile of the truth")]
        for i, (rp, ncl, w) in enumerate(self.rows):
            q = "-" if pq is None else "%.0f%%" % (100 * pq[i])
            if ncl is None:
                lines.append("%5.0f%% %10s %16s %22s" % (100 * rp, "not reached", "-", q))
            else:
                lines.append("%5.0f%% %9.1f%% %16.3g %22s" % (100 * rp, 100 * ncl, w, q))
        bq = getattr(self, "best_point_quantile", None)
        lines.append("optimal RP = %s, NCL = %s, point-estimate quantile = %s" % (
            "-" if self.best_rp is None else "%.0f%%" % (100 * self.best_rp),
            "-" if self.best_ncl is None else "%.1f%%" % (100 * self.best_ncl),
            "-" if bq is None else "%.0f%%" % (100 * bq)))
        return "\n".join(lines)

    def __repr__(self):
        return self.table()


def _calib_one_realisation(args):
    x, z, yr, rps, n_resample, acf, trend, seed, param, ncl, true = args
    rng = np.random.default_rng(seed)
    out = []
    for rp in rps:
        fits = resample_fits(x, z, yr, rp, n_resample, acf, trend,
                             seed=int(rng.integers(2 ** 31)))
        v = fits[param][fits["valid_" + param]]
        out.append(interval_table(fits[param], fits["valid_" + param], ncl)
                   + (truth_quantile(v, true),))
    return out


def calibrate_resampling(x, z, mu, sigma, lx, lz, acf="exponential",
                         rps=(0.5, 0.6, 0.7, 0.8, 0.9), param="lx",
                         target_cp=0.95, n_realisations=500, n_resample=500,
                         ncl=DEFAULT_NCL, rule="at_least", seed=None, n_jobs=1,
                         realisations=None, verbose=True):
    """Steps 2-6 of the resampling method: choose the RP and the NCL.

    Simulates ``n_realisations`` data sets at the real data locations with the
    trial parameters (mu, sigma, lx, lz), keeps those whose ``param`` is
    invalid, resamples each of them and finds, for every RP, the NCL whose
    intervals cover the true value in ``target_cp`` of the cases.  The optimal
    RP gives the smallest mean interval width.

    This is computationally heavy (n_invalid x len(rps) x n_resample fits);
    use ``n_jobs`` > 1 to run realisations in parallel.

    Returns
    -------
    Calibration
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    rng = np.random.default_rng(seed)
    if realisations is None:
        realisations = simulate_lognormal_field(x, z, mu, sigma, lx, lz, acf,
                                                n_realisations, seed=rng).T
    true = {"lx": lx, "lz": lz}[param]
    invalid = []
    for k, yr in enumerate(realisations):
        if not fit_mle(x, z, yr, acf=acf).valid[param]:
            invalid.append(yr)
    if verbose:
        print("%d of %d realisations give an invalid %s" % (len(invalid), len(realisations), param))
    jobs = [(x, z, yr, list(rps), n_resample, acf, "1", int(rng.integers(2 ** 31)), param, ncl, true)
            for yr in invalid]
    if n_jobs == 1:
        res = [_calib_one_realisation(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            res = list(ex.map(_calib_one_realisation, jobs))
    return _calibration_from_results(res, rps, ncl, true, target_cp, rule, param)


def _calibration_from_results(res, rps, ncl, true, target_cp, rule, param):
    """Calibration from the per-realisation interval tables of the problem realisations."""
    cp, width, tq = [], [], []
    for i in range(len(rps)):
        lows = np.array([r[i][1] for r in res])
        ups = np.array([r[i][2] for r in res])
        c, w = coverage(lows, ups, true)
        cp.append(c)
        width.append(w)
        tq.append([r[i][3] for r in res])
    return Calibration(list(rps), np.asarray(ncl), np.array(cp), np.array(width),
                       target_cp, rule, param, truth_q=np.array(tq))


def _converged(entries, tol_ncl, tol_q):
    """True if, for every RP, the NCL and q* agree within the tolerances in all entries."""
    first = entries[0]
    for e in entries[1:]:
        for a, b in zip(first["ncl"], e["ncl"]):
            if (a is None) != (b is None) or (a is not None and abs(a - b) > tol_ncl + 1e-9):
                return False
        for a, b in zip(first["q"], e["q"]):
            if not (np.isfinite(a) and np.isfinite(b)) or abs(a - b) > tol_q:
                return False
    return True


def _history_line(e):
    parts = []
    for rp, c, w, q in zip(e["rps"], e["ncl"], e["width"], e["q"]):
        parts.append("RP %.0f%%: NCL %s, q* %.3f" % (100 * rp, "-" if c is None else "%.0f%%" % (100 * c), q))
    return "%4d problem realisations (%5d simulated) | %s | optimal RP %s" % (
        e["n_problem"], e["n_sim"], "; ".join(parts),
        "-" if e["best_rp"] is None else "%.0f%%" % (100 * e["best_rp"]))


def _is_invalid(args):
    x, z, y, acf, param = args
    return not fit_mle(x, z, y, acf=acf).valid[param]


def calibrate_resampling_adaptive(x, z, mu, sigma, lx, lz, acf="exponential",
                                  rps=(0.4, 0.5, 0.6, 0.7), param="lx", target_cp=0.95,
                                  n_resample=500, ncl=DEFAULT_NCL, rule="paper",
                                  batch=100, min_problem=200, max_problem=1000,
                                  tol_ncl=0.01, tol_q=0.02, n_stable=2, seed=None,
                                  n_jobs=1, checkpoint=None, verbose=True):
    """Steps 2-6 with an adaptive number of problem realisations.

    Problem realisations (simulated data sets with an invalid ``param``) are
    added in batches of ``batch``.  After each batch the calibrated NCL and
    the quantile level q* are recalculated for **every** trial RP.  The
    calibration has converged when, for every RP, the NCL changes by at most
    ``tol_ncl`` and q* by at most ``tol_q`` over ``n_stable`` successive
    batches (and at least ``min_problem`` problem realisations are used).  The
    number of problem realisations never exceeds ``max_problem``.

    ``checkpoint``: file name; results are saved after every batch and a run
    that was interrupted continues from there.

    Returns
    -------
    (Calibration, history) where history is a list of dicts, one per batch,
    with the number of problem and simulated realisations and, per RP, the
    NCL, q* and mean CI width, and the optimal RP.
    """
    import pickle, os
    x, z = np.asarray(x, float), np.asarray(z, float)
    true = {"lx": lx, "lz": lz}[param]
    state = {"res": [], "n_sim": 0, "history": [], "rng": np.random.default_rng(seed)}
    if checkpoint and os.path.exists(checkpoint):
        state = pickle.load(open(checkpoint, "rb"))
        if verbose:
            print("continuing from %s (%d problem realisations)" % (checkpoint, len(state["res"])))
    rng = state["rng"]
    ex = ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    try:
        while True:
            h = state["history"]
            if len(state["res"]) >= min_problem and len(h) > n_stable and _converged(
                    h[-(n_stable + 1):], tol_ncl, tol_q):
                if verbose:
                    print("converged: NCL and q* of every RP are stable")
                break
            if len(state["res"]) >= max_problem:
                if verbose:
                    print("stopped at max_problem = %d" % max_problem)
                break
            # simulate until one more batch of problem realisations is found
            problems = []
            while len(problems) < batch:
                sims = simulate_lognormal_field(x, z, mu, sigma, lx, lz, acf, 2 * batch, seed=rng).T
                args = [(x, z, y, acf, param) for y in sims]
                flags = list(ex.map(_is_invalid, args, chunksize=5)) if ex else [_is_invalid(a) for a in args]
                for y, bad in zip(sims, flags):
                    state["n_sim"] += 1
                    if bad and len(problems) < batch:
                        problems.append(y)
                    if len(problems) == batch:
                        break
            jobs = [(x, z, y, list(rps), n_resample, acf, "1", int(rng.integers(2 ** 31)), param, ncl, true)
                    for y in problems]
            res = list(ex.map(_calib_one_realisation, jobs)) if ex else [_calib_one_realisation(j) for j in jobs]
            state["res"].extend(res)
            cal = _calibration_from_results(state["res"], rps, ncl, true, target_cp, rule, param)
            entry = {"n_problem": len(state["res"]), "n_sim": state["n_sim"], "rps": list(rps),
                     "ncl": [r[1] for r in cal.rows], "width": [r[2] for r in cal.rows],
                     "q": [float(v) for v in cal.point_quantile], "best_rp": cal.best_rp}
            state["history"].append(entry)
            if verbose:
                print(_history_line(entry), flush=True)
            if checkpoint:
                pickle.dump(state, open(checkpoint, "wb"))
    finally:
        if ex:
            ex.shutdown()
    cal = _calibration_from_results(state["res"], rps, ncl, true, target_cp, rule, param)
    return cal, state["history"]


def _resample_chunk(args):
    """``n`` more resamples of one data set at one RP (a worker task)."""
    x, z, y, rp, n, acf, seed, param = args
    f = resample_fits(x, z, y, rp, n, acf, "1", seed=seed)
    return f[param].astype(float), f["valid_" + param].astype(bool)


def _resample_to_valid(args):
    """Resample one data set at one RP in batches of ``batch`` until at least
    ``min_valid`` valid estimates are obtained or ``max_n`` resamples are used."""
    x, z, y, rp, min_valid, batch, max_n, acf, seed, param = args
    rng = np.random.default_rng(seed)
    vals, oks = [], []
    while True:
        f = resample_fits(x, z, y, rp, batch, acf, "1", seed=int(rng.integers(2 ** 31)))
        vals.append(f[param].astype(float))
        oks.append(f["valid_" + param].astype(bool))
        n = batch * len(vals)
        n_ok = int(sum(o.sum() for o in oks))
        if n_ok >= min_valid or n >= max_n:
            break
    return np.concatenate(vals), np.concatenate(oks)


def _calibration_pooled(pool, rps, ncl, true, target_cp, rule, param, min_valid):
    """Calibration from the accumulated resamples ``pool[k][i]`` = (values,
    valid) of problem realisation k at RP i.  A realisation with fewer than
    ``min_valid`` valid estimates at an RP is removed at that RP."""
    cp, width, tq, n_used = [], [], [], []
    for i in range(len(rps)):
        lows, ups, q = [], [], []
        for p in pool:
            v, ok = p[i]
            if ok.sum() < min_valid:
                continue
            _, lo, up = interval_table(v, ok, ncl)
            lows.append(lo)
            ups.append(up)
            q.append(truth_quantile(v[ok], true))
        c, w = coverage(np.array(lows), np.array(ups), true)
        cp.append(c)
        width.append(w)
        tq.append(q)
        n_used.append(len(q))
    m = max(n_used)
    tq = np.array([t + [np.nan] * (m - len(t)) for t in tq])
    cal = Calibration(list(rps), np.asarray(ncl), np.array(cp), np.array(width),
                      target_cp, rule, param, truth_q=tq)
    return cal, n_used


def calibrate_resampling_pooled(x, z, mu, sigma, lx, lz, acf="exponential",
                                rps=(0.4, 0.5, 0.6, 0.7), param="lx", target_cp=0.95,
                                n_problem=200, ncl=DEFAULT_NCL, rule="paper",
                                increment=300, tol=0.03, max_rounds=8, min_valid=300, batch=100,
                                max_first=3000, drop_below=0, seed=None, n_jobs=1, checkpoint=None, verbose=True):
    """Steps 2-6 with the number of resamples increased until the calibration is stable.

    1. Data sets are simulated at the real data locations until ``n_problem``
       of them give an invalid ``param`` (the problem realisations; the same
       set is used for every trial RP).
    2. First round: every problem realisation is resampled at every RP in
       batches of ``batch`` until it has at least ``min_valid`` valid
       estimates (at most ``max_first`` resamples).  A realisation that does
       not reach ``min_valid`` is kept with the valid estimates it has (it is
       removed only if it has fewer than ``drop_below``; default 0 = keep all;
       one without any valid estimate counts as not covering the truth).
    3. Further rounds add ``increment`` resamples to every realisation and RP.
       After each round the calibration (optimal RP, its NCL and q*) is
       recalculated from all the accumulated resamples.
    4. The resampling stops when a round leaves the optimal RP unchanged and
       changes its NCL and q* by less than ``tol`` (relative), or after
       ``max_rounds`` rounds.

    Invalid resampled estimates are removed before any quantile is taken.

    ``checkpoint``: file name; the state is saved after every increment and an
    interrupted run continues from there.

    Returns
    -------
    (Calibration, history, info): history has one entry per increment (number
    of resamples, NCL and q* of every RP, optimal RP); info holds the numbers
    of simulated and problem realisations and the realisations used per RP.
    """
    import pickle, os
    x, z = np.asarray(x, float), np.asarray(z, float)
    true = {"lx": lx, "lz": lz}[param]
    state = None
    if checkpoint and os.path.exists(checkpoint):
        state = pickle.load(open(checkpoint, "rb"))
        if verbose:
            print("continuing from %s (%d rounds done)" % (checkpoint, len(state["history"])), flush=True)
    ex = ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    try:
        if state is None:
            rng = np.random.default_rng(seed)
            problems, n_sim = [], 0
            while len(problems) < n_problem:
                sims = simulate_lognormal_field(x, z, mu, sigma, lx, lz, acf, 100, seed=rng).T
                args = [(x, z, y, acf, param) for y in sims]
                flags = list(ex.map(_is_invalid, args, chunksize=4)) if ex else [_is_invalid(a) for a in args]
                for y, bad in zip(sims, flags):
                    n_sim += 1
                    if bad:
                        problems.append(y)
                    if len(problems) == n_problem:
                        break
            state = {"problems": problems, "n_sim": n_sim, "history": [],
                     "seed": int(rng.integers(2 ** 31)),
                     "pool": [[(np.empty(0), np.empty(0, bool)) for _ in rps] for _ in problems]}
            if verbose:
                print("%d problem realisations (invalid %s) from %d simulated" % (n_problem, param, n_sim),
                      flush=True)
        while True:
            h = state["history"]
            if len(h) >= 2:
                a, b = h[-2], h[-1]
                if b["best_rp"] is not None and a["best_rp"] == b["best_rp"] and \
                        abs(b["best_ncl"] - a["best_ncl"]) < tol * a["best_ncl"] and \
                        abs(b["best_q"] - a["best_q"]) < tol * a["best_q"]:
                    if verbose:
                        print("stable: optimal RP unchanged, NCL and q* changed by < %.0f%%" % (100 * tol))
                    break
            if len(h) >= max_rounds:
                if verbose:
                    print("stopped after %d rounds" % max_rounds)
                break
            r = len(h)
            seeds = [[np.random.SeedSequence([state["seed"], r, k, i]).generate_state(1)[0]
                      for i in range(len(rps))] for k in range(len(state["problems"]))]
            if r == 0:
                fn = _resample_to_valid
                jobs = [(x, z, y, rp, min_valid, batch, max_first, acf, seeds[k][i], param)
                        for k, y in enumerate(state["problems"]) for i, rp in enumerate(rps)]
            else:
                fn = _resample_chunk
                jobs = [(x, z, y, rp, increment, acf, seeds[k][i], param)
                        for k, y in enumerate(state["problems"]) for i, rp in enumerate(rps)]
            res = list(ex.map(fn, jobs)) if ex else [fn(j) for j in jobs]
            it = iter(res)
            for k in range(len(state["problems"])):
                for i in range(len(rps)):
                    v, ok = next(it)
                    pv, pok = state["pool"][k][i]
                    state["pool"][k][i] = (np.r_[pv, v], np.r_[pok, ok])
            cal, n_used = _calibration_pooled(state["pool"], rps, ncl, true, target_cp, rule, param, drop_below)
            entry = {"round": r + 1, "n_resample": _mean_resamples(state["pool"], drop_below), "n_problem": len(state["problems"]), "n_sim": state["n_sim"],
                     "rps": list(rps), "ncl": [row[1] for row in cal.rows], "width": [row[2] for row in cal.rows],
                     "q": [float(v) for v in cal.point_quantile], "best_rp": cal.best_rp,
                     "best_ncl": cal.best_ncl, "best_q": cal.best_point_quantile, "n_used": n_used}
            state["history"].append(entry)
            if verbose:
                print(pooled_history_line(entry), flush=True)
            if checkpoint:
                pickle.dump(state, open(checkpoint, "wb"))
    finally:
        if ex:
            ex.shutdown()
    cal, n_used = _calibration_pooled(state["pool"], rps, ncl, true, target_cp, rule, param, drop_below)
    used = [[p[i] for p in state["pool"] if p[i][1].sum() >= drop_below] for i in range(len(rps))]
    info = {"n_sim": state["n_sim"], "n_problem": len(state["problems"]), "rounds": len(state["history"]),
            "n_used": n_used, "min_valid": min_valid,
            "resamples": [np.array([len(v) for v, _ in u]) for u in used],
            "valid": [np.array([ok.sum() for _, ok in u]) for u in used]}
    return cal, state["history"], info


def _mean_resamples(pool, min_valid):
    """Mean number of resamples per realisation and RP (realisations used only)."""
    n = [len(p[i][0]) for p in pool for i in range(len(p)) if p[i][1].sum() >= min_valid]
    return float(np.mean(n)) if n else 0.0


def pooled_history_line(e):
    parts = ["RP %.0f%%: NCL %s, q* %.3f" % (100 * rp, "-" if c is None else "%.1f%%" % (100 * c), q)
             for rp, c, q in zip(e["rps"], e["ncl"], e["q"])]
    return "round %d (%5.0f resamples per realisation on average) | %s | optimal RP %s" % (
        e.get("round", 0), e["n_resample"], "; ".join(parts),
        "-" if e["best_rp"] is None else "%.0f%%" % (100 * e["best_rp"]))


def pooled_info_lines(info, rps):
    lines = ["%d problem realisations from %d simulated; %d rounds; target %d valid estimates per realisation"
             % (info["n_problem"], info["n_sim"], info["rounds"], info["min_valid"])]
    for i, rp in enumerate(rps):
        n, v = info["resamples"][i], info["valid"][i]
        lines.append("RP %.0f%%: realisations used %d (removed %d); resamples mean %.0f (range %d-%d); "
                     "valid estimates mean %.0f (min %d); %d below the target (kept), %d with none"
                     % (100 * rp, info["n_used"][i], info["n_problem"] - info["n_used"][i],
                        n.mean(), n.min(), n.max(), v.mean(), v.min(),
                        (v < info["min_valid"]).sum(), (v == 0).sum()))
    return lines


def resample_until_valid(x, z, y, rp, param="lx", min_valid=500, batch=5000, acf="exponential",
                         seed=None, n_jobs=1, max_resample=50000):
    """Resample the real data in batches of ``batch`` until at least
    ``min_valid`` valid estimates are obtained (Step 7)."""
    ss = np.random.SeedSequence(seed)
    parts = []
    while True:
        s = int(ss.spawn(1)[0].generate_state(1)[0])
        parts.append(resample_fits(x, z, y, rp, batch, acf, "1", seed=s, n_jobs=n_jobs))
        valid = np.concatenate([p["valid_" + param] for p in parts])
        if valid.sum() >= min_valid or len(valid) >= max_resample:
            break
    return {k: np.concatenate([p[k] for p in parts]) for k in ("lx", "lz", "sigma", "valid_lx", "valid_lz")}

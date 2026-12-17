"""Least trimmed squares (LTS) regression and outlier detection (Section 4.4).

Python version of ``fastlts.m`` (Rousseeuw and Van Driessen 2006), as used by
the MATLAB code of Chapter 4 (alpha = 0.75).  The LTS estimate minimises the
sum of the h smallest squared residuals, h ~ 0.75 n.  It is found by
concentration steps (C-steps) from many random elemental subsets.  The raw
LTS fit is then reweighted: points with |residual / scale| > 2.24 get weight 0,
the trend is refitted by least squares on the other points, and points with
|residual / scale| > 2.5 of the reweighted fit are flagged as outliers.

The scale estimates use the consistency and small-sample correction factors
of fastlts.m (Pison, Van Aelst and Willems 2002), so the flags are the same as
those of the MATLAB code when the same raw LTS fit is found.
"""
import numpy as np
from scipy import stats


def _quan(alpha, n, p):
    return int(np.floor(2 * np.floor((n + p + 1) / 2) - n + 2 * (n - np.floor((n + p + 1) / 2)) * alpha))


def _interp(fp500, fp875, alpha):
    if 0.5 <= alpha <= 0.875:
        return fp500 + (fp875 - fp500) / 0.375 * (alpha - 0.5)
    return fp875 + (1 - fp875) / 0.125 * (alpha - 0.875)


def _cor_factor(p, intercept, n, alpha, table):
    """Small-sample correction factor (rawcorfactorlts / rewcorfactorlts)."""
    if intercept:
        p = p - 1
    if p == 0:
        (a5, b5), (a8, b8) = table["p0"]
        fp = _interp(1 - np.exp(a5) / n ** b5, 1 - np.exp(a8) / n ** b8, alpha)
        return 1 / np.sqrt(fp)
    if p == 1:
        (a5, b5), (a8, b8) = table["p1i" if intercept else "p1"]
        fp500, fp875 = 1 - np.exp(a5) / n ** b5, 1 - np.exp(a8) / n ** b8
    else:
        c875, c500 = table["pki" if intercept else "pk"]

        def coef(c):
            y = [np.log(1 - (1 + c[i][0] / p ** c[i][1])) for i in (0, 1)]
            A = np.array([[1, np.log(1 / (c[i][2] * p ** 2))] for i in (0, 1)])
            return np.linalg.solve(A, y)
        k5, k8 = coef(c500), coef(c875)
        fp500, fp875 = 1 - np.exp(k5[0]) / n ** k5[1], 1 - np.exp(k8[0]) / n ** k8[1]
    return 1 / _interp(fp500, fp875, alpha)


_RAW = {"p0": ((0.262024211897096, 0.604756680630497), (-0.351584646688712, 1.01646567502486)),
        "p1i": ((0.630869217886906, 0.650789250442946), (0.565065391014791, 1.03044199012509)),
        "p1": ((-0.0181777452315321, 0.697629772271099), (-0.310122738776431, 1.06241615923172)),
        "pki": (((-0.458580153984614, 1.12236071104403, 3), (-0.267178168108996, 1.1022478781154, 5)),
                ((-0.746945886714663, 0.56264937192689, 3), (-0.535478048924724, 0.543323462033445, 5))),
        "pk": (((-0.251778730491252, 0.883966931611758, 3), (-0.146660023184295, 0.86292940340761, 5)),
               ((-0.487338281979106, 0.405511279418594, 3), (-0.340762058011, 0.37972360544988, 5)))}
_REW = {"p0": ((1.11098143415027, 1.5182890270453), (-0.66046776772861, 0.88939595831888)),
        "p1i": ((1.58609654199605, 1.46340162526468), (0.391653958727332, 1.03167487483316)),
        "p1": ((0.6329852387657, 1.40361879788014), (-0.642240988645469, 0.926325452943084)),
        "pki": (((-0.474174840843602, 1.39681715704956, 3), (-0.276649353112907, 1.42543242287677, 5)),
                ((-0.773365715932083, 2.02013996406346, 3), (-0.337571678986723, 2.02037467454833, 5))),
        "pk": (((-0.267522855927958, 1.17559984533974, 3), (-0.161200683014406, 1.21675019853961, 5)),
               ((-0.417574780492848, 1.83958876341367, 3), (-0.175753709374146, 1.8313809497999, 5)))}


def _cons_factor(h, n):
    """Consistency factor of the trimmed scale (rawconsfactorlts)."""
    q = stats.norm.ppf((h + n) / (2 * n))
    return 1 / np.sqrt(1 - (2 * n) / (h / q) * stats.norm.pdf(q))


class LTSResult:
    """Result of :func:`lts_regression`.

    Attributes
    ----------
    raw_coef, raw_scale : LTS fit before reweighting
    coef, scale : reweighted least-squares fit
    residuals : ndarray (y minus the reweighted fit)
    outlier : ndarray of bool, |residual / scale| > 2.5
    h : int, number of points in the trimmed sum
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _ls(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def lts_regression(X, y, alpha=0.75, n_trials=500, n_best=10, seed=0, max_csteps=100):
    """LTS regression of ``y`` on the columns of ``X`` (X includes the constant column).

    Parameters
    ----------
    X : ndarray (n, p)
        Design matrix; its first column must be the constant 1.
    alpha : float
        Fraction of points in the trimmed sum (fastlts default 0.75).
    n_trials : int
        Number of random elemental subsets.  The MATLAB code of the paper
        used 6, which may stop at a local optimum; the default 500 is the
        fastlts default.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    h = _quan(alpha, n, p)
    rng = np.random.default_rng(seed)

    def objective(b):
        return np.sum(np.sort((y - X @ b) ** 2)[:h])

    def csteps(b, k):
        obj = objective(b)
        for _ in range(k):
            idx = np.argsort((y - X @ b) ** 2, kind="stable")[:h]
            b_new = _ls(X[idx], y[idx])
            obj_new = objective(b_new)
            if obj_new >= obj - 1e-12 * max(obj, 1):
                return b_new if obj_new < obj else b, min(obj, obj_new)
            b, obj = b_new, obj_new
        return b, obj

    cands = []
    for _ in range(n_trials):
        for _attempt in range(20):                      # elemental set of full rank
            idx = rng.choice(n, p, replace=False)
            if np.linalg.matrix_rank(X[idx]) == p:
                break
        b = np.linalg.solve(X[idx], y[idx]) if np.linalg.matrix_rank(X[idx]) == p else _ls(X, y)
        cands.append(csteps(b, 2))
    cands.sort(key=lambda t: t[1])
    best = min((csteps(b, max_csteps) for b, _ in cands[:n_best]), key=lambda t: t[1])
    b_raw, obj = best

    res = y - X @ b_raw
    s0 = np.sqrt(np.sum(np.sort(res ** 2)[:h]) / h) * _cor_factor(p, True, n, alpha, _RAW) * _cons_factor(h, n)
    w = np.abs(res / s0) <= stats.norm.ppf(0.9875)
    b = _ls(X[w], y[w])
    r = y - X @ b
    s = np.sqrt(np.sum(w * r ** 2) / (np.sum(w) - 1))
    nw = int(np.sum(w))
    cdelta = 1.0 if nw == n else _cons_factor(nw, n)
    s *= _cor_factor(p, True, n, alpha, _REW) * cdelta
    return LTSResult(raw_coef=b_raw, raw_objective=obj, raw_scale=s0, raw_weights=w, coef=b, scale=s,
                     residuals=r, outlier=np.abs(r / s) > 2.5, h=h)

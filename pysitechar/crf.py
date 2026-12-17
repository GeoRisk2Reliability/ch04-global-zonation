"""Conditional random field prediction and cross-validation (Section 4.4).

Python translation of the MATLAB functions PredConStd2d.m / PredConStd2d_B.m
(conditional random field), PredTrendFun.m (trend only) and the error
measures of main5AnaPreError.m.

The property Y is lognormal with mean T(x, z) (the trend) and a constant
standard deviation sigma; ln Y is a Gaussian random field with the
autocorrelation function rho.  Given the measured values at the training
points, ln Y at the target points is Gaussian with

    m_2|1 = m_2 + C_21 C_11^-1 (ln y_1 - m_1),   C_2|1 = C_22 - C_21 C_11^-1 C_12,

and the predicted mean and standard deviation of Y follow from the lognormal
relations (MATLAB lognstat).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .mle import trend_matrix, TREND_MODELS
from .random_field import lags, correlation, lognormal_params


def crf_predict(theta, model, x0, train, target, acf="exponential"):
    """Conditional random field prediction.

    Parameters
    ----------
    theta : array_like
        [lx, lz, sigma, beta...] (MLE from the training data).
    model : int
        Trend model 1-7 of Eq. (4.1).
    x0 : float
        Origin of x used for the trend coefficients.
    train : tuple (x, z, y)
        Training data.
    target : tuple (x, z)
        Target points.

    Returns
    -------
    trend : ndarray      prior mean of Y at the targets (the trend)
    mean, sd : ndarray   conditional mean and standard deviation of Y
    """
    x1, z1, y1 = (np.asarray(a, float) for a in train)
    x2, z2 = (np.asarray(a, float) for a in target)
    lx, lz, sigma, beta = theta[0], theta[1], theta[2], np.asarray(theta[3:], float)
    xa, za = np.r_[x1, x2], np.r_[z1, z2]
    T = trend_matrix(xa - x0, za, TREND_MODELS[model]) @ beta
    m_ln, s_ln = lognormal_params(T, sigma)
    dx, dz = lags(xa, za)
    C = correlation(dx, dz, lx, lz, acf) * np.outer(s_ln, s_ln)
    n1 = len(y1)
    C11, C21, C22 = C[:n1, :n1], C[n1:, :n1], C[n1:, n1:]
    cf = cho_factor(C11)
    m_post = m_ln[n1:] + C21 @ cho_solve(cf, np.log(y1) - m_ln[:n1])
    v_post = np.diag(C22) - np.einsum("ij,ji->i", C21, cho_solve(cf, C21.T))
    v_post = np.maximum(v_post, 0.0)
    mean = np.exp(m_post + v_post / 2)
    sd = np.sqrt((np.exp(v_post) - 1) * np.exp(2 * m_post + v_post))
    return T[n1:], mean, sd


def least_squares_trend(model, x0, train, beta0, positive_at=None):
    """Least-squares trend with a positive trend at the given points
    (MATLAB fmincon(@squError171009, ..., @myfun171030)).

    Returns the coefficients and the standard deviation of the training
    residuals (MATLAB PredTrendFun.m, StdError1).
    """
    x1, z1, y1 = (np.asarray(a, float) for a in train)
    X = trend_matrix(x1 - x0, z1, TREND_MODELS[model])
    cons = []
    if positive_at is not None:
        Xp = trend_matrix(np.asarray(positive_at[0], float) - x0, positive_at[1], TREND_MODELS[model])
        cons = [{"type": "ineq", "fun": lambda p: Xp @ p, "jac": lambda p: Xp}]
    b = np.linalg.lstsq(X, y1, rcond=None)[0]
    if cons and np.min(Xp @ b) < 0:
        b = minimize(lambda p: np.sum((X @ p - y1) ** 2), b, jac=lambda p: 2 * X.T @ (X @ p - y1),
                     constraints=cons, method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12}).x
    return b, float(np.std(X @ b - y1, ddof=1))


def fit_for_prediction(train, model, starts, positive_at=None, n_rounds=1, acf="exponential", x0=0.0):
    """MLE of [lx, lz, sigma, beta] from training data for a given trend model.

    The trend is kept positive at the training points and at ``positive_at``
    (e.g. all points of the zone, so that it is positive at the validation
    points too; MATLAB NLLConsStd2d171114.m).  ``starts`` are full starting
    vectors; fminsearch is run ``n_rounds`` times from each and the best result kept.
    """
    from .optimize import fminsearch
    from .mle import neg_log_likelihood
    x, z, y = (np.asarray(a, float) for a in train)
    X = trend_matrix(x - x0, z, TREND_MODELS[model])
    Xc = X if positive_at is None else trend_matrix(np.asarray(positive_at[0], float) - x0, positive_at[1],
                                                    TREND_MODELS[model])
    dx, dz = lags(x, z)

    def fun(t):
        if np.min(Xc @ np.asarray(t[3:])) < 0:
            return 1e7
        return neg_log_likelihood(t, y, dx, dz, X, acf)
    best = (None, np.inf)
    for s in starts:
        t = np.asarray(s, float)
        for _ in range(n_rounds):
            t, f = fminsearch(fun, t)
        if f < best[1]:
            best = (t, f)
    return best


def validate(train, target, obs, theta, model, x0=0.0, acf="exponential", positive_at=None):
    """Predict the validation points with the CRF and with the trend alone.

    Returns a dict with RMSE, RMSRE and NPV of both predictions.
    """
    trend, mean, sd = crf_predict(theta, model, x0, train, target, acf)
    b, s_ls = least_squares_trend(model, x0, train, theta[3:], positive_at)
    ls = trend_matrix(np.asarray(target[0], float) - x0, target[1], TREND_MODELS[model]) @ b
    return dict(rmse_crf=rmse(obs, mean), rmsre_crf=rmsre(obs, mean), npv_crf=npv(obs, mean, sd),
                rmse_trend=rmse(obs, ls), rmsre_trend=rmsre(obs, ls), npv_trend=npv(obs, ls, s_ls))


def rmse(obs, pred):
    """Root mean squared error, Eq. (4.4a)."""
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(obs)) ** 2)))


def rmsre(obs, pred):
    """Root mean squared relative error, Eq. (4.4b)."""
    obs = np.asarray(obs, float)
    return float(np.sqrt(np.mean(((np.asarray(pred) - obs) / obs) ** 2)))


def npv(obs, pred, sd):
    """Normalised prediction variance, Eq. (4.4c); the ideal value is 1."""
    return float(np.mean(((np.asarray(obs) - np.asarray(pred)) / np.asarray(sd)) ** 2))

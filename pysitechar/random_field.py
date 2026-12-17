"""Autocorrelation functions and simulation of lognormal random fields.

Conventions used throughout the book
------------------------------------
* ``x`` is the horizontal coordinate and ``z`` the vertical coordinate (m).
* The property Y (e.g. N60, qc) is lognormal.  Its mean ``mu`` and standard
  deviation ``sigma`` are given in the original (not log) units; the
  autocorrelation function acts on ln Y.
* ``lx`` and ``lz`` are autocorrelation distances as defined in Eq. (2.2).
"""
import numpy as np

ACF_MODELS = ("exponential", "gaussian")


def _acf_name(acf):
    name = acf.lower()
    if name in ("exp", "exponential", "ellipsoidal", "ellipsoidal exponential"):
        return "exponential"
    if name in ("gau", "gaussian", "squared exponential", "sqexp"):
        return "gaussian"
    raise ValueError("acf must be 'exponential' or 'gaussian', got %r" % acf)


def lags(x, z):
    """Horizontal and vertical separation matrices (MATLAB CalLag.m)."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    return x[:, None] - x[None, :], z[:, None] - z[None, :]


def correlation(dx, dz, lx, lz, acf="exponential"):
    """Autocorrelation coefficient, Eq. (2.2a) or (2.2b).

    Parameters
    ----------
    dx, dz : array_like
        Horizontal and vertical separation distances.
    lx, lz : float
        Horizontal and vertical autocorrelation distances.
    acf : {'exponential', 'gaussian'}
    """
    if _acf_name(acf) == "exponential":
        return np.exp(-np.sqrt((dx / lx) ** 2 + (dz / lz) ** 2))
    return np.exp(-(dx / lx) ** 2 - (dz / lz) ** 2)


def lognormal_params(mean, sigma):
    """Mean and standard deviation of ln Y from those of Y."""
    s_ln = np.sqrt(np.log(1.0 + (sigma / mean) ** 2))
    m_ln = np.log(mean) - s_ln ** 2 / 2.0
    return m_ln, s_ln


def simulate_lognormal_field(x, z, mean, sigma, lx, lz, acf="exponential",
                             n_realisations=1, seed=None, standard_normals=None):
    """Simulate a stationary lognormal random field at given points.

    Uses Cholesky decomposition of the correlation matrix (MATLAB RFsim0711.m).

    Parameters
    ----------
    x, z : array_like
        Coordinates of the points (m).
    mean, sigma : float
        Mean and standard deviation of the property (original units).
    lx, lz : float
        Autocorrelation distances (m).
    acf : {'exponential', 'gaussian'}
    n_realisations : int
    seed : int or numpy.random.Generator, optional
        Random seed for reproducible results.
    standard_normals : ndarray, optional
        (n_points, n_realisations) independent standard normal numbers.  Pass
        the numbers exported from MATLAB (``randn``) to reproduce a MATLAB
        simulation exactly.

    Returns
    -------
    ndarray of shape (n_points, n_realisations)
    """
    dx, dz = lags(x, z)
    L = np.linalg.cholesky(correlation(dx, dz, lx, lz, acf))
    if standard_normals is None:
        rng = np.random.default_rng(seed)
        standard_normals = rng.standard_normal((len(dx), n_realisations))
    m_ln, s_ln = lognormal_params(mean, sigma)
    return np.exp(m_ln + s_ln * (L @ standard_normals))


def borehole_layout(x, z):
    """Coordinates of all data points for boreholes at ``x`` sampled at ``z``.

    Points are ordered borehole by borehole, as in the MATLAB code.

    Returns
    -------
    xs, zs : ndarray
    """
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    return np.repeat(x, len(z)), np.tile(z, len(x))

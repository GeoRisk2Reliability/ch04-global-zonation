"""pysitechar: probabilistic site characterisation with limited data.

Companion code for the book.  Chapter 2 functions are imported here.
"""
from .optimize import fminsearch
from .random_field import (correlation, lags, lognormal_params,
                           simulate_lognormal_field, borehole_layout)
from .mle import fit_mle, neg_log_likelihood, hessian_log, parse_trend, TREND_MODELS
from .layout import SCHEMES, SCHEME_DEPTHS, rmsre, layout_study, fit_realisations
from .resampling import (resample_fits, resampling_estimate, calibrate_resampling,
                         quantile_matlab, ResamplingEstimate)
from .stats import kendall_test, select_trend, bartlett_split_test, select_acf, residuals
from . import datasets

__version__ = "0.1.0"

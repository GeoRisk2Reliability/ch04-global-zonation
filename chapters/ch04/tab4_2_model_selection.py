"""Section 4.3.2 - choice of the trend and of the autocorrelation function (Table 4.2).

For all the data and for each zone of Section 4.3: BIC of the seven trend
models (Eqs 4.1a-g) with the exponential and the Gaussian ACF, and, for the
trend with the smallest BIC, the evidence of the two ACFs.  The evidence is
computed with a uniform prior on a box (lx in [0, wx], lz in [0, wz], sigma
in [0, ws], trend coefficients within +-w/2 of the MLE); the same box is used
for both ACFs, so the log Bayes factor ln[p(D | Exp) / p(D | Gau)] does not
depend on the box as long as it contains the likelihood.  Laplace
approximation; MCMC estimate (as the original MATLAB code) with --mcmc.

Needs the results of ex4_3_zonation.py.
Run:  python tab4_2_model_selection.py [--jobs 6] [--data sandstone siltstone spt] [--mcmc]
"""
import os
for _v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: the scripts run in parallel processes
import argparse
import pickle
import numpy as np
from multiprocessing import Pool

from pysitechar import datasets
from pysitechar.zonation import fit_trend
from pysitechar.mle import trend_matrix, TREND_MODELS, neg_log_likelihood
from pysitechar.random_field import lags
from pysitechar.evidence import laplace_log_evidence, mcmc_log_evidence
from ex4_3_zonation import SETS, run

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
NAMES = {"sandstone": "Sandstone", "siltstone": "Siltstone", "spt": "Sand (SPT)"}


def subsets(name):
    r = run(name, 1)
    d = datasets.load(SETS[name][0])
    out = [("all zones", np.ones(len(d), bool))]
    out += [("zone %d" % (k + 1), r.zone == k + 1) for k in range(r.n_zones)]
    return d, out


def one(args):
    name, label, mask, acf, model = args
    d = datasets.load(SETS[name][0])
    f = fit_trend(d.x.values[mask], d.z.values[mask], d.value.values[mask], model, acf=acf)
    return (name, label, acf, model), f


def nll_fun(d, mask, f):
    x, z, y = d.x.values[mask], d.z.values[mask], d.value.values[mask]
    X = trend_matrix(x - f.x0, z, TREND_MODELS[f.model])
    dx, dz = lags(x, z)
    return lambda t: neg_log_likelihood(t, y, dx, dz, X, f.acf)


def prior_widths(fits, d, mask):
    """Common box for both ACFs: 10 x the larger MLE of lx, lz and sigma, and
    20 standard errors (least squares) of each trend coefficient."""
    th = np.array([f.theta for f in fits])
    f0 = fits[0]
    x, z, y = d.x.values[mask], d.z.values[mask], d.value.values[mask]
    X = trend_matrix(x - f0.x0, z, TREND_MODELS[f0.model])
    s2 = np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], ddof=X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return np.r_[10 * th[:, :3].max(0), 20 * se]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--data", nargs="+", default=list(SETS))
    ap.add_argument("--mcmc", action="store_true")
    a = ap.parse_args()
    path = os.path.join(OUT, "model_selection.pkl")
    res = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            res = pickle.load(f)
    tasks = []
    for name in a.data:
        d, subs = subsets(name)
        for label, mask in subs:
            for acf in ("exponential", "gaussian"):
                for m in range(1, 8):
                    if (name, label, acf, m) not in res:
                        tasks.append((name, label, mask, acf, m))
    tasks.sort(key=lambda t: -t[2].sum())
    if tasks:
        if a.jobs > 1:
            with Pool(a.jobs) as pool:
                res.update(dict(pool.imap_unordered(one, tasks)))
        else:
            res.update(dict(map(one, tasks)))
        with open(path, "wb") as f:
            pickle.dump(res, f)
    lines = ["%-11s %-9s %-11s %s   best  ln BF(Exp/Gau) Laplace%s" % (
        "data", "subset", "ACF", "  ".join("Eq4.1%s " % c for c in "abcdefg"), "  MCMC" if a.mcmc else "")]
    for name in a.data:
        d, subs = subsets(name)
        for label, mask in subs:
            bic = {acf: [res[(name, label, acf, m)].bic for m in range(1, 8)] for acf in ("exponential", "gaussian")}
            best = int(np.argmin(bic["exponential"])) + 1
            fits = [res[(name, label, acf, best)] for acf in ("exponential", "gaussian")]
            w = prior_widths(fits, d, mask)
            lev = [laplace_log_evidence(nll_fun(d, mask, f), f.theta, w) for f in fits]
            extra = ""
            if a.mcmc:
                mc = [mcmc_log_evidence(nll_fun(d, mask, f), f.theta, w, n=100000, scale=2e-4, seed=1)[0]
                      for f in fits]
                extra = "  %.2f" % (mc[0] - mc[1])
            for acf in ("exponential", "gaussian"):
                lines.append("%-11s %-9s %-11s %s   %d     %s" % (
                    NAMES[name], label, acf, "  ".join("%8.2f" % b for b in bic[acf]),
                    int(np.argmin(bic[acf])) + 1, ("%.2f%s" % (lev[0] - lev[1], extra)) if acf == "exponential" else ""))
    with open(os.path.join(OUT, "model_selection_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

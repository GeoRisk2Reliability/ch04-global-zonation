"""Section 4.4.2 - effect of zonation on spatial prediction (cross-validation, Figure 4.8).

The SPT data of zone 1 (after removing the outliers, 166 points) are split
500 times into a validation group (17 points, 10%) and the rest.  The
validation points are predicted by the conditional random field (CRF) method
in two schemes:

  scheme 1 (zonation):    training data = the other 149 points of zone 1,
                          trend of zone 1 (Eq. 4.1f);
  scheme 2 (no zonation): training data = the other 234 points of both zones,
                          trend of all the data (Eq. 4.1c).

The validation groups are those of the original study
(pysitechar data 'spt_crossval_sets'); use --random to draw new ones.
Writes output/crossval.pkl, output/crossval_summary.txt and Figure 4.8.
About 3 hours on 6 cores for 500 experiments (results are cached).

Run:  python ex4_4_crossval.py [--jobs 6] [--n 500] [--random]
"""
import os
for _v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: the scripts run in parallel processes
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.crf import fit_for_prediction, validate
from pysitechar.plotting import use_book_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MODEL = {1: 6, 2: 3}                     # trend of zone 1 (Eq. 4.1f) and of all the data (Eq. 4.1c)


def data():
    d = datasets.load("spt_zonation")
    d = d[d.outlier_paper == 0]          # outliers of Section 4.4.1
    alld = d[["x", "z", "value"]].to_numpy(float)
    zone1 = d[d.zone_paper == 1][["x", "z", "value"]].to_numpy(float)
    return alld, zone1


def experiment(args):
    scheme, vali, alld, zone1, starts = args
    ve = zone1[vali]
    if scheme == 1:
        tr = np.delete(zone1, vali, axis=0)
    else:
        tr = np.delete(alld, vali, axis=0)       # zone 1 comes first, so the indices are the same
    train = (tr[:, 0], tr[:, 1], tr[:, 2])
    theta, nll = fit_for_prediction(train, MODEL[scheme], starts, positive_at=(zone1[:, 0], zone1[:, 1]),
                                    n_rounds=1 if scheme == 1 else 2)
    out = validate(train, (ve[:, 0], ve[:, 1]), ve[:, 2], theta, MODEL[scheme],
                   positive_at=(zone1[:, 0], zone1[:, 1]))
    out.update(scheme=scheme, lx=theta[0], lz=theta[1], sigma=theta[2])
    return out


def starting_values(alld, zone1):
    """MLE from all the data of each scheme, used (with other ACDs) as starts."""
    from pysitechar.zonation import fit_trend
    st = {}
    for scheme, d in ((1, zone1), (2, alld)):
        f = fit_trend(d[:, 0], d[:, 1], d[:, 2], MODEL[scheme], x_origin=0.0)
        t = f.theta
        st[scheme] = [t, np.r_[2, 2, t[2:]], np.r_[10, 1, t[2:]], np.r_[50, 5, t[2:]]]
    return st


def figure(res):
    use_book_style()
    fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.3))
    for ax, col, lab in zip(axs, ("rmse_crf", "rmsre_crf", "npv_crf"), ("(a) RMSE", "(b) RMSRE", "(c) NPV")):
        a1, a2 = res.loc[res.scheme == 1, col], res.loc[res.scheme == 2, col]
        hi = np.quantile(np.r_[a1, a2], 0.99) if col == "npv_crf" else max(a1.max(), a2.max())
        bins = np.linspace(min(a1.min(), a2.min()), hi, 18)
        ax.hist(a1, bins, density=False, weights=np.ones(len(a1)) / len(a1), histtype="step", color="k", lw=1.1,
                label="scheme 1 (zonation)")
        ax.hist(a2, bins, weights=np.ones(len(a2)) / len(a2), histtype="stepfilled", color="0.75", alpha=0.7,
                label="scheme 2 (no zonation)")
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_xlabel(lab[4:])
    axs[0].set_ylabel("Relative frequency")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "fig4_8_crossval.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--random", action="store_true", help="draw new validation groups (seed 4)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    alld, zone1 = data()
    if a.random:
        rng = np.random.default_rng(4)
        sets = np.array([np.sort(rng.choice(len(zone1), 17, replace=False)) for _ in range(a.n)])
    else:
        sets = datasets.load("spt_crossval_sets").to_numpy(int)[:a.n]
    path = os.path.join(OUT, "crossval%s.pkl" % ("_random" if a.random else ""))
    if os.path.exists(path):
        res = pd.read_pickle(path)
    else:
        starts = starting_values(alld, zone1)
        tasks = [(s, v, alld, zone1, starts[s]) for s in (1, 2) for v in sets]
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(a.jobs) as pool:
                out = list(pool.imap(experiment, tasks, chunksize=4))
        else:
            out = [experiment(t) for t in tasks]
        res = pd.DataFrame(out)
        res.to_pickle(path)
    lines = []
    for s, name in ((1, "scheme 1 (zonation)"), (2, "scheme 2 (no zonation)")):
        r = res[res.scheme == s]
        v = r.npv_crf
        lines.append("%s: mean RMSE %.2f, mean RMSRE %.3f, mean NPV %.2f, NPV in [0.7, 1.3] in %.0f%% of the "
                     "experiments; trend only: RMSE %.2f, RMSRE %.3f; mean lx %.2f m, lz %.2f m, sigma %.2f"
                     % (name, r.rmse_crf.mean(), r.rmsre_crf.mean(), v.mean(), 100 * np.mean((v > 0.7) & (v < 1.3)),
                        r.rmse_trend.mean(), r.rmsre_trend.mean(), r.lx.mean(), r.lz.mean(), r.sigma.mean()))
    with open(os.path.join(OUT, "crossval_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(res)


if __name__ == "__main__":
    main()

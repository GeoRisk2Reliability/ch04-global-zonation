"""Section 4.3.5 - uncertainty of the zone boundaries (Figure 4.6).

Two resampling schemes, both repeating the complete zonation (trend selection,
Bartlett tests, zonation index) on every data set:

* parametric bootstrap (default): data sets are simulated at the original data
  points from the fitted zones (trend, sigma, lx, lz of each zone with the
  exponential ACF, Section 4.3);
* subsampling: random subsets of 90% of the points (the check of the paper).

Needs the results of ex4_3_zonation.py.  Writes output/bootstrap_<data>_<method>.pkl,
output/bootstrap_summary.txt and Figure 4.6.

Run:  python ex4_3_bootstrap.py [--jobs 6] [--n 100] [--data sandstone siltstone] [--method parametric subsample]
"""
import os
for _v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: the scripts run in parallel processes
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.zonation import (simulate_zoned_field, zonation_replicates, random_subsets,
                                 boundary_frequencies)
from pysitechar.plotting import use_book_style
from ex4_3_zonation import SETS, run

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def replicates(name, method, n, jobs, acf="none"):
    path = os.path.join(OUT, "bootstrap_%s_%s_%s.pkl" % (name, method, acf))
    if os.path.exists(path):
        with open(path, "rb") as f:
            out = pickle.load(f)
        if len(out) >= n:
            return out[:n]
    data, nmin, _ = SETS[name]
    d = datasets.load(data)
    x, z, y = d.x.values, d.z.values, d.value.values
    if method == "parametric":
        fit = run(name, 1)
        Y = simulate_zoned_field(fit, x, z, n, seed=2026)
        out = zonation_replicates(x, z, Y=Y, n_jobs=jobs, min_points=nmin, acf=acf)
    else:
        subs = random_subsets(len(y), n, 0.9, seed=2026)
        out = zonation_replicates(x, z, subsets=subs, y=y, n_jobs=jobs, min_points=nmin, acf=acf)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n", type=int, default=200, help="number of parametric bootstrap data sets")
    ap.add_argument("--n-sub", type=int, default=100, help="number of 90%% subsets")
    ap.add_argument("--data", nargs="+", default=["sandstone", "siltstone"])
    ap.add_argument("--method", nargs="+", default=["parametric", "subsample"])
    ap.add_argument("--acf", default="none",
                    help="ACF of the zonation of each replicate; 'none' (default) gives the same zonation of the "
                         "original data as the exponential ACF (Section 4.3.4) and is about 10 times faster")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    use_book_style()
    lines, freq = [], {}
    for name in a.data:
        d = datasets.load(SETS[name][0])
        xx = np.unique(d.x.values)
        fit = run(name, 1)
        for method in a.method:
            res = replicates(name, method, a.n if method == "parametric" else a.n_sub, a.jobs, a.acf)
            gaps, nz, mids = boundary_frequencies(res, d.x.values)
            freq[(name, method)] = (gaps, nz, mids, fit)
            first = [int(np.searchsorted(xx, r.x_boundaries[0])) if r.n_zones > 1 else 0 for r in res]
            near = np.mean([abs(g - fit.ends[0]) <= 1 for g in first if g > 0])
            lines.append("%s, %s, %d data sets: number of zones %s; boundary between boreholes k and k+1 "
                         "(count): %s; same boundary as the data (after borehole %d) in %.0f%%, within one "
                         "borehole in %.0f%%" % (name, method, len(res), nz, gaps, fit.ends[0],
                                                 100 * np.mean(np.array(first) == fit.ends[0]), 100 * near))
    with open(os.path.join(OUT, "bootstrap_summary.txt"), "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # Figure 4.6: probability of a boundary in each gap between boreholes
    names = [n for n in a.data]
    fig, axs = plt.subplots(len(names), 1, figsize=(6.0, 1.75 * len(names) + 0.4), squeeze=False)
    for ax, name in zip(axs[:, 0], names):
        lo, hi = 1e9, 0
        for k, method in enumerate(a.method):
            if (name, method) not in freq:
                continue
            gaps, nz, mids, fit = freq[(name, method)]
            nrep = sum(nz.values())
            g = np.array(list(gaps.keys()))
            p = np.array(list(gaps.values())) / nrep
            lo, hi = min(lo, g.min()), max(hi, g.max())
            ax.bar(g + (k - 0.5) * 0.38, p, width=0.38, color=("k", "0.65")[k], zorder=2,
                   label={"parametric": "parametric bootstrap", "subsample": "90% subsets"}[method])
        e = fit.ends[0]
        ax.plot([e], [1.04], "v", color="k", ms=6, clip_on=False, zorder=3, label="boundary from the data")
        alt = os.path.join(OUT, "zonation_%s_none.pkl" % name)       # zonation without correlation (Section 4.3.4)
        if os.path.exists(alt):
            with open(alt, "rb") as f:
                e2 = pickle.load(f).ends[0]
            if e2 != e:
                ax.plot([e2], [1.04], "v", color="k", mfc="white", ms=6, clip_on=False, zorder=3,
                        label="boundary from the data, no correlation")
        ax.set_ylim(0, 1.1)
        ax.set_xlim(lo - 1, hi + 1)
        ax.set_xticks(range(int(lo) - 1, int(hi) + 2))
        ax.set_ylabel("Frequency")
        ax.set_title("(%s) %s" % ("abc"[names.index(name)], {"sandstone": "Sandstone", "siltstone": "Siltstone",
                                                             "spt": "SPT, sand"}[name]), fontsize=9, loc="left")
    axs[-1, 0].set_xlabel("Boundary between boreholes $k$ and $k$ + 1 (boreholes of each data set, ordered by $x$)")
    hs, ls = {}, {}
    for ax in axs[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    fig.legend(list(hs.values()), list(hs.keys()), loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (1.75 * len(names) + 0.4)))
    fig.savefig(os.path.join(OUT, "fig4_6_bootstrap.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

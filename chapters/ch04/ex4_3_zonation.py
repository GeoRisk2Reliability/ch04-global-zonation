"""Section 4.3 - zonation of the UCS (sandstone, siltstone) and SPT data.

Runs the improved global zonation method with the default settings of
pysitechar (starting values of Section 4.1.2) and writes

* output/zonation_<data>.pkl   - ZonationResult objects
* output/zonation_summary.txt  - boundaries, trend models, SDs, ZI of every round
* Figure 4.4 (zonation index of every candidate boundary) and
* Figure 4.5 (data of each zone against elevation).

The SPT run takes about an hour on 6 cores; the results are cached in the
pickle files (delete them to recompute).

Run:  python ex4_3_zonation.py [--jobs 6] [--data sandstone siltstone spt]
"""
import os
for _v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: the scripts run in parallel processes
import argparse
import pickle
import time
import numpy as np
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.zonation import global_zonation
from pysitechar.plotting import use_book_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
SETS = {"sandstone": ("ucs_sandstone", 12, "UCS (MPa)"),
        "siltstone": ("ucs_siltstone", 12, "UCS (MPa)"),
        "spt": ("spt_zonation", 50, "$N_{60}$")}


def load_cache(name):
    """Trend selections already computed for subsets of a data set (saves time in reruns)."""
    path = os.path.join(OUT, "cache_%s.pkl" % name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def save_cache(name, cache):
    with open(os.path.join(OUT, "cache_%s.pkl" % name), "wb") as f:
        pickle.dump(cache, f)


def run(name, jobs, nmin=None):
    data, nmin0, _ = SETS[name]
    nmin = nmin or nmin0
    path = os.path.join(OUT, "zonation_%s_n%d.pkl" % (name, nmin))
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    d = datasets.load(data)
    cache = load_cache(name)
    t0 = time.time()
    r = global_zonation(d.x.values, d.z.values, d.value.values, min_points=nmin, n_jobs=jobs, verbose=True,
                        cache=cache)
    r.run_time = time.time() - t0
    save_cache(name, cache)
    with open(path, "wb") as f:
        pickle.dump(r, f)
    return r


def summary_lines(name, r, d):
    lines = ["==== %s (n = %d, %d boreholes, min %d points per zone)"
             % (name, len(d), d.x.nunique(), SETS[name][1]), r.summary()]
    for k, s in enumerate(r.selections):
        f = s.best
        lines.append("  zone %d MLE: lx %.3g m, lz %.3g m, sigma %.3f, trend coefficients %s (x origin %.3f m)"
                     % (k + 1, f.theta[0], f.theta[1], f.theta[2], np.array2string(f.beta, precision=4), f.x0))
        lines.append("         BIC of models 1-7: %s" % " ".join("%.2f" % b for b in s.bic_table().values()))
    lines.append("  all data: BIC %s" % " ".join("%.2f" % b for b in r.all_data.bic_table().values()))
    for k, rnd in enumerate(r.rounds):
        lines.append("  round %d: max ZI %.5f at the boundary after borehole %s (x = %s m)" % (
            k + 1, rnd.zi_max, rnd.ends[rnd.best] if rnd.best is not None else "-",
            "%.1f" % rnd.x[rnd.best] if rnd.best is not None else "-"))
    return lines


def fig_zi(results):
    fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.3))
    for ax, (name, r), t in zip(axs, results.items(), ("(a) Sandstone", "(b) Siltstone", "(c) SPT, sand")):
        for k, (rnd, mk) in enumerate(zip(r.rounds[:2], ("o-", "s--"))):
            zi = np.where(rnd.eligible, rnd.zi, np.nan)
            ax.plot(rnd.x, zi, mk, ms=3, lw=0.8, color="k" if k == 0 else "0.5", mfc="white",
                    label="round %d" % (k + 1))
        for xb in r.x_boundaries:
            ax.axvline(xb, color="k", ls=":", lw=0.9, label="selected boundary")
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_xlabel("Boundary position $x$ (m)")
    axs[0].set_ylabel("Zonation index $ZI$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(OUT, "fig4_4_zonation_index.png"), dpi=300)
    plt.close(fig)


def fig_zones(results):
    fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.8))
    for ax, (name, r), t in zip(axs, results.items(), ("(a) Sandstone", "(b) Siltstone", "(c) SPT, sand")):
        d = datasets.load(SETS[name][0])
        for zone, (mk, fc) in zip((1, 2, 3, 4), (("o", "white"), ("^", "0.55"), ("s", "0.85"), ("D", "k"))):
            m = r.zone == zone
            if m.any():
                ax.plot(d.value[m], d.z[m], mk, ms=3, mfc=fc, mec="k", mew=0.6, label="zone %d" % zone)
        ax.set_xlabel(SETS[name][2])
        ax.set_title(t, fontsize=9, loc="left")
    axs[0].set_ylabel("Elevation $z$ (m)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "fig4_5_zones.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--data", nargs="+", default=list(SETS))
    a = ap.parse_args()
    use_book_style()
    os.makedirs(OUT, exist_ok=True)
    results, lines = {}, []
    for name in a.data:
        results[name] = run(name, a.jobs)
        lines += summary_lines(name, results[name], datasets.load(SETS[name][0]))
    # sensitivity to the minimum number of points per zone (rock data, Section 4.3.3)
    for name in ("sandstone", "siltstone"):
        if name in a.data:
            for nmin in (15, 18):
                r = run(name, a.jobs, nmin)
                lines.append("%s, min %d points per zone: %d zones, ends %s, trend models %s, max ZI %s"
                             % (name, nmin, r.n_zones, r.ends, [s.model for s in r.selections],
                                np.round(r.zi, 4)))
    with open(os.path.join(OUT, "zonation_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if len(results) == 3:
        fig_zi(results)
        fig_zones(results)


if __name__ == "__main__":
    main()

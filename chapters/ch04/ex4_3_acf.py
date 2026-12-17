"""Section 4.3.4 - effect of the autocorrelation model on the zonation (Table 4.4).

Repeats the zonation of Section 4.3 with the Gaussian ACF (Eq. 2.2b) and with
no spatial correlation (independent residuals, as in Gill's original method),
and compares boundaries, trend models, standard deviations, zonation index and
run time with the exponential ACF (results of ex4_3_zonation.py).

Run:  python ex4_3_acf.py [--jobs 6] [--data sandstone siltstone spt]
"""
import os
for _v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: the scripts run in parallel processes
import argparse
import pickle
import time
import numpy as np

from pysitechar import datasets
from pysitechar.zonation import global_zonation
from ex4_3_zonation import SETS, run

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def zonation_acf(name, acf, jobs):
    path = os.path.join(OUT, "zonation_%s_%s.pkl" % (name, acf))
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    data, nmin, _ = SETS[name]
    d = datasets.load(data)
    t0 = time.time()
    r = global_zonation(d.x.values, d.z.values, d.value.values, min_points=nmin, n_jobs=jobs, acf=acf)
    r.run_time = time.time() - t0
    with open(path, "wb") as f:
        pickle.dump(r, f)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--data", nargs="+", default=list(SETS))
    a = ap.parse_args()
    lines = ["data       ACF          zones  boundary after borehole(s)  x (m)            trend models  "
             "SD of residuals        max ZI    time (s)"]
    for name in a.data:
        d = datasets.load(SETS[name][0])
        results = {"exponential": run(name, a.jobs)}
        for acf in ("gaussian", "none"):
            results[acf] = zonation_acf(name, acf, a.jobs)
        for acf, r in results.items():
            lines.append("%-10s %-12s %3d    %-26s  %-16s %-13s %-22s %s  %s" % (
                name, acf, r.n_zones, r.ends[:-1], np.round(r.x_boundaries, 1).tolist(),
                [s.model for s in r.selections], [round(s.sd, 2) for s in r.selections],
                np.round(r.zi, 4).tolist(), "%.0f" % getattr(r, "run_time", np.nan)))
    with open(os.path.join(OUT, "acf_effect_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Section 4.4.1 - outliers of the SPT data by least trimmed squares (Figure 4.7).

In each zone the trend selected by the zonation (zone 1: Eq. 4.1f, zone 2:
Eq. 4.1e) is fitted by LTS regression (h = 75% of the points), and points
whose standardised residual of the reweighted fit exceeds 2.5 are outliers.

Run:  python ex4_4_outliers.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.mle import trend_matrix, TREND_MODELS
from pysitechar.outliers import lts_regression
from pysitechar.plotting import use_book_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
ZONE_MODEL = {1: 6, 2: 5}


def main():
    use_book_style()
    os.makedirs(OUT, exist_ok=True)
    d = datasets.load("spt_zonation")
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0), sharey=True)
    lines = []
    for ax, zone in zip(axs, (1, 2)):
        s = d[d.zone_paper == zone]
        X = trend_matrix(s.x.values, s.z.values, TREND_MODELS[ZONE_MODEL[zone]])
        r = lts_regression(X, s.value.values, seed=0)
        sr = r.residuals / r.scale
        out = r.outlier
        ax.axvspan(-2.5, 2.5, color="0.92", zorder=0, label="|residual| $\leq$ 2.5")
        ax.plot(sr[~out], s.z.values[~out], "o", ms=3, mfc="white", mec="k", mew=0.6, label="inlier")
        ax.plot(sr[out], s.z.values[out], "o", ms=4, mfc="k", mec="k", label="outlier")
        ax.set_xlabel("Standardised LTS residual")
        ax.set_title("(%s) Zone %d (Eq. 4.1%s)" % ("ab"[zone - 1], zone, "fe"[zone - 1]), fontsize=9, loc="left")
        lines.append("zone %d: %d points, h = %d, scale %.3f, outliers (row in zone, N60): %s"
                     % (zone, len(s), r.h, r.scale,
                        ", ".join("%d (%.1f)" % (k + 1, s.value.values[k]) for k in np.flatnonzero(out))))
    axs[0].set_ylabel("Elevation $z$ (m)")
    axs[0].set_xlim(-4.2, 4.2)
    axs[1].set_xlim(-4.2, 4.2)
    axs[1].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_7_outliers.png"), dpi=300)
    plt.close(fig)
    with open(os.path.join(OUT, "outliers_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

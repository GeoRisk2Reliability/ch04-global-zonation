"""Figure 4.3 - the UCS and SPT data: plan views and data locations on the sections.

(a) plan view of the 36 boreholes with rock data and the projection line;
(b) UCS data of sandstone and siltstone (projection distance, elevation) and the
    zone boundaries found in Section 4.3;
(c) plan view of the 38 boreholes with SPT data in sand of the Old Alluvium;
(d) SPT N60 data locations and the zone boundary.

Run:  python fig4_3_data.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.plotting import use_book_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def boundary_x(d):
    """x of the boundary between zone 1 and zone 2 (half way between boreholes)."""
    return 0.5 * (d.loc[d.zone_paper == 1, "x"].max() + d.loc[d.zone_paper == 2, "x"].min())


def plan(ax, b, label):
    E, N = b.easting.values, b.northing.values
    k, c = np.polyfit(E, N, 1)                       # projection line (least squares, as the MATLAB code)
    e = np.array([E.min() - 100, E.max() + 100])
    ax.plot(e / 1000, (k * e + c) / 1000, "-", color="0.55", lw=0.8, label="projection line")
    ax.plot(E / 1000, N / 1000, "o", ms=3.5, mfc="white", mec="k", mew=0.8, label=label)
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)


def main():
    use_book_style()
    os.makedirs(OUT, exist_ok=True)
    sand, silt = datasets.load("ucs_sandstone"), datasets.load("ucs_siltstone")
    spt = datasets.load("spt_zonation")
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.2), gridspec_kw=dict(width_ratios=[1, 1.45]))
    plan(axs[0, 0], datasets.load("boreholes_rock"), "borehole (rock)")
    ax = axs[0, 1]
    ax.plot(sand.x, sand.z, "o", ms=3.5, mfc="white", mec="k", mew=0.8, label="sandstone UCS")
    ax.plot(silt.x, silt.z, "^", ms=3.8, mfc="0.6", mec="k", mew=0.6, label="siltstone UCS")
    for d, ls, txt in ((sand, "--", "sandstone"), (silt, ":", "siltstone")):
        xb = boundary_x(d)
        ax.plot([xb, xb], [-46, 12], color="k", ls=ls, lw=0.9, label="%s boundary" % txt)
    ax.set_xlabel("Projection distance $x$ (m)")
    ax.set_ylabel("Elevation $z$ (m)")
    ax.set_ylim(-46, 30)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=False)
    plan(axs[1, 0], datasets.load("boreholes_spt"), "borehole (SPT)")
    ax = axs[1, 1]
    ax.plot(spt.x, spt.z, "o", ms=2.8, mfc="white", mec="k", mew=0.6, label="SPT $N_{60}$, sand")
    ax.plot([boundary_x(spt)] * 2, [-58, 2.5], color="k", ls="--", lw=0.9, label="zone boundary")
    ax.set_xlabel("Projection distance $x$ (m)")
    ax.set_ylabel("Elevation $z$ (m)")
    ax.set_ylim(-58, 8)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=False)
    for ax, t in zip(axs.flat, "abcd"):
        ax.set_title("(%s)" % t, fontsize=9, loc="left")
    fig.tight_layout()
    path = os.path.join(OUT, "fig4_3_data.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()

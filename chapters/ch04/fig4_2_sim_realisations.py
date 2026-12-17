"""Figure 4.2 - two simulated realisations of case 1 (Section 4.2).

(a) realisation 15: the boundary is found between boreholes 5 and 6 (correct);
(b) realisation 14: the boundary is found between boreholes 8 and 9.
The realisations are those of the original study (pysitechar data
'sim_zonation_case1').

Run:  python fig4_2_sim_realisations.py
"""
import os
import matplotlib.pyplot as plt

from pysitechar import datasets
from pysitechar.plotting import use_book_style

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def main():
    use_book_style()
    os.makedirs(OUT, exist_ok=True)
    d = datasets.load("sim_zonation_case1")
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.9), sharey=True)
    for ax, r, t in zip(axs, (15, 14), ("(a) Realisation 15", "(b) Realisation 14")):
        z1 = d.x < 45
        ax.plot(d.loc[z1, "r%d" % r], d.loc[z1, "z"], "o", ms=3.5, mfc="white", mec="k", mew=0.8,
                label="zone 1 (boreholes 1-5)")
        ax.plot(d.loc[~z1, "r%d" % r], d.loc[~z1, "z"], "x", ms=4, color="0.35", mew=0.9,
                label="zone 2 (boreholes 6-10)")
        ax.set_xlabel("Simulated property value")
        ax.set_title(t, fontsize=9, loc="left")
    axs[0].set_ylabel("$z$ (m)")
    axs[0].set_ylim(0, 20)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = os.path.join(OUT, "fig4_2_sim_realisations.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()

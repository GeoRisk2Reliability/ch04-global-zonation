"""Figure 4.1 - flowchart of the improved global zonation method.

Compact one-row layout (as Figure 3.5): five steps in a row, 6 in wide (the
text width), with the loop from step 5 back to step 2 drawn underneath.

Run:  python fig4_1_flowchart.py
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

STEPS = [
    ("1  Prepare",
     "Project boreholes\non a line; one\nformation and\nmaterial; fit\nEqs 4.1a-g to all\ndata (BIC)"),
    ("2  Candidates",
     "Boundaries half\nway between\nboreholes with\n$\\geq n_{min}$ points\non each side"),
    ("3  Screen",
     "Fit both new zones;\nkeep a candidate\nonly if neighbouring\nzones differ in\ntrend form or\nvariance (Bartlett)"),
    ("4  Best candidate",
     "Compute $ZI$\n(Eqs 4.4a-c) for\neach candidate;\nkeep the largest,\n$ZI_{max,r}$"),
    ("5  Accept?",
     "$ZI_{max,r} > ZI_{max,r-1}$:\ninsert boundary,\nnext round;\notherwise stop"),
]
TITLE_FS, BODY_FS = 8.3, 7.6
W, H = 6.0, 1.26
ARROW, LOOP_H = 0.11, 0.22


def main():
    from pysitechar.plotting import use_book_style
    use_book_style()
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    box_h = H - LOOP_H - 0.04
    y0 = LOOP_H
    cy = y0 + box_h / 2
    n = len(STEPS)
    box_w = (W - 0.02 - (n - 1) * ARROW) / n
    xs = []
    x = 0.01
    for k, (title, body) in enumerate(STEPS):
        ax.add_patch(FancyBboxPatch((x, y0), box_w, box_h, boxstyle="square,pad=0", fc="#F2F2F0", ec="k", lw=0.9))
        ax.text(x + box_w / 2, y0 + box_h - 0.1, title, ha="center", va="center", fontsize=TITLE_FS,
                fontweight="bold")
        ax.text(x + box_w / 2, y0 + box_h - 0.2, body, ha="center", va="top", fontsize=BODY_FS, linespacing=1.22)
        xs.append(x)
        x += box_w
        if k < n - 1:
            ax.annotate("", xy=(x + ARROW, cy), xytext=(x, cy),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k", shrinkA=0, shrinkB=0, mutation_scale=8))
            x += ARROW
    # loop: from the bottom of step 5 back to the bottom of step 2
    xa, xb, yl = xs[4] + box_w / 2, xs[1] + box_w / 2, 0.09
    ax.plot([xa, xa, xb], [y0, yl, yl], color="k", lw=0.9)
    ax.annotate("", xy=(xb, y0), xytext=(xb, yl),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k", shrinkA=0, shrinkB=0, mutation_scale=8))
    ax.text((xa + xb) / 2, yl + 0.015, "boundary inserted: repeat with the new zones", ha="center", va="bottom",
            fontsize=BODY_FS)
    path = os.path.join(OUT, "fig4_1_flowchart.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", path, "(%.2f x %.2f in)" % (W, H))


if __name__ == "__main__":
    main()

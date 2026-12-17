"""Consistent figure style for the book (print friendly)."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# categorical colours in fixed order (validated reference palette)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "*"]
HATCHES = [None, "///", "\\\\\\", "..."]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e3e2de"


def use_book_style():
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 10,
        "axes.titlesize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def histogram(ax, data, bins, color_index=0, label=None, relative=True, stats=True, pos=(0.97, 0.95)):
    """Relative-frequency histogram with mean and COV annotation."""
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    w = np.full(data.size, 1.0 / data.size) if relative else None
    m, cov = np.mean(data), np.std(data, ddof=1) / np.mean(data)
    if label and stats:               # statistics go in the legend, away from the bars
        label = "%s (mean %.2f, COV %.2f)" % (label, m, cov)
    ax.hist(data, bins=bins, weights=w, color=COLORS[color_index], alpha=0.85 if color_index == 0 else 0.6,
            edgecolor="white", linewidth=0.8, hatch=HATCHES[color_index % 4], label=label)
    if stats and not label:
        m, cov = np.mean(data), np.std(data, ddof=1) / np.mean(data)
        ax.text(pos[0], pos[1] - 0.12 * color_index, "%sMean = %.2f, COV = %.2f"
                % ((label + ": ") if label else "", m, cov),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_ylabel("Relative frequency" if relative else "Frequency")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)

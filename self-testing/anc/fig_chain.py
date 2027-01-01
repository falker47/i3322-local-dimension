"""Draws Figure 1, fig_chain.pdf, and Figure 2, fig_loss.pdf. Floating point. Needs numpy, scipy, matplotlib and
chains.py; 20 seconds."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chains import C, IS, best_chain, leading_term

BLUE, ORANGE, VIOLET, GREEN = "#257de0", "#f47230", "#4a3aa7", "#008300"
GREY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e4e4e4"
HERE = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "cmr10",
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
    }
)


def infinite_chain():
    """the vertices and edges with the signs of Z_A and Z_B, the labels, and the weights"""
    fig = plt.figure(figsize=(6.1, 3.35))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.15, 1, 0.9], left=0.1, right=0.99, bottom=0.11, top=0.99, hspace=0.1)
    chain, labels, weights = (fig.add_subplot(g) for g in grid)
    # The chain with 301 vertices differs from the infinite one by much less than the size of the marks.
    _, c, y2 = best_chain(301, -1)
    j = np.arange(-6, 9)  # the vertex j is the vertex j+150 of the finite chain; c[r] belongs to the edge r, r+1
    label = c[j + 150]
    color = [ORANGE if n % 2 else BLUE for n in j]  # of the edge between j and j+1: Bob's if j is odd

    for n, col in zip(j[:-1], color):
        chain.plot([n, n + 1], [0, 0], color=col, lw=2.2, solid_capstyle="butt", zorder=1)
        chain.text(n + 0.5, 0.28, "B" if n % 2 else "A", color=col, ha="center", va="bottom")
    chain.plot([-6.6, -6.4, 8.4, 8.6], [0, 0, 0, 0], ".", ms=2, color=INK2)  # the chain goes on
    chain.plot(j, 0 * j, "o", ms=5.5, color=INK, zorder=2)
    for n in j:  # the eigenvalues of Z_A and Z_B at the vertex n, (4)
        before, after = c[n + 149], c[n + 150]
        for y, z in zip((-0.85, -1.55), (before, after) if n % 2 else (-after, -before)):
            chain.text(n, y, "$+$" if z > 0 else "$-$", color=INK, ha="center", va="center")
    for y, name in (-0.85, "$Z_A$"), (-1.55, "$Z_B$"):
        chain.text(-6.9, y, name, color=INK, ha="right", va="center")
    chain.annotate(
        "centre",
        (1, 0.1),
        (1, 1.15),
        color=INK,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": INK2, "shrinkB": 3},
    )
    chain.set(ylim=(-1.9, 1.75))
    chain.axis("off")

    for v in (C, -C):
        labels.axhline(v, color=INK2, lw=0.8, dashes=(6, 4), zorder=1)
    labels.text(8.55, C - 0.12, "$C$", color=INK2, ha="right", va="top")
    labels.text(-6.55, -C + 0.1, "$-C$", color=INK2, ha="left", va="bottom")
    labels.scatter(j[:-1] + 0.5, label[:-1], s=18, color=color[:-1], zorder=3)
    labels.set(ylim=(-1.15, 1.15), yticks=[-1, 0, 1], xticks=[])
    labels.text(8.55, 0.1, "labels $c_j$", color=INK, ha="right", va="center")
    weights.bar(j, y2[j + 149], width=0.55, color=GREY)
    weights.set(ylim=(0, 0.069), yticks=[0, 0.05], yticklabels=["$0$", "$0.05$"], xticks=j[1::2], xlabel="vertex $j$")
    weights.xaxis.labelpad = 1
    weights.text(8.55, 0.064, "weights $y_j^2$", color=INK, ha="right", va="top")
    for ax in chain, labels, weights:
        ax.set_xlim(-6.8, 8.8)
    fig.savefig(HERE / "fig_chain.pdf")


def finite_chains():
    """the losses of the best finite chains of the two kinds and the leading term"""
    fig, ax = plt.subplots(figsize=(4.1, 2.55))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.145, top=0.98)
    k = range(12, 131)
    gap = {end: [IS - best_chain(n, end)[0] for n in k] for end in (0, -1)}
    ax.set_yscale("log")
    ax.plot(k, gap[0], color=GREEN, lw=1.6)
    ax.plot(k, gap[-1], color=VIOLET, lw=1.6)
    ax.plot(k, [leading_term(n) for n in k], color=INK2, lw=0.9, dashes=(6, 4), zorder=2.5)
    ax.set(xlim=(10, 132), ylim=(1e-7, 2e-3), xticks=[12, 40, 80, 120])
    ax.set_xlabel("number $k$ of vertices", labelpad=1)
    ax.grid(True)
    ax.minorticks_off()
    ax.text(14, 6e-6, "second kind", color=INK, ha="left", va="top")
    line = {"arrowstyle": "-", "shrinkB": 2}
    ax.annotate(
        "first kind",
        (50, gap[-1][k.index(50)]),
        (66, 2.6e-4),
        color=INK,
        ha="left",
        arrowprops={**line, "color": VIOLET, "lw": 0.9},
    )
    ax.text(30.5, 1.3e-4, r"$c\,\rho^k$", color=INK2, ha="center", va="center")
    ax.annotate(
        "$k=80$",
        (80, gap[-1][k.index(80)]),
        (92, 3.2e-5),
        color=INK,
        ha="left",
        arrowprops={**line, "color": INK2, "lw": 0.6},
    )
    fig.savefig(HERE / "fig_loss.pdf")


if __name__ == "__main__":
    infinite_chain()
    finite_chains()

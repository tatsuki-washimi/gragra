"""Figure: discretized sphere and cuboid vs GraGra closed forms.

Result class: new computation with v0.2.0. Reads data/results/validation_static.npz only.
"""
from pathlib import Path

import matplotlib.ticker as ticker
import numpy as np

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "results" / "validation_static.npz"
LABELS = (r"$\Phi$", r"$\mathbf{a}$", r"$\boldsymbol{\Gamma}$")
MARKERS = ("o", "s", "^")


def panel(ax, spacing, errors, length, title, target_labels):
    for t, (ls, tl) in enumerate(zip(("-", "--"), target_labels)):
        for q in range(3):
            ax.loglog(length / spacing, errors[:, t, q], ls, marker=MARKERS[q], ms=3,
                      color=f"C{q}", label=f"{LABELS[q]}, {tl}")
    ax.set_title(title)
    ax.set_xlabel(r"cells per reference length ($L/h$)")


def main():
    d = np.load(INPUT)
    fig, axes = ps.figure(ps.WIDTH_DOUBLE, aspect=0.38, ncols=2)
    panel(axes[0], d["sphere_spacing_m"], d["sphere_errors"], 1.0,
          r"(a) Uniform sphere, $L = R = 1$ m", (r"$r = 2.75R$", r"$r = 1.2R$"))
    panel(axes[1], d["cuboid_spacing_m"], d["cuboid_errors"], 2.0,
          r"(b) Uniform cuboid $2\times3\times4$ m, $L = 2$ m", ("far", "near"))
    x = 2.0 / d["cuboid_spacing_m"]
    ref = 0.2 * d["cuboid_errors"][0, 0, 0] * (x / x[0]) ** -4  # offset below the data for visibility
    axes[1].loglog(x, ref, ":", color="0.4", label=r"$\propto h^{4}$")
    axes[0].set_ylabel("relative error")
    for ax, sp, ln in ((axes[0], d["sphere_spacing_m"], 1.0), (axes[1], d["cuboid_spacing_m"], 2.0)):
        ticks = np.round(ln / sp).astype(int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.legend(fontsize=6, ncol=2)
    meta = {
        "result_class": "new computation with v0.2.0",
        "plotter": "scripts/plotting/plot_validation_static.py",
        "inputs": ["data/results/validation_static.npz"],
        "generator": "scripts/simulations/validation_static.py",
    }
    print(ps.save(fig, "fig_validation_static", meta=meta))


if __name__ == "__main__":
    main()

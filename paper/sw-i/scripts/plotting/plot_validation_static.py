"""Figure: discretized sphere and cuboid vs GraGra closed forms.

Result class: new computation with v0.2.0. Reads data/results/validation_static.npz only.

Layout (readability revision): two stacked panels drawn WIDTH_SINGLE wide like Fig. 8,
sharing the L/h axis (labelled on the bottom panel only) and the y label, with one
legend for the figure: colour and marker give the quantity, line style the target.
"""
from pathlib import Path

import matplotlib.ticker as ticker
import numpy as np
from matplotlib.lines import Line2D

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "results" / "validation_static.npz"
LABELS = (r"$\Phi$", r"$\mathbf{a}$", r"$\boldsymbol{\Gamma}$")
MARKERS = ("o", "s", "^")
STYLES = ("-", "--")  # far target (solid), near target (dashed), as in the caption


def panel(ax, spacing, errors, length):
    for t, ls in enumerate(STYLES):
        for q in range(3):
            ax.loglog(length / spacing, errors[:, t, q], ls, marker=MARKERS[q], ms=3.5,
                      color=f"C{q}")


def legend_handles():
    quantities = [Line2D([], [], color=f"C{q}", marker=MARKERS[q], ms=3.5, label=LABELS[q])
                  for q in range(3)]
    targets = [Line2D([], [], color="0.15", ls="-", label="far target"),
               Line2D([], [], color="0.15", ls="--", label="near target"),
               Line2D([], [], color="0.4", ls=":", label=r"$\propto h^{4}$")]
    # fig.legend fills columns first: interleave so that row 1 lists the quantities.
    return [h for pair in zip(quantities, targets) for h in pair]


def main():
    d = np.load(INPUT)
    fig, axes = ps.figure(ps.WIDTH_SINGLE, aspect=1.02, nrows=2, sharex=True,
                          layout="constrained")
    panel(axes[0], d["sphere_spacing_m"], d["sphere_errors"], 1.0)
    panel(axes[1], d["cuboid_spacing_m"], d["cuboid_errors"], 2.0)
    x = 2.0 / d["cuboid_spacing_m"]
    ref = 0.2 * d["cuboid_errors"][0, 0, 0] * (x / x[0]) ** -4  # offset below the data for visibility
    axes[1].loglog(x, ref, ":", color="0.4")
    ps.panel_tag(axes[0], r"(a) uniform sphere, $L = R = 1$ m", x=0.98, ha="right", fontsize=8)
    ps.panel_tag(axes[1], "(b) uniform cuboid $2\\times3\\times4$ m,\n$L = 2$ m",
                 x=0.98, ha="right", fontsize=8)
    ticks = np.unique(np.concatenate([np.round(1.0 / d["sphere_spacing_m"]),
                                      np.round(2.0 / d["cuboid_spacing_m"])])).astype(int)
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([str(t) for t in ticks])
    axes[1].xaxis.set_minor_formatter(ticker.NullFormatter())
    axes[1].set_xlim(ticks[0] / 1.12, ticks[-1] * 1.12)
    axes[1].set_xlabel(r"cells per reference length ($L/h$)")
    axes[1].yaxis.set_major_locator(ticker.LogLocator(numticks=7))
    fig.supylabel("relative error", fontsize=9)
    fig.legend(handles=legend_handles(), loc="outside upper center", ncol=3, fontsize=7.5,
               columnspacing=1.2, handlelength=2.4)
    meta = {
        "result_class": "new computation with v0.2.0",
        "plotter": "scripts/plotting/plot_validation_static.py",
        "inputs": ["data/results/validation_static.npz"],
        "generator": "scripts/simulations/validation_static.py",
        "units": "dimensionless relative errors; L/h dimensionless",
    }
    print(ps.save(fig, "fig_validation_static", meta=meta))


if __name__ == "__main__":
    main()

"""Figure: GraGra's calculation pipeline and surrounding layers (schematic, no data).

Result class: schematic. Content follows the public v0.2.0 documentation
(docs_site/docs/concepts/model-and-scope.md, guide/model-and-method-catalogue.md,
guide/numerical-methods.md, guide/backends.md, guide/source-diagnostics.md,
external/hdf5-fields.md, api/wave456.md): Source -> Geometry -> Integrator ->
Observable, with G applied in the observable layer (G^1 for first-order observables,
G^2 for PSD/CSD); the analytic layer (a separate path), the
result/record layer and the diagnostics are shown on the right; inputs that GraGra does
not generate itself and detector-level steps are shown on the left (dashed).

Layout (readability revision): the pipeline runs top to bottom in the middle column so
that each box is wide enough for printed text. The figure is drawn at \\textwidth
(coordinates in mm), so the font sizes below are the printed sizes. Box contents and
connections are those of the previous horizontal layout; only line breaks changed.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import paper_style as ps

BOXES = [
    ("Source", "point masses; signed/complex\nweighted points; density and\n"
               "displacement grids; tetra/hex\nfields; rigid-motion poses;\nfixed-mesh series"),
    ("Geometry", "spheres, cuboids, cylinders,\nshells, meshes → elements\n"
                 "$\\delta m_j=\\delta\\rho\\,\\Delta V_j$, $\\sigma\\,\\Delta S_j$,\n"
                 "dipoles $m_j\\boldsymbol{\\xi}_j$"),
    ("Integrator", "G-free sums $\\Sigma_j w_j K(\\mathbf{x},\\mathbf{x}_j)$;\n"
                   "parametric contraction;\nchunks and streamed blocks;\n"
                   "box/adaptive quadrature;\nnumpy | numba | cpp | cupy"),
    ("Observable", "$\\times G$: $\\Phi$, $\\mathbf{a}$,\n$\\hat{\\mathbf{n}}\\cdot\\mathbf{a}$, "
                   "$\\boldsymbol{\\Gamma}$; $\\times G^2$: PSD, CSD;\nstatic, phasor, time series,\n"
                   "Fourier series/transform"),
]
USER = ("Supplied by\nthe user", "solver fields\n(SPECFEM3D,\nHDF5, OpenFOAM\nVTK, meshio),\n"
        "GWexpy series,\nmeasurements,\nprescribed motion")
OUTSIDE = ("Outside\nGraGra", "elastic/acoustic/\nfluid dynamics,\ndetector response,\n"
           "noise budgets")
ANALYTIC = ("Analytic layer", "(24 model groups)\n\nclosed forms, series,\nquadrature and\n"
            "numerical paths for\nbodies, cavities,\nwaves, stochastic,\n"
            "atmospheric and\nwater models")
RESULTS = ("Results, records\nand diagnostics", "Quantity / GWexpy\nmatrices / HDF5\n"
           "series; record of\nbackend, versions, $G$;\ncontribution and\ninterference maps")

W_MM = ps.WIDTH_TEXT / ps.MM          # drawing coordinates are millimetres
H_MM = 125.0
FS_TITLE, FS_BODY = 10.0, 8.8
SIDE_W, MID_X, MID_W = 35.0, 41.0, 55.0
RIGHT_X = MID_X + MID_W + 5.5
PIPE_ROWS = [(2.0, 30.0), (38.0, 23.0), (67.0, 27.0), (100.0, 23.0)]  # (top, height) in mm


def box(ax, x, top, w, h, title, body, fc="#eef4fa", ec="#0072B2", ls="-"):
    """Rounded box with a bold title and a body centred in the remaining height."""
    y = H_MM - top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec=ec,
                                lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=FS_TITLE,
            weight="bold", linespacing=1.1)
    title_h = 1.6 + (title.count("\n") + 1) * FS_TITLE * 1.1 * 25.4 / 72
    ax.text(x + w / 2, y + (h - title_h) / 2, body, ha="center", va="center",
            fontsize=FS_BODY, linespacing=1.22)


def arrow(ax, x0, top0, x1, top1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, H_MM - top0), (x1, H_MM - top1), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.0, color="0.25", ls=ls))


def side_boxes(ax):
    dashed = dict(fc="white", ec="0.5", ls="--")
    src, geo, _, obs = PIPE_ROWS
    # left: inputs supplied by the user (top left) and steps outside the library
    box(ax, 0.5, src[0], SIDE_W, geo[0] + geo[1] - src[0], *USER, **dashed)
    for top, h in (src, geo):
        arrow(ax, 0.5 + SIDE_W + 0.6, top + h / 2, MID_X - 0.6, top + h / 2, ls="--")
    box(ax, 0.5, 90.0, SIDE_W, obs[0] + obs[1] - 90.0, *OUTSIDE, **dashed)
    arrow(ax, MID_X - 0.6, obs[0] + obs[1] / 2, 0.5 + SIDE_W + 0.6, obs[0] + obs[1] / 2,
          ls="--")
    # right: separate analytic path and the result/record/diagnostics layer
    box(ax, RIGHT_X, 16.0, SIDE_W, 54.0, *ANALYTIC, fc="#f4f9f1", ec="#009E73")
    arrow(ax, RIGHT_X - 0.6, 64.0, MID_X + MID_W + 0.6, obs[0] + 4.0)
    box(ax, RIGHT_X, 80.0, SIDE_W, obs[0] + obs[1] - 80.0, *RESULTS, fc="#fbf3ee", ec="#D55E00")
    arrow(ax, MID_X + MID_W + 0.6, obs[0] + obs[1] - 6.0, RIGHT_X - 0.6, obs[0] + obs[1] - 6.0)


def main():
    ps.use_style()
    plt.rcParams["mathtext.fontset"] = "dejavuserif"  # math matches the box text font
    fig = plt.figure(figsize=(ps.WIDTH_TEXT, H_MM * ps.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.axis("off")
    for (top, h), (title, body) in zip(PIPE_ROWS, BOXES):
        box(ax, MID_X, top, MID_W, h, title, body)
    for (t0, h0), (t1, _) in zip(PIPE_ROWS[:-1], PIPE_ROWS[1:]):
        arrow(ax, MID_X + MID_W / 2, t0 + h0 + 0.6, MID_X + MID_W / 2, t1 - 0.6)
    side_boxes(ax)
    meta = {
        "result_class": "schematic",
        "plotter": "scripts/plotting/plot_architecture.py",
        "inputs": [],
        "basis": "gragra 0.2.0 docs: concepts/model-and-scope.md, guide/model-and-method-"
                 "catalogue.md, guide/numerical-methods.md, guide/backends.md, "
                 "guide/source-diagnostics.md, external/hdf5-fields.md, api/wave456.md",
    }
    with plt.rc_context({"savefig.pad_inches": 0.02}):  # keep the printed scale near 1
        print(ps.save(fig, "fig_architecture", meta=meta))


if __name__ == "__main__":
    main()

"""Figure: GraGra's calculation pipeline and surrounding layers (schematic, no data).

Result class: schematic. Content follows the public v0.2.0 documentation
(docs_site/docs/concepts/model-and-scope.md, guide/model-and-method-catalogue.md,
guide/numerical-methods.md, guide/backends.md, guide/source-diagnostics.md,
external/hdf5-fields.md, api/wave456.md): Source -> Geometry -> Integrator ->
Observable, with G applied in the observable layer (G^1 for first-order observables,
G^2 for PSD/CSD); the analytic layer (a separate path), the
result/record layer and the diagnostics are shown below; inputs that GraGra does
not generate itself and detector-level steps are shown outside (dashed).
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


def box(ax, x, y, w, h, title, body, style="round,pad=0.02", fc="#eef4fa", ec="#0072B2", ls="-",
        body_dy=-0.08, fs=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h - 0.04, title, ha="center", va="top", fontsize=7.5, weight="bold")
    ax.text(x + w / 2, y + h / 2 + body_dy, body, ha="center", va="center", fontsize=fs,
            linespacing=1.22)


def arrow(ax, x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color="0.25", ls=ls))


def main():
    ps.use_style()
    fig = plt.figure(figsize=(ps.WIDTH_DOUBLE, ps.WIDTH_DOUBLE * 0.46))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 4.6)
    ax.set_ylim(0, 2.1)
    ax.axis("off")
    w, h, y, gap = 0.95, 0.82, 0.62, 0.2
    xs = [0.1 + i * (w + gap) for i in range(4)]
    for x, (title, body) in zip(xs, BOXES):
        box(ax, x, y, w, h, title, body)
    for i in range(3):
        arrow(ax, xs[i] + w + 0.02, y + h / 2, xs[i + 1] - 0.02, y + h / 2)
    # external inputs and outputs (not computed by GraGra)
    top = 1.7
    box(ax, xs[0], top, 2 * w + gap, 0.34, "Supplied by the user",
        "solver fields (SPECFEM3D, HDF5, OpenFOAM VTK, meshio),\n"
        "GWexpy series, measurements, prescribed motion",
        fc="white", ec="0.5", ls="--", body_dy=-0.06)
    arrow(ax, xs[0] + w / 2, top, xs[0] + w / 2, y + h + 0.02, ls="--")
    arrow(ax, xs[1] + w / 2, top, xs[1] + w / 2, y + h + 0.02, ls="--")
    box(ax, xs[2] + w / 2 + gap / 2, top, w + w / 2 + gap / 2, 0.34, "Outside GraGra",
        "elastic/acoustic/fluid dynamics,\ndetector response, noise budgets",
        fc="white", ec="0.5", ls="--", body_dy=-0.06)
    arrow(ax, xs[3] + w / 2, y + h + 0.02, xs[3] + w / 2, top, ls="--")
    # lower layers inside GraGra
    low, lh = 0.05, 0.44
    box(ax, xs[0], low, 2 * w + gap, lh, "Analytic layer (24 model groups)",
        "closed forms, series, quadrature and numerical paths for\n"
        "bodies, cavities, waves, stochastic, atmospheric and water models",
        fc="#f4f9f1", ec="#009E73", body_dy=-0.07)
    arrow(ax, xs[1] + w + gap / 2, low + lh / 2, xs[3] - 0.02, y + 0.12)
    box(ax, xs[2] + w / 2 + gap / 2, low, w + w / 2 + gap / 2, lh,
        "Results, records and diagnostics",
        "Quantity / GWexpy matrices / HDF5 series; record of\n"
        "backend, versions, $G$; contribution and interference maps",
        fc="#fbf3ee", ec="#D55E00", body_dy=-0.07)
    arrow(ax, xs[3] + w / 2, y - 0.02, xs[3] + w / 2, low + lh + 0.02)
    meta = {
        "result_class": "schematic",
        "plotter": "scripts/plotting/plot_architecture.py",
        "inputs": [],
        "basis": "gragra 0.2.0 docs: concepts/model-and-scope.md, guide/model-and-method-"
                 "catalogue.md, guide/numerical-methods.md, guide/backends.md, "
                 "guide/source-diagnostics.md, external/hdf5-fields.md, api/wave456.md",
    }
    print(ps.save(fig, "fig_architecture", meta=meta))


if __name__ == "__main__":
    main()

"""Figures: diagnostics outputs (task-17) and rigid-motion Fourier example (task-18).

Result class: new computation with v0.2.0. Reads only
data/results/diagnostics_example.npz, data/results/rigid_motion_example.npz and
data/results/passage_fourier_example.npz.
"""
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "data" / "results" / "diagnostics_example.npz"
RIGID = ROOT / "data" / "results" / "rigid_motion_example.npz"
PASSAGE = ROOT / "data" / "results" / "passage_fourier_example.npz"


def diagnostics() -> None:
    d = np.load(DIAG)
    # Two stacked panels with independent x axes, drawn WIDTH_SINGLE wide like Fig. 8.
    fig, (ax1, ax2) = ps.figure(ps.WIDTH_SINGLE, aspect=1.0, nrows=2, layout="constrained",
                                gridspec_kw={"hspace": 0.08})
    a_ref = np.linalg.norm(d["static_a_ref"])
    n_cells = f"{int(d['static_n']):,}".replace(",", r"\,")
    ax1.plot(d["static_r_m"], d["static_cum_norm"] / a_ref, "-", color="C0",
             drawstyle="steps-post", label=r"GraGra $|\mathbf{a}(<r)|$, " f"$N={n_cells}$")
    ax1.axhline(1.0, color="0.3", ls=":", lw=1.1, label="closed form")
    ax1.set_xlabel("source-target distance $r$ [m]")
    # All-math label: STIX glyphs look smaller than the serif text, so set it larger.
    ax1.set_ylabel(r"$|\mathbf{a}(<r)|\,/\,|\mathbf{a}_{\rm ref}|$", fontsize=10.5)
    ax1.set_ylim(-0.05, 1.12)
    # Tag in the empty area right of the rising staircase, below the closed-form line.
    ps.panel_tag(ax1, "(a) cuboid, near target", x=0.97, y=0.80, ha="right", fontsize=7.5)
    ax1.legend(loc="lower right", fontsize=7)
    edges = d["shell_edges_m"]
    share = d["shell_share_z"]
    ax2.stairs(share, edges, fill=True, alpha=0.35, color="C1")
    ax2.stairs(share, edges, color="C1", lw=1.2)
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_xlabel("radius of the source shell [m]")
    ax2.set_ylabel(r"interference share $I_j$")
    ax2.set_ylim(-0.4, 1.0)
    ps.panel_tag(ax2, f"(b) P-wave bulk term, $ka={float(d['shell_ka']):g}$",
                 x=0.98, y=0.96, ha="right", fontsize=7.5)
    ax2.text(0.98, 0.87, r"$I_j=\mathrm{Re}(a_{z,j}\,a_{z}^{*})\,/\,|a_z|^2$" "\n"
             f"$\\Sigma_j\\,I_j={float(d['shell_share_sum']):.6f}$",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, linespacing=1.5)
    meta = {"result_class": "new computation with v0.2.0",
            "plotter": "scripts/plotting/plot_feature_examples.py",
            "inputs": ["data/results/diagnostics_example.npz"],
            "generator": "scripts/simulations/diagnostics_example.py",
            "units": "(a) |a(<r)|/|a_ref| dimensionless vs r in m; "
                     "(b) I_j dimensionless vs shell radius in m"}
    print(ps.save(fig, "fig_diagnostics", meta=meta))


RIGID_WIDTH = 110 * ps.MM
LEGEND_FS = 7.5


def _rigid_timeseries(ax, d, t, f_rot) -> None:
    ax.plot(t * f_rot, d["a_exact"][0] * 1e9, "-", color="0.45", lw=1.4,
            label="fixed_axis_rotation (exact)")
    ax.plot(t * f_rot, d["a_timeseries"][0] * 1e9, "o", ms=2.6, color="C0",
            label="rigid_motion, sampled pose")
    ax.set_xlabel(r"$t\,f_{\rm rot}$")
    ax.set_ylabel(r"$a_x$ [nm s$^{-2}$]")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.75 * (hi - lo))
    ps.panel_tag(ax, "(a) rotor: time series", fontsize=8)
    ax.legend(loc="upper right", ncol=1, fontsize=LEGEND_FS)


def _rigid_fourier(ax, d) -> None:
    n = d["orders"]
    direct = np.abs(d["A_direct"][0])
    from_ts = np.abs(d["A_from_timeseries"][0])
    floor = 1e-30
    ax.semilogy(n, np.maximum(direct, floor), "s", ms=5.5, mfc="none", mew=1.0, color="C1",
                label="fourier_series (direct)")
    ax.semilogy(n, np.maximum(from_ts, floor), "x", ms=4.5, mew=1.0, color="C0",
                label="DFT of sampled series")
    ax.set_xlabel(r"harmonic order $n$ ($f=n f_{\rm rot}$)")
    ax.set_ylabel(r"$|A_{x,n}|$ [m s$^{-2}$]")
    ax.set_ylim(1e-31, 1e0)
    ax.set_yticks([1e-28, 1e-21, 1e-14, 1e-7])
    ps.panel_tag(ax, "(b) rotor: Fourier series", fontsize=8)
    # Legend and note in the empty band between even (top) and odd (bottom) orders.
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=LEGEND_FS)
    ax.text(0.02, 0.42, f"max diff./max$|A|$ = {float(d['err_fourier']):.1e}",
            transform=ax.transAxes, ha="left", va="center", fontsize=LEGEND_FS)


def _passage_transform(ax, p) -> None:
    # Colour marks the component, line/marker style the method.
    f = p["frequencies_hz"]
    pos = f > 0
    cy, cx = "C0", "C1"
    ax.semilogy(f, np.abs(p["A_infinite"][1]), "-", color=cy, lw=1.1, alpha=0.8)
    ax.semilogy(f, np.abs(p["A_quad"][1]), "x", ms=4.5, mew=1.0, color=cy)
    ax.semilogy(f, np.abs(p["A_gragra"][1]), "o", ms=5, mfc="none", mew=1.0, color=cy)
    ax.semilogy(f[pos], np.abs(p["A_infinite"][0][pos]), "--", color=cx, lw=1.1)
    ax.semilogy(f[pos], np.abs(p["A_gragra"][0][pos]), "o", ms=5, mfc="none", mew=1.0,
                color=cx)
    ax.set_xlabel("frequency $f$ [Hz]")
    ax.set_ylabel(r"$|\tilde a(f)|$ [m s$^{-1}$]")
    # The curves fall from upper left to lower right: the extra decades above them hold
    # the tag, the note and the method legend (upper right); the component legend sits
    # in the empty lower-left corner. No text is drawn over the data.
    ax.set_ylim(3e-12, 1e-6)
    ax.set_yticks([1e-11, 1e-9, 1e-7])
    ps.panel_tag(ax, "(c) passing mass: transform", fontsize=8)
    ax.text(0.02, 0.80, f"max diff./max$|\\tilde a|$ = {float(p['err_quad']):.1e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=LEGEND_FS)
    k = "0.15"
    methods = [Line2D([], [], color=k, lw=1.1, label=r"$\infty$ window ($y$: $K_1$, $x$: $K_0$)"),
               Line2D([], [], color=k, ls="none", marker="x", ms=4.5, mew=1.0,
                      label="scipy quadrature, same window"),
               Line2D([], [], color=k, ls="none", marker="o", ms=5, mfc="none", mew=1.0,
                      label="fourier_transform")]
    leg = ax.legend(handles=methods, loc="upper right", bbox_to_anchor=(1.0, 0.86),
                    fontsize=LEGEND_FS, borderaxespad=0.3, handletextpad=0.5,
                    labelspacing=0.25)
    ax.add_artist(leg)
    components = [Line2D([], [], color=cy, lw=1.1, marker="o", ms=4, mfc="none",
                         label=r"$|\tilde a_y|$ (solid)"),
                  Line2D([], [], color=cx, lw=1.1, ls="--", marker="o", ms=4, mfc="none",
                         label=r"$|\tilde a_x|$ (dashed)")]
    ax.legend(handles=components, loc="lower left", fontsize=LEGEND_FS, borderaxespad=0.3,
              handletextpad=0.5, labelspacing=0.25)


def rigid() -> None:
    d = np.load(RIGID)
    t = d["t_s"]
    f_rot = float(d["params"][0])
    # Three stacked panels with independent x axes; drawn RIGID_WIDTH wide so that the
    # page-high figure (enlarged ~1.25 to \textwidth) fits with its caption.
    # Panel (c) is taller: it carries two legends and five series.
    fig, (ax1, ax2, ax3) = ps.figure(RIGID_WIDTH, aspect=1.1, nrows=3, layout="constrained",
                                     gridspec_kw={"height_ratios": [1.0, 1.0, 1.35]})
    _rigid_timeseries(ax1, d, t, f_rot)
    _rigid_fourier(ax2, d)
    _passage_transform(ax3, np.load(PASSAGE))
    for ax in (ax1, ax2, ax3):
        ax.tick_params(labelsize=8.5)  # ~10 pt after the smaller enlargement of this figure
    meta = {"result_class": "new computation with v0.2.0",
            "plotter": "scripts/plotting/plot_feature_examples.py",
            "inputs": ["data/results/rigid_motion_example.npz",
                       "data/results/passage_fourier_example.npz"],
            "generator": ["scripts/simulations/rigid_motion_example.py",
                          "scripts/simulations/passage_fourier_example.py"],
            "units": "(a) a_x plotted in nm s^-2 (stored m s^-2) vs t f_rot; "
                     "(b) |A_x,n| m s^-2; (c) |a~(f)| m s^-1 vs f in Hz"}
    print(ps.save(fig, "fig_rigid_motion", meta=meta))


if __name__ == "__main__":
    diagnostics()
    rigid()

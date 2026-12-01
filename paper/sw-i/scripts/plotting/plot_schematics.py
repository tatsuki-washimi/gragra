"""Figure: geometry schematics of the configurations of Figs. 5-9 (task-21).

Result class: schematic. No computation. Dimensions are read from the saved
configurations where they exist (configs/validation_static.yaml,
configs/validation_shell_pwave.yaml, configs/detector_recompute.json and the
test-mass positions in scripts/simulations/evaluate_darm_directions.py). For the
two re-plots of saved ENIGMA output (Figs. 7, 8) the dimensions are those of the
ENIGMA notebooks as recorded in the figure captions and docs/enigma2026_assets.md:
Gaussian hill h = 200 m exp(-r^2 / (2 sigma^2)), sigma = 500 m, target at
z = -200 m or 0 m; sphere R = 5 m, cylinder r = 5 m, L = 20 m, half-cylinder
arch radius 5 sqrt(2) m with the test mass at the cross-section centroid.

Layout (readability revision): the figure is split into two files drawn at
\\textwidth, so the font sizes are the printed sizes:
  fig_schematics.pdf            panels (a)-(d)
  fig_schematics_detectors.pdf  panel (e), with the input-mass detail and the legend
                                placed beside the plan view instead of inside it.
Shapes, dimensions and positions are unchanged; only text size/placement, colours of
the direction arrows and the panel arrangement changed.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle, Wedge

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "simulations"))
from evaluate_darm_directions import POSITIONS, Q  # noqa: E402  (positions m, DARM unit vectors)

HILL_HEIGHT, HILL_SIGMA, TARGET_DEPTH = 200.0, 500.0, 200.0      # Fig. 7 (ENIGMA notebook)
SPHERE_R, CYL_R, CYL_L, ARCH_R = 5.0, 5.0, 20.0, 5.0 * np.sqrt(2.0)  # Fig. 8 (ENIGMA)
FS, FS_TITLE = 9.0, 10.5           # printed sizes (figures are drawn at \textwidth)
FS_TICK, FS_AXIS = 9.5, 10.5
TM_KW = dict(marker="*", ms=9, color="C1", mec="k", mew=0.5, zorder=5, ls="none")
C_WAVE, C_NORMAL = "#00704F", "#B2182B"   # darker than C2/C3 for contrast on the fill


def panel_static(ax, cfg):
    s, c = cfg["sphere"], cfg["cuboid"]
    ys = 3.2
    ax.add_patch(Circle((0, ys), s["radius_m"], fc="#cfe3f3", ec="C0"))
    for t in s["targets_m"]:
        r = np.linalg.norm(t)
        ax.plot([r], [ys], **TM_KW)
    ax.text(1.0, ys - 1.0, "targets at\n1.2$R$, 2.75$R$", ha="left", va="top", fontsize=FS)
    ax.text(3.4, ys + 0.6, f"sphere\n$R={s['radius_m']:g}$ m", fontsize=FS, va="center")
    lx, ly = c["lengths_m"][0], c["lengths_m"][1]
    yc = -2.0
    ax.add_patch(Rectangle((-lx / 2, yc - ly / 2), lx, ly, fc="#cfe3f3", ec="C0"))
    for t in c["targets_m"]:
        ax.plot([t[0]], [yc + t[1]], **TM_KW)
    ax.text(2.6, yc - 0.3, "cuboid\n$2\\times3\\times4$ m\n($xy$ section)", fontsize=FS,
            va="top")
    ax.set_xlim(-1.6, 6.4)
    ax.set_ylim(-4.4, 5.0)
    ax.set_title("(a) static bodies", loc="left", fontsize=FS_TITLE)


def panel_shell(ax, cfg):
    a, rr = cfg["inner_radius_m"], cfg["outer_radius_m"]
    ax.add_patch(Circle((0, 0), rr, fc="#e9dcc9", ec="0.4"))
    ax.add_patch(Circle((0, 0), a, fc="white", ec="0.4"))
    ax.plot([0], [0], **TM_KW)
    ax.annotate("", (-62, 32), (-62, 2), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_WAVE))
    ax.text(-64, -50, "P wave\nalong $z$", fontsize=FS, color=C_WAVE, va="top")
    ax.text(0, -a - 5, f"$a={a:g}$ m", ha="center", va="top", fontsize=FS)
    ax.text(0, rr + 3, f"$R={rr:g}$ m", ha="center", fontsize=FS)
    # Surface-mass normals: -r_hat on the cavity wall, +r_hat on the outer boundary.
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    arrow = dict(arrowstyle="-|>", lw=1.3, color=C_NORMAL)
    ax.annotate("", (a * c - 7 * c, a * s - 7 * s), (a * c, a * s), arrowprops=arrow)
    ax.annotate("", (rr * c + 12 * c, rr * s + 12 * s), (rr * c, rr * s), arrowprops=arrow)
    ax.text(13, 1, r"$\hat{n}=-\hat{r}$", fontsize=FS, color=C_NORMAL)
    ax.text(46, 50, r"$\hat{n}=+\hat{r}$", fontsize=FS, color=C_NORMAL)
    ax.set_xlim(-66, 76)
    ax.set_ylim(-76, 64)
    ax.set_title("(b) cavity in a finite shell ($xz$)", loc="left", fontsize=FS_TITLE)


def panel_hill(ax):
    x = np.linspace(-2000, 2000, 400)
    h = HILL_HEIGHT * np.exp(-x**2 / (2 * HILL_SIGMA**2))
    ax.fill_between(x, -700, h, color="#e9dcc9")
    ax.plot(x, np.zeros_like(x), "k:", lw=0.9)
    ax.plot(x, h, color="0.3", lw=1.0)
    ax.plot([0], [-TARGET_DEPTH], **TM_KW)
    ax.plot([0], [0], **{**TM_KW, "color": "C4"})
    ax.text(110, -TARGET_DEPTH, "$z=-200$ m\n(fixed depth)", fontsize=FS, va="center")
    ax.annotate("$z=0$\n(fixed overburden)", (-30, 12), (-1930, 390), fontsize=FS, va="top",
                arrowprops=dict(arrowstyle="-", lw=0.7, color="0.3", shrinkB=5,
                                relpos=(0.55, 0.0)))
    ax.text(1950, 390, f"hill $h_0={HILL_HEIGHT:g}$ m,\n$\\sigma={HILL_SIGMA:g}$ m",
            fontsize=FS, va="top", ha="right")
    ax.set_xlim(-2000, 2000)
    ax.set_ylim(-420, 420)
    ax.set_title("(c) Gaussian hill ($xz$)", loc="left", fontsize=FS_TITLE)


def panel_cavities(ax):
    ax.add_patch(Circle((0, 0), SPHERE_R, fc="#eef4fa", ec="C0"))
    ax.plot([0], [0], **TM_KW)
    ax.text(0, -6.5, f"sphere\n$R={SPHERE_R:g}$ m", ha="center", va="top", fontsize=FS)
    ax.add_patch(Circle((14, 0), CYL_R, fc="#eef4fa", ec="C0"))
    ax.plot([14], [0], **TM_KW)
    ax.text(14, -6.5, f"cylinder\n$r={CYL_R:g}$ m", ha="center", va="top", fontsize=FS)
    floor = -3.0
    ax.add_patch(Wedge((29, floor), ARCH_R, 0, 180, fc="#eef4fa", ec="C0"))
    ax.plot([29], [floor + 4 * ARCH_R / (3 * np.pi)], **TM_KW)
    ax.text(29, -6.5, "half-cylinder\narch $5\\sqrt{2}$ m", ha="center", va="top", fontsize=FS)
    ax.text(14.5, 7.0, f"both cylinders: $L={CYL_L:g}$ m along $x$", ha="center", fontsize=FS)
    ax.set_xlim(-7, 37)
    ax.set_ylim(-14, 10)
    ax.set_title("(d) acoustic cavities ($yz$ sections)", loc="left", fontsize=FS_TITLE)


def plain(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def figure_bodies(static, shell):
    """Panels (a)-(d): two rows of two panels."""
    fig = plt.figure(figsize=(ps.WIDTH_TEXT, ps.WIDTH_TEXT * 0.80), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.45, 1.0], hspace=0.04)
    ax_a, ax_b = top.subplots(1, 2, width_ratios=[1.0, 1.25])
    ax_c, ax_d = bottom.subplots(1, 2, width_ratios=[1.0, 1.05])
    panel_static(ax_a, static)
    panel_shell(ax_b, shell)
    panel_hill(ax_c)
    panel_cavities(ax_d)
    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_aspect("auto" if ax is ax_c else "equal")
        plain(ax)
    return fig


def panel_detectors(ax, det):
    xy = POSITIONS[:, :2] / 1000.0
    r_cut = det["darm"]["radius_m"] / 1000.0
    for p in xy:
        ax.add_patch(Circle(p, r_cut, fc="none", ec="0.5", ls="--", lw=0.9))
    ax.plot([0, 3.025], [0, 0], color="0.3", lw=0.9)
    ax.plot([0, 0], [0, 3.025], color="0.3", lw=0.9)
    ax.add_patch(Circle((0, 0), det["toba"]["radius_m"] / 1000.0, fc="none", ec="C2",
                        ls=":", lw=1.3))
    ax.plot(xy[:, 0], xy[:, 1], **TM_KW)
    # DARM projection vectors q_m at the end masses (input masses in the detail panel).
    arrow = dict(arrowstyle="-|>", lw=1.3, color=C_NORMAL)
    for p, q in zip(xy[[1, 3]], Q[[1, 3], :2]):
        ax.annotate("", p + 0.7 * q, p, arrowprops=arrow)
    ax.set_xlim(-2.8, 4.3)
    ax.set_ylim(-2.8, 4.3)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [km]")
    ax.set_ylabel("$y$ [km]")
    ax.set_title("(e) detectors (plan view)", loc="left", fontsize=FS_TITLE)


def panel_detail(ax):
    """The two input masses 25 m from the TOBA centre, with their q vectors."""
    xy_m = POSITIONS[:, :2]
    ax.plot(xy_m[[0, 2], 0], xy_m[[0, 2], 1], **TM_KW)
    ax.plot([0], [0], marker="+", ms=10, color="C2", mew=1.5, ls="none")
    arrow = dict(arrowstyle="-|>", lw=1.3, color=C_NORMAL)
    for p, q in zip(xy_m[[0, 2]], Q[[0, 2], :2]):
        ax.annotate("", p + 12 * q, p, arrowprops=arrow)
    ax.set_xlim(-12, 42)
    ax.set_ylim(-12, 42)
    ax.set_aspect("equal")
    ax.set_xticks([0, 25])
    ax.set_yticks([0, 25])
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    ax.grid(False)
    ax.set_title("input masses near\nthe origin (detail)", loc="left", fontsize=FS)


def detector_legend(fig_or_ax, det):
    r_d, r_t = det["darm"]["radius_m"] / 1000.0, det["toba"]["radius_m"] / 1000.0
    handles = [
        Line2D([], [], **{**TM_KW, "zorder": None}, label=f"test mass, $z={POSITIONS[0, 2]:g}$ m"),
        Line2D([], [], color="0.5", ls="--", lw=0.9, label=f"DARM: $R_{{\\rm cut}}={r_d:g}$ km"),
        Line2D([], [], color="C2", ls=":", lw=1.3, label=f"TOBA: $R_{{\\rm cut}}={r_t:g}$ km"),
        Line2D([], [], color="C2", marker="+", ms=10, mew=1.5, ls="none",
               label="TOBA centre"),
        Line2D([], [], color=C_NORMAL, lw=1.3, marker=">", ms=5, markevery=[1],
               label="DARM projection $q_m$"),
    ]
    return fig_or_ax.legend(handles=handles, loc="upper left", fontsize=FS, frameon=False,
                            handlelength=2.2, borderaxespad=0.0)


def figure_detectors(det):
    """Panel (e): plan view, input-mass detail and legend side by side."""
    fig = plt.figure(figsize=(ps.WIDTH_TEXT, ps.WIDTH_TEXT * 0.62), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1.0], height_ratios=[1.0, 0.9])
    ax_e = fig.add_subplot(gs[:, 0])
    ax_detail = fig.add_subplot(gs[0, 1])
    ax_leg = fig.add_subplot(gs[1, 1])
    panel_detectors(ax_e, det)
    panel_detail(ax_detail)
    for ax in (ax_e, ax_detail):
        ax.tick_params(labelsize=FS_TICK)
        ax.xaxis.label.set_size(FS_AXIS)
        ax.yaxis.label.set_size(FS_AXIS)
    ax_leg.axis("off")
    detector_legend(ax_leg, det)
    return fig


def main():
    static = yaml.safe_load((ROOT / "configs/validation_static.yaml").read_text())
    shell = yaml.safe_load((ROOT / "configs/validation_shell_pwave.yaml").read_text())
    det = json.loads((ROOT / "configs/detector_recompute.json").read_text())
    ps.use_style()
    plt.rcParams["mathtext.fontset"] = "dejavuserif"  # math matches the label font
    pad = {"savefig.pad_inches": 0.02}               # keep the printed scale near 1
    common = {"result_class": "schematic", "plotter": "scripts/plotting/plot_schematics.py"}
    meta_bodies = {**common,
                   "panels": "(a)-(d) of Fig. 4; panel (e) is fig_schematics_detectors",
                   "inputs": ["configs/validation_static.yaml",
                              "configs/validation_shell_pwave.yaml"],
                   "enigma_dimensions": "panels (c), (d) dimensions from ENIGMA notebooks "
                                        "(seismic_rayleigh_surface.ipynb GaussianHill; "
                                        "acoustic.ipynb), as stated in the captions; "
                                        "not to scale between panels"}
    meta_det = {**common,
                "panels": "(e) of Fig. 4 (continued)",
                "inputs": ["configs/detector_recompute.json",
                           "scripts/simulations/evaluate_darm_directions.py:POSITIONS"],
                "units": "plan view in km; detail in m"}
    with plt.rc_context(pad):
        print(ps.save(figure_bodies(static, shell), "fig_schematics", meta=meta_bodies))
        print(ps.save(figure_detectors(det), "fig_schematics_detectors", meta=meta_det))


if __name__ == "__main__":
    main()

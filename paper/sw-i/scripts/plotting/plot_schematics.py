"""Figure: geometry schematics of the configurations of Figs. 2-6 (task-21).

Result class: schematic. No computation. Dimensions are read from the saved
configurations where they exist (configs/validation_static.yaml,
configs/validation_shell_pwave.yaml, configs/detector_recompute.json and the
test-mass positions in scripts/simulations/evaluate_darm_directions.py). For the
two re-plots of saved ENIGMA output (Figs. 4, 5) the dimensions are those of the
ENIGMA notebooks as recorded in the figure captions and docs/enigma2026_assets.md:
Gaussian hill h = 200 m exp(-r^2 / (2 sigma^2)), sigma = 500 m, target at
z = -200 m or 0 m; sphere R = 5 m, cylinder r = 5 m, L = 20 m, half-cylinder
arch radius 5 sqrt(2) m with the test mass at the cross-section centroid.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, Rectangle, Wedge

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "simulations"))
from evaluate_darm_directions import POSITIONS, Q  # noqa: E402  (positions m, DARM unit vectors)

HILL_HEIGHT, HILL_SIGMA, TARGET_DEPTH = 200.0, 500.0, 200.0      # Fig. 4 (ENIGMA notebook)
SPHERE_R, CYL_R, CYL_L, ARCH_R = 5.0, 5.0, 20.0, 5.0 * np.sqrt(2.0)  # Fig. 5 (ENIGMA)
TM_KW = dict(marker="*", ms=7, color="C1", mec="k", mew=0.4, zorder=5, ls="none")


def panel_static(ax, cfg):
    s, c = cfg["sphere"], cfg["cuboid"]
    ys = 3.2
    ax.add_patch(Circle((0, ys), s["radius_m"], fc="#cfe3f3", ec="C0"))
    for t in s["targets_m"]:
        r = np.linalg.norm(t)
        ax.plot([r], [ys], **TM_KW)
    ax.text(1.2, ys - 1.6, "targets at\n1.2$R$, 2.75$R$", ha="left", fontsize=6)
    ax.text(3.3, ys + 0.5, f"sphere\n$R={s['radius_m']:g}$ m", fontsize=6, va="center")
    lx, ly = c["lengths_m"][0], c["lengths_m"][1]
    yc = -2.0
    ax.add_patch(Rectangle((-lx / 2, yc - ly / 2), lx, ly, fc="#cfe3f3", ec="C0"))
    for t in c["targets_m"]:
        ax.plot([t[0]], [yc + t[1]], **TM_KW)
    ax.text(1.4, yc - 1.3, "cuboid $2\\times3\\times4$ m\n($xy$ section)", fontsize=6)
    ax.set_xlim(-1.6, 6.0)
    ax.set_ylim(-4.0, 4.6)
    ax.set_title("(a) static bodies", loc="left")


def panel_shell(ax, cfg):
    a, rr = cfg["inner_radius_m"], cfg["outer_radius_m"]
    ax.add_patch(Circle((0, 0), rr, fc="#e9dcc9", ec="0.4"))
    ax.add_patch(Circle((0, 0), a, fc="white", ec="0.4"))
    ax.plot([0], [0], **TM_KW)
    ax.annotate("", (-50, 30), (-50, 5), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="C2"))
    ax.text(-57, -12, "P wave\nalong $z$", fontsize=6, color="C2")
    ax.text(0, -a - 7, f"$a={a:g}$ m", ha="center", fontsize=6)
    ax.text(0, rr + 4, f"$R={rr:g}$ m", ha="center", fontsize=6)
    # Surface-mass normals: -r_hat on the cavity wall, +r_hat on the outer boundary.
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    arrow = dict(arrowstyle="-|>", lw=0.9, color="C3")
    ax.annotate("", (a * c - 7 * c, a * s - 7 * s), (a * c, a * s), arrowprops=arrow)
    ax.annotate("", (rr * c + 10 * c, rr * s + 10 * s), (rr * c, rr * s), arrowprops=arrow)
    ax.text(12, 2, r"$\hat{n}=-\hat{r}$", fontsize=6, color="C3")
    ax.text(30, 50, r"$\hat{n}=+\hat{r}$", fontsize=6, color="C3")
    ax.set_xlim(-60, 70)
    ax.set_ylim(-60, 62)
    ax.set_title("(b) cavity in a finite shell ($xz$)", loc="left")


def panel_hill(ax):
    x = np.linspace(-2000, 2000, 400)
    h = HILL_HEIGHT * np.exp(-x**2 / (2 * HILL_SIGMA**2))
    ax.fill_between(x, -700, h, color="#e9dcc9")
    ax.plot(x, np.zeros_like(x), "k:", lw=0.8)
    ax.plot(x, h, color="0.3", lw=1.0)
    ax.plot([0], [-TARGET_DEPTH], **TM_KW)
    ax.plot([0], [0], marker="*", ms=7, color="C4", mec="k", mew=0.4, ls="none", zorder=5)
    ax.text(80, -TARGET_DEPTH - 20, "$z=-200$ m (fixed depth)", fontsize=6, va="top")
    ax.text(80, 20, "$z=0$ (fixed overburden)", fontsize=6)
    ax.text(-1950, 260, f"hill $h_0={HILL_HEIGHT:g}$ m, $\\sigma={HILL_SIGMA:g}$ m", fontsize=6)
    ax.set_xlim(-2000, 2000)
    ax.set_ylim(-500, 400)
    ax.set_title("(c) Gaussian hill ($xz$)", loc="left")


def panel_cavities(ax):
    ax.add_patch(Circle((0, 0), SPHERE_R, fc="#eef4fa", ec="C0"))
    ax.plot([0], [0], **TM_KW)
    ax.text(0, -7.5, "sphere", ha="center", fontsize=6)
    ax.add_patch(Circle((14, 0), CYL_R, fc="#eef4fa", ec="C0"))
    ax.plot([14], [0], **TM_KW)
    ax.text(14, -7.5, "cylinder", ha="center", fontsize=6)
    floor = -3.0
    ax.add_patch(Wedge((29, floor), ARCH_R, 0, 180, fc="#eef4fa", ec="C0"))
    ax.plot([29], [floor + 4 * ARCH_R / (3 * np.pi)], **TM_KW)
    ax.text(29, -7.5, "half-cylinder", ha="center", fontsize=6)
    ax.text(14, 7.0, f"$R=r={SPHERE_R:g}$ m; cylinders $L={CYL_L:g}$ m along $x$; "
            "half-cylinder arch radius $5\\sqrt{2}$ m", ha="center", fontsize=6)
    ax.set_xlim(-7, 38)
    ax.set_ylim(-9, 9)
    ax.set_title("(d) acoustic cavities (cross-sections normal to $x$)", loc="left")


def panel_detectors(ax, det):
    xy = POSITIONS[:, :2] / 1000.0
    r_cut = det["darm"]["radius_m"] / 1000.0
    for p in xy:
        ax.add_patch(Circle(p, r_cut, fc="none", ec="0.6", ls="--", lw=0.6))
    ax.plot(xy[:, 0], xy[:, 1], **TM_KW)
    ax.plot([0, 3.025], [0, 0], color="0.3", lw=0.8)
    ax.plot([0, 0], [0, 3.025], color="0.3", lw=0.8)
    ax.add_patch(Circle((0, 0), det["toba"]["radius_m"] / 1000.0, fc="none", ec="C2",
                        ls=":", lw=0.8))
    ax.text(1.25, 4.15, "4 test masses,\n$z=-200$ m;\n$R_{\\rm cut}=1$ km\n(dashed)",
            fontsize=6, va="top")
    ax.text(-2.65, -2.7, "TOBA: $R_{\\rm cut}=2.5$ km", fontsize=6,
            color="C2", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    # DARM projection vectors q_m at the end masses (input masses in the inset).
    arrow = dict(arrowstyle="-|>", lw=0.9, color="C3")
    for p, q in zip(xy[[1, 3]], Q[[1, 3], :2]):
        ax.annotate("", p + 0.7 * q, p, arrowprops=arrow)
    ax.text(3.1, 0.15, r"$q$", fontsize=6, color="C3")
    ax.set_xlim(-2.8, 4.3)
    ax.set_ylim(-2.8, 4.3)
    ax.set_xlabel("$x$ [km]")
    ax.set_ylabel("$y$ [km]")
    ax.set_title("(e) detectors (plan view)", loc="left")
    # Inset: the two input masses 25 m from the TOBA centre, with their q vectors.
    ins = ax.inset_axes([0.02, 0.64, 0.30, 0.30])
    xy_m = POSITIONS[:, :2]
    ins.plot(xy_m[[0, 2], 0], xy_m[[0, 2], 1], **TM_KW)
    ins.plot([0], [0], marker="+", ms=7, color="C2", mew=1.2, ls="none")
    for p, q in zip(xy_m[[0, 2]], Q[[0, 2], :2]):
        ins.annotate("", p + 12 * q, p, arrowprops=arrow)
    ins.set_xlim(-12, 42)
    ins.set_ylim(-12, 42)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.grid(False)


def main():
    static = yaml.safe_load((ROOT / "configs/validation_static.yaml").read_text())
    shell = yaml.safe_load((ROOT / "configs/validation_shell_pwave.yaml").read_text())
    det = json.loads((ROOT / "configs/detector_recompute.json").read_text())
    ps.use_style()
    fig = plt.figure(figsize=(ps.WIDTH_DOUBLE, ps.WIDTH_DOUBLE * 0.55))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.45, wspace=0.6)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]), fig.add_subplot(gs[1, 0:4]),
            fig.add_subplot(gs[1, 4:6])]
    panel_static(axes[0], static)
    panel_shell(axes[1], shell)
    panel_hill(axes[2])
    panel_cavities(axes[3])
    panel_detectors(axes[4], det)
    for ax in axes[:4]:
        ax.set_aspect("equal" if ax is not axes[2] else "auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[4].set_aspect("equal")
    meta = {"result_class": "schematic", "plotter": "scripts/plotting/plot_schematics.py",
            "inputs": ["configs/validation_static.yaml", "configs/validation_shell_pwave.yaml",
                       "configs/detector_recompute.json",
                       "scripts/simulations/evaluate_darm_directions.py:POSITIONS"],
            "enigma_dimensions": "Figs. 4-5 dimensions from ENIGMA notebooks "
                                 "(seismic_rayleigh_surface.ipynb GaussianHill; acoustic.ipynb), "
                                 "as stated in the captions; not to scale between panels"}
    print(ps.save(fig, "fig_schematics", meta=meta))


if __name__ == "__main__":
    main()

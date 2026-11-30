"""Figures: diagnostics outputs (task-17) and rigid-motion Fourier example (task-18).

Result class: new computation with v0.2.0. Reads only
data/results/diagnostics_example.npz, data/results/rigid_motion_example.npz and
data/results/passage_fourier_example.npz.
"""
from pathlib import Path

import numpy as np

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "data" / "results" / "diagnostics_example.npz"
RIGID = ROOT / "data" / "results" / "rigid_motion_example.npz"
PASSAGE = ROOT / "data" / "results" / "passage_fourier_example.npz"


def diagnostics() -> None:
    d = np.load(DIAG)
    fig, (ax1, ax2) = ps.figure(ps.WIDTH_DOUBLE, aspect=0.32, ncols=2)
    a_ref = np.linalg.norm(d["static_a_ref"])
    ax1.plot(d["static_r_m"], d["static_cum_norm"] / a_ref, "-", color="C0",
             drawstyle="steps-post", label=r"GraGra $|\mathbf{a}(<r)|$")
    ax1.axhline(1.0, color="0.4", ls=":", lw=0.9, label="closed form")
    ax1.set_xlabel("source-target distance $r$ [m]")
    ax1.set_ylabel(r"$|\mathbf{a}(<r)|\,/\,|\mathbf{a}_{\rm ref}|$")
    ax1.set_title(f"(a) cuboid, near target, N = {int(d['static_n']):,}", loc="left")
    ax1.legend(loc="lower right", fontsize=7)
    edges = d["shell_edges_m"]
    share = d["shell_share_z"]
    ax2.stairs(share, edges, fill=True, alpha=0.35, color="C1")
    ax2.stairs(share, edges, color="C1", lw=1.2,
               label=r"$I_j=\mathrm{Re}(a_{z,j}a_{z}^{*})/|a_z|^2$")
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_xlabel("radius of the source shell [m]")
    ax2.set_ylabel("interference share")
    ax2.set_title(f"(b) P-wave bulk term, $ka={float(d['shell_ka']):g}$, "
                  f"$\\sum_j I_j={float(d['shell_share_sum']):.6f}$", loc="left")
    ax2.legend(loc="upper right")
    meta = {"result_class": "new computation with v0.2.0",
            "plotter": "scripts/plotting/plot_feature_examples.py",
            "inputs": ["data/results/diagnostics_example.npz"],
            "generator": "scripts/simulations/diagnostics_example.py"}
    print(ps.save(fig, "fig_diagnostics", meta=meta))


def rigid() -> None:
    d = np.load(RIGID)
    t = d["t_s"]
    f_rot = float(d["params"][0])
    fig, (ax1, ax2, ax3) = ps.figure(ps.WIDTH_DOUBLE, aspect=0.36, ncols=3,
                                     layout="constrained")
    ax1.plot(t * f_rot, d["a_exact"][0] * 1e9, "-", color="0.5", lw=2.2, alpha=0.6,
             label="fixed_axis_rotation (exact)")
    ax1.plot(t * f_rot, d["a_timeseries"][0] * 1e9, ".", ms=3, color="C0",
             label="rigid_motion, sampled pose")
    ax1.set_xlabel(r"$t\,f_{\rm rot}$")
    ax1.set_ylabel(r"$a_x$ [nm s$^{-2}$]")
    ax1.set_title("(a) rotor: time series", loc="left")
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + 0.6 * (hi - lo))
    ax1.legend(loc="upper right", ncol=1, fontsize=6)
    n = d["orders"]
    direct = np.abs(d["A_direct"][0])
    from_ts = np.abs(d["A_from_timeseries"][0])
    floor = 1e-30
    ax2.semilogy(n, np.maximum(direct, floor), "s", ms=5, mfc="none", color="C1",
                 label="fourier_series (direct)")
    ax2.semilogy(n, np.maximum(from_ts, floor), "x", ms=4, color="C0",
                 label="DFT of sampled series")
    ax2.set_xlabel(r"harmonic order $n$ ($f=n f_{\rm rot}$)")
    ax2.set_ylabel(r"$|A_{x,n}|$ [m s$^{-2}$]")
    ax2.set_ylim(1e-28, 1e-6)
    ax2.set_title("(b) rotor: Fourier series", loc="left")
    ax2.legend(loc="center", fontsize=6,
               title=f"max diff./max$|A|$ = {float(d['err_fourier']):.1e}",
               title_fontsize=6)
    p = np.load(PASSAGE)
    f = p["frequencies_hz"]
    ax3.semilogy(f, np.abs(p["A_infinite"][1]), "-", color="0.5", lw=2.0, alpha=0.6,
                 label=r"$\infty$ window, $y$ ($K_1$)")
    ax3.semilogy(f, np.abs(p["A_quad"][1]), "x", ms=4, color="C0",
                 label=r"quad. of exact $a_y(t)$")
    ax3.semilogy(f, np.abs(p["A_gragra"][1]), "s", ms=5, mfc="none", color="C1",
                 label=r"fourier_transform, $y$")
    pos = f > 0
    ax3.semilogy(f[pos], np.abs(p["A_infinite"][0][pos]), "--", color="0.5", lw=1.2,
                 label=r"$\infty$ window, $x$ ($K_0$)")
    ax3.semilogy(f[pos], np.abs(p["A_gragra"][0][pos]), "o", ms=3, mfc="none", color="C2",
                 label=r"fourier_transform, $x$")
    ax3.set_xlabel("frequency $f$ [Hz]")
    ax3.set_ylabel(r"$|\tilde a(f)|$ [m s$^{-1}$]")
    ax3.set_title("(c) passing mass: transform", loc="left")
    ax3.legend(loc="lower left", fontsize=6,
               title=f"max diff./max$|\\tilde a|$ = {float(p['err_quad']):.1e}",
               title_fontsize=6)
    meta = {"result_class": "new computation with v0.2.0",
            "plotter": "scripts/plotting/plot_feature_examples.py",
            "inputs": ["data/results/rigid_motion_example.npz",
                       "data/results/passage_fourier_example.npz"],
            "generator": ["scripts/simulations/rigid_motion_example.py",
                          "scripts/simulations/passage_fourier_example.py"]}
    print(ps.save(fig, "fig_rigid_motion", meta=meta))


if __name__ == "__main__":
    diagnostics()
    rigid()

"""Figure: P-wave bulk Newtonian noise for two idealized detectors.

Result class: new computation with v0.2.0. The saved spectra evaluate the bulk density perturbation
with GraGra point sums on a sphere of radius R_cut around each test mass, then add
an analytic exterior correction written in those scripts. That correction is not
part of PyPI gragra 0.2.0. The conversion to detector strain is also done outside
GraGra:
  four-mirror DARM  h = sum_m q_m . a_m / (omega^2 L),  L = 3 km
  TOBA              h = 2 Gamma_xy / omega^2
Input: data/results/detector_recompute.npz. This script does no computation.
"""
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data" / "input" / "external" / "enigma2026"
RESULT = ROOT / "data/results/detector_recompute.npz"


def main():
    k = np.load(RESULT)
    # Two stacked panels sharing the frequency axis, drawn WIDTH_SINGLE wide like Fig. 8.
    # Both panels: analytic reference = solid black line, corrected point sum = circles,
    # point sum without the exterior correction = grey dotted line; (a) adds the
    # corrected uncorrelated (diagonal-CSD) sum as an orange dashed line.
    fig, (ax, axt) = ps.figure(ps.WIDTH_SINGLE, aspect=1.0, nrows=2, sharex=True,
                               layout="constrained")
    f = k["frequency_hz"]
    mk = dict(ls="none", marker="o", ms=3.2, mfc="none", mew=0.9, color="C0")
    ax.loglog(f, k["darm_analytic_corr_asd"], "k-", lw=1.1)
    ax.loglog(f[::3], k["darm_corrected_corr_asd"][::3], **mk)
    ax.loglog(f, k["darm_corrected_uncorr_asd"], "--", color="C1", lw=1.1)
    ax.loglog(f, k["darm_raw_corr_asd"], ":", color="0.4", lw=1.3)
    ax.set_ylabel("DARM strain ASD\n" r"[Hz$^{-1/2}$]")
    ps.panel_tag(ax, "(a) four-mirror interferometer, DARM", x=0.97, ha="right", fontsize=8)
    axt.loglog(f, k["toba_analytic_strain_asd"], "k-", lw=1.1)
    axt.loglog(f[::3], k["toba_corrected_strain_asd"][::3], **mk)
    axt.loglog(f, k["toba_raw_strain_asd"], ":", color="0.4", lw=1.3)
    axt.set_xlabel("frequency [Hz]")
    axt.set_ylabel("GW-equivalent strain\n" r"ASD [Hz$^{-1/2}$]")
    ps.panel_tag(axt, r"(b) torsion-bar antenna, $\Gamma_{xy}$", x=0.97, ha="right", fontsize=8)
    handles = [Line2D([], [], color="k", lw=1.1, label="analytic reference"),
               Line2D([], [], **mk, label="point sum + ext. correction"),
               Line2D([], [], color="C1", ls="--", lw=1.1, label="(a) uncorrelated, corrected"),
               Line2D([], [], color="0.4", ls=":", lw=1.3, label="no exterior correction")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=7,
               handlelength=2.0, columnspacing=1.0)
    fig.align_ylabels([ax, axt])
    meta = {
        "result_class": "new computation with v0.2.0",
        "plotter": "scripts/plotting/plot_detector_applications.py",
        "inputs": [str(RESULT.relative_to(ROOT))],
        "generator": "scripts/simulations/detector_recompute.py",
        "exterior_correction": "ENIGMA-side analytic exterior P-wave correction; not in PyPI gragra 0.2.0",
        "detector_response": "external: DARM h = sum q.a/(omega^2 L), L = 3000 m; TOBA h = 2 Gamma_xy/omega^2",
        "input_spectrum": "seis_pos5z displacement ASD, nn-sus approximation (not data); S_xi,P = 3 S_z",
        "units": "strain per sqrt(Hz)",
    }
    print(ps.save(fig, "fig_detector_applications", meta=meta))


if __name__ == "__main__":
    main()

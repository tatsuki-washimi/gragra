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

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data" / "input" / "external" / "enigma2026"
RESULT = ROOT / "data/results/detector_recompute.npz"


def main():
    k = np.load(RESULT)
    fig, (ax, axt) = ps.figure(ps.WIDTH_DOUBLE, aspect=0.36, ncols=2)
    f = k["frequency_hz"]
    ax.loglog(f, k["darm_corrected_corr_asd"], "-", color="C0", label="correlated (full CSD)")
    ax.loglog(f, k["darm_corrected_uncorr_asd"], "--", color="C1", label="uncorrelated (diagonal CSD)")
    ax.loglog(f, k["darm_analytic_corr_asd"], "k-", lw=1.3, label="analytic correlated reference")
    ax.loglog(f, k["darm_raw_corr_asd"], "--", color="C3", lw=1.1, label="correlated, no exterior correction")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel(r"DARM strain ASD [Hz$^{-1/2}$]")
    ax.set_title("(a) four-mirror interferometer, P-wave bulk")
    ax.legend(fontsize=6)
    ft = f
    axt.loglog(ft, k["toba_analytic_strain_asd"], "k-", label="closed form (infinite medium)")
    axt.loglog(ft[::3], k["toba_corrected_strain_asd"][::3], "o", ms=3, mfc="none", color="C0",
               label="point sum + exterior correction")
    axt.loglog(ft, k["toba_raw_strain_asd"], ":", color="0.4", label="point sum, no correction")
    axt.set_xlabel("frequency [Hz]")
    axt.set_ylabel(r"GW-equivalent strain ASD [Hz$^{-1/2}$]")
    axt.set_title(r"(b) torsion-bar antenna, $\Gamma_{xy}$, P-wave bulk")
    axt.legend(fontsize=6)
    fig.subplots_adjust(wspace=0.32)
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

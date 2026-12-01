"""Figures re-plotted from saved ENIGMA 2026 outputs (no computation).

Result class: re-plot of saved ENIGMA output. The saved files record
gragra_sha 566e3243 (public repository); its src/ tree is identical to the
PyPI gragra 0.2.0rc1 sdist and differs from the PyPI 0.2.0 sdist only in a
docstring (see docs/release_provenance.md). Inputs are the git-ignored copies
fetched by scripts/fetch_enigma2026.sh.

fig_rayleigh_surface: horizontal acceleration ASD at 200 m depth from the
  Rayleigh-wave surface-displacement term only (gamma = 1), flat-surface
  validation and a Gaussian hill (seismic_rayleigh_surface.ipynb).
fig_acoustic_cavities: acoustic transfer function sqrt(S_a/S_p) at the centre
  of air-filled cavities (acoustic.ipynb).
"""
import json
from pathlib import Path

import numpy as np

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data" / "input" / "external" / "enigma2026" / "results"
RAY_FLAT = E / "seismic_rayleigh_surface__flat_validation__prod.npz"
RAY_CASES = E / "seismic_rayleigh_surface__case_asds__prod.npz"
ACOUSTIC = E / "acoustic__transfer_functions__v2__prod.npz"


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def rayleigh():
    flat = np.load(RAY_FLAT)
    cases = np.load(RAY_CASES)
    settings = json.loads(str(cases["settings_json"]))
    f = flat["frequency_hz"]
    # Fig. 8 layout: ASD on top, numerical deviation below, shared frequency axis.
    fig, (ax, axr) = ps.figure(ps.WIDTH_SINGLE, aspect=1.05, nrows=2, sharex=True,
                               layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    ax.loglog(f, flat["exact_asd"], "k-", label=r"flat, closed form ($\gamma=1$)")
    ax.loglog(f[::3], flat["num_asd"][::3], "o", ms=3, mfc="none", color="C0", label="flat, GraGra quadrature")
    fc = cases["frequency_hz"]
    ax.loglog(fc, cases["asd_case2"], "-", color="C1", label="hill, target at $z=-200$ m")
    ax.loglog(fc, cases["asd_case3"], "--", color="C2", label="hill, target at $z=0$ m")
    ax.set_ylabel(r"$S_{a_x}^{1/2}$ [m s$^{-2}$ Hz$^{-1/2}$]")
    ps.panel_tag(ax, "(a) surface-displacement term", x=0.97, ha="right", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower left")
    axr.semilogx(f, 100 * (flat["num_asd"] / flat["exact_asd"] - 1), "-", color="C0", label="flat validation")
    axr.semilogx(fc, 100 * (cases["asd_case1"] / cases["exact_flat_asd"] - 1), "--", color="0.4",
                 label="flat, case grid")
    axr.set_xlabel("frequency [Hz]")
    axr.set_ylabel("deviation\nfrom flat [%]")
    axr.set_ylim(-0.7, 1.5)
    ps.panel_tag(axr, "(b)", x=0.02, fontsize=8)
    axr.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.1, 1.0))
    fig.align_ylabels([ax, axr])
    hill = settings["cases"][1]["hill"]
    meta = {
        "result_class": "re-plot of saved ENIGMA output",
        "plotter": "scripts/plotting/plot_saved_enigma.py",
        "inputs": [rel(RAY_FLAT), rel(RAY_CASES)],
        "source_notebook": "ENIGMA 2026 seismic_rayleigh_surface.ipynb (Drive, read-only)",
        "gragra_sha": settings.get("gragra_sha"),
        "hill": hill,
        "medium": settings.get("medium"),
        "input_spectrum": "seis_Hinet vertical displacement ASD, nn-sus approximation (not data)",
        "units": "m s^-2 Hz^-1/2 (horizontal acceleration ASD)",
    }
    print(ps.save(fig, "fig_rayleigh_surface", meta=meta))


def acoustic():
    d = np.load(ACOUSTIC)
    settings = json.loads(str(d["settings_json"]))
    f = d["frequency_hz"]
    fig, (ax, axr) = ps.figure(ps.WIDTH_SINGLE, aspect=1.05, nrows=2, sharex=True,
                               gridspec_kw={"height_ratios": [2, 1]})
    ref = d["Sphere (Analytic)"]
    ax.loglog(f, ref, "k-", label="sphere, closed form")
    styles = {"Sphere (Numeric)": ("o", "C0", "sphere"), "Cylinder (Numeric)": ("-", "C1", "cylinder"),
              "Kamaboko (Numeric)": ("--", "C2", "half-cylinder")}
    for key, (st, c, lab) in styles.items():
        if st == "o":
            ax.loglog(f[::3], d[key][::3], st, ms=3, mfc="none", color=c, label=f"{lab}, point sum")
        else:
            ax.loglog(f, d[key], st, color=c, label=f"{lab}, point sum")
        axr.semilogx(f, d[key] / ref, st if st != "o" else "-", color=c)
    ax.set_ylabel(r"$\sqrt{S_a/S_p}$ [m s$^{-2}$ Pa$^{-1}$]")
    ax.legend(fontsize=6)
    axr.set_ylabel("ratio to sphere\nclosed form")
    axr.set_xlabel("frequency [Hz]")
    meta = {
        "result_class": "re-plot of saved ENIGMA output",
        "plotter": "scripts/plotting/plot_saved_enigma.py",
        "inputs": [rel(ACOUSTIC)],
        "source_notebook": "ENIGMA 2026 acoustic.ipynb (Drive, read-only); half-cylinder geometry is a notebook-side helper",
        "settings": settings,
        "units": "m s^-2 Pa^-1",
    }
    meta["settings"].pop("freqs", None)
    print(ps.save(fig, "fig_acoustic_cavities", meta=meta))


if __name__ == "__main__":
    rayleigh()
    acoustic()

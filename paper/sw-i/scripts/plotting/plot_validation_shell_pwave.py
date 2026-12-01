"""Figure: P-wave gravity at the centre of a spherical cavity in a finite shell.

Result class: new computation with v0.2.0. Reads data/results/validation_shell_pwave.npz only.
"""
import json
from pathlib import Path

import numpy as np
import yaml

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "results" / "validation_shell_pwave.npz"
TERMS = {"bulk": "bulk", "inner_wall": "cavity wall", "outer_boundary": "outer boundary", "total": "total"}


def main():
    d = np.load(INPUT)
    prov = json.loads(str(d["provenance"]))
    cfg = yaml.safe_load((ROOT / prov["config"]).read_text())
    g_si = 6.6743e-11
    norm = 4 * np.pi * g_si * cfg["density_kg_m3"] * abs(cfg["displacement_m"])
    fig, (ax, axr) = ps.figure(ps.WIDTH_SINGLE, aspect=1.05, nrows=2, sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1]})
    ka = d["ka"]
    for i, (key, label) in enumerate(TERMS.items()):
        ana = np.abs(d[f"ana_{key}"][:, 2]) / norm
        num = np.abs(d[f"num_{key}"][:, 2]) / norm
        ax.loglog(ka, ana, "-", color=f"C{i}", label=f"{label} (closed form)")
        ax.loglog(ka[::3], num[::3], "o", ms=3, mfc="none", color=f"C{i}")
        axr.loglog(ka, np.maximum(d[f"rel_{key}"], 1e-16), "-", color=f"C{i}")
    ax.plot([], [], "o", ms=3, mfc="none", color="0.3", label="GraGra point sum")
    ax.set_ylabel(r"$|a_z| / (4\pi G\rho_0\,|\xi_0|)$")
    # Extra decade below the data keeps the legend clear of the low-ka curves.
    ax.set_ylim(1e-7, 5)
    ax.legend(fontsize=6, loc="lower left", ncol=1, borderaxespad=0.3)
    axr.set_ylabel("rel. error")
    axr.set_xlabel(r"$k a$  ($R/a = %g$)" % (cfg["outer_radius_m"] / cfg["inner_radius_m"]))
    meta = {
        "result_class": "new computation with v0.2.0",
        "plotter": "scripts/plotting/plot_validation_shell_pwave.py",
        "inputs": ["data/results/validation_shell_pwave.npz"],
        "generator": "scripts/simulations/validation_shell_pwave.py",
        "note": "G used only for normalisation (CODATA 2018 value, as gragra.constants.G_SI)",
        "units": "|a_z|/(4 pi G rho_0 |xi_0|) and relative error dimensionless; ka dimensionless",
    }
    print(ps.save(fig, "fig_validation_shell_pwave", meta=meta))


if __name__ == "__main__":
    main()

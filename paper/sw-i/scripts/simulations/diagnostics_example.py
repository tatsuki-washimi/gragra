"""Gravity-contribution and interference diagnostics of GraGra (task-17).

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/diagnostics_example.npz.

(a) Static: the 2 x 3 x 4 m cuboid of Fig. 2(b) (rho = 2700 kg/m^3, cubic
    midpoint grid with 16 cells along the shortest edge) at the near target
    (1.5, 0.2, 0.3) m. ``gragra.plotting.plot_cumulative_contribution`` returns
    the cumulative vector acceleration a(<r) versus source-target distance;
    the curve data are read back from the returned Matplotlib axes and saved.
(b) Harmonic: the bulk density perturbation of the plane P wave in the finite
    shell of Fig. 3 (a = 10 m, R = 50 m, ka = 2, same Gauss-Legendre grid),
    passed as ``DensityPhasors`` to ``gragra.plotting.source_contributions``
    with radial bins. ``dynamic_radial_histogram`` returns the interference
    share I_j = Re(a_j a_tot^*) / |a_tot|^2 of each radial bin for the
    z component at the cavity centre. The shares sum to one; negative values
    mark shells that interfere destructively with the total.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import yaml
from astropy import units as u

from _provenance import RESULTS_DIR, provenance
from gragra.fields import DensityPhasors
from gragra.geometry import Frame
from gragra.gravity_sources import VolumeElementSource, point_sum
from gragra.observables import (cuboid_observables, point_acceleration,
                                spherical_shell_p_acceleration_components)
from gragra.plotting import (dynamic_radial_histogram, plot_cumulative_contribution,
                             source_contributions)
from gragra.results import Contribution, GravityFieldDefinition, PotentialReference
from gragra.targets import TargetPoints
from gragra import WeightedPointSource

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]
CUBOID_CELLS = 16          # cells along the shortest edge (Fig. 2(b) uses 4..64)
KA = 2.0                   # wavenumber times cavity radius for panel (b)
N_RADIAL_BINS = 8


def static_cumulative(cfg: dict) -> dict[str, np.ndarray]:
    center = np.asarray(cfg["center_m"], float)
    lengths = np.asarray(cfg["lengths_m"], float)
    rho = float(cfg["density_kg_m3"])
    h = lengths.min() / CUBOID_CELLS
    n = np.rint(lengths / h).astype(int)
    axes = [center[i] - lengths[i] / 2 + (np.arange(n[i]) + 0.5) * h for i in range(3)]
    pos = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    vol = np.full(len(pos), h**3)
    target = np.asarray(cfg["targets_m"][1], float)

    root = Frame("root")
    field = GravityFieldDefinition.source_field(
        "cuboid", Contribution("total"), PotentialReference.ZERO_AT_INFINITY)
    source = VolumeElementSource(pos, vol, np.full(len(pos), rho))
    setup = point_sum(source, frame=root, field_definition=field).at(
        TargetPoints(target[None, :] * u.m, ("near",), root))
    edges = np.linspace(0.0, 5.5, 45)
    fig, ax = plot_cumulative_contribution(setup, target_id="near", bins=edges)
    line = ax.lines[0].get_xydata()
    a_ref = cuboid_observables(center, lengths, rho, target[None, :]).acceleration[0]
    a_num = point_acceleration(WeightedPointSource(pos, rho * vol), target[None, :])[0]
    matplotlib.pyplot.close(fig)
    print(f"(a) N={len(pos)}  |a(<r_max)|={line[-1, 1]:.6e}  |a_num|={np.linalg.norm(a_num):.6e}"
          f"  |a_ref|={np.linalg.norm(a_ref):.6e}  max curve={line[:, 1].max():.6e}")
    return {"static_r_m": line[:, 0], "static_cum_norm": line[:, 1],
            "static_a_ref": a_ref, "static_a_num": a_num, "static_n": np.array(len(pos)),
            "static_ylabel": np.array(ax.get_ylabel()), "static_xlabel": np.array(ax.get_xlabel())}


def shell_grid(cfg: dict):
    a_in, rr = cfg["inner_radius_m"], cfg["outer_radius_m"]
    q = cfg["quadrature"]
    x, wx = np.polynomial.legendre.leggauss(q["radial_gauss_legendre"])
    mu, wmu = np.polynomial.legendre.leggauss(q["polar_gauss_legendre"])
    nphi = q["azimuthal_uniform"]
    r = 0.5 * (rr - a_in) * x + 0.5 * (rr + a_in)
    phi = 2 * np.pi * (np.arange(nphi) + 0.5) / nphi
    r_, mu_, phi_ = np.meshgrid(r, mu, phi, indexing="ij")
    s = np.sqrt(1 - mu_**2)
    pos = np.stack([r_ * s * np.cos(phi_), r_ * s * np.sin(phi_), r_ * mu_], -1).reshape(-1, 3)
    wr = 0.5 * (rr - a_in) * wx
    dv = (r_**2 * wr[:, None, None] * wmu[None, :, None] * 2 * np.pi / nphi).reshape(-1)
    return pos, dv


def shell_interference(cfg: dict) -> dict[str, np.ndarray]:
    a_in, rr, rho, xi0 = (cfg["inner_radius_m"], cfg["outer_radius_m"],
                          cfg["density_kg_m3"], cfg["displacement_m"])
    k = KA / a_in
    pos, dv = shell_grid(cfg)
    drho = -1j * k * rho * xi0 * np.exp(1j * k * pos[:, 2])          # kg m^-3 phasor
    freq = np.array([1.0])   # frequency label only; the phasor is fixed by k
    phasors = DensityPhasors(pos, dv, drho[None, :], freq, 0.0, np.zeros(3), "root",
                             np.zeros(3), tuple(f"s{i}" for i in range(len(pos))))
    edges = np.linspace(a_in, rr, N_RADIAL_BINS + 1)
    res = source_contributions(phasors, "acceleration", np.zeros((1, 3)),
                               radial_edges_m=edges, softening_m=0.0)
    dyn = dynamic_radial_histogram(res, "interference_share", target_id="target-0",
                                   frequency_hz=1.0, component="z")
    share = np.where(dyn.valid, dyn.histogram.values.value, np.nan)
    bulk_ref = spherical_shell_p_acceleration_components(a_in, rr, k, rho, xi0, [0, 0, 1]).bulk
    total = point_acceleration(WeightedPointSource(pos, drho * dv), np.zeros((1, 3)))[0]
    print(f"(b) N={len(pos)} shares={np.round(share, 4).tolist()} sum={np.nansum(share):.12f}")
    print(f"    bulk rel. err vs closed form = "
          f"{np.linalg.norm(total - bulk_ref) / np.linalg.norm(bulk_ref):.2e}")
    return {"shell_edges_m": np.asarray(dyn.histogram.edges.value), "shell_share_z": share,
            "shell_share_sum": np.array(np.nansum(share)), "shell_ka": np.array(KA),
            "shell_bulk_num": total, "shell_bulk_ref": np.asarray(bulk_ref).reshape(-1),
            "shell_n": np.array(len(pos))}


def main() -> None:
    static_cfg = yaml.safe_load((ROOT / "configs/validation_static.yaml").read_text())["cuboid"]
    shell_cfg = yaml.safe_load((ROOT / "configs/validation_shell_pwave.yaml").read_text())
    out = {**static_cumulative(static_cfg), **shell_interference(shell_cfg)}
    path = RESULTS_DIR / "diagnostics_example.npz"
    np.savez(path, **out, provenance=provenance(
        "scripts/simulations/diagnostics_example.py",
        "configs/validation_static.yaml (cuboid); configs/validation_shell_pwave.yaml; "
        f"cuboid cells={CUBOID_CELLS}, ka={KA}, radial bins={N_RADIAL_BINS}",
        {"r": "m", "a": "m s^-2", "share": "dimensionless"},
        "new computation with v0.2.0"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

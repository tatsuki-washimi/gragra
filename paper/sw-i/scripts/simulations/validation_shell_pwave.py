"""P-wave gravity at the centre of a spherical cavity in a finite elastic shell.

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/validation_shell_pwave.npz; plotted by
scripts/plotting/plot_validation_shell_pwave.py.

The displacement xi(x) = xi0 e exp(i k e.x) is converted into mass elements:
  bulk            delta_rho = -rho div(xi) = -i k rho xi0 exp(i k e.x)  in a < r < R
  inner wall      sigma = rho xi.n with n = -r_hat (outward normal of the rock)
  outer boundary  sigma = rho xi.n with n = +r_hat
Each term becomes a complex-weighted WeightedPointSource on a tensor-product
quadrature (Gauss-Legendre in r and cos(theta), uniform in phi). GraGra's
point_acceleration evaluates the field at the cavity centre. The result is
compared, term by term, with the closed form
gragra.observables.spherical_shell_p_acceleration_components (ANNA v4,
arXiv:2603.15157, Sec. 4.1).
"""
from __future__ import annotations

import numpy as np
import yaml

from gragra import WeightedPointSource, point_acceleration
from gragra.observables import spherical_shell_p_acceleration_components

from _provenance import RESULTS_DIR, ROOT, provenance

CONFIG = ROOT / "configs" / "validation_shell_pwave.yaml"
TERMS = ("bulk", "inner_wall", "outer_boundary", "total")


def angular_nodes(n_polar: int, n_phi: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors (P, 3) and solid-angle weights (P,) of a product rule."""
    mu, w_mu = np.polynomial.legendre.leggauss(n_polar)
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    mu_g, phi_g = np.meshgrid(mu, phi, indexing="ij")
    s = np.sqrt(1 - mu_g**2)
    dirs = np.stack([s * np.cos(phi_g), s * np.sin(phi_g), mu_g], axis=-1).reshape(-1, 3)
    w = (w_mu[:, None] * np.full(n_phi, 2 * np.pi / n_phi)[None, :]).reshape(-1)
    return dirs, w


def numerical_terms(cfg: dict, k: float, dirs: np.ndarray, w_ang: np.ndarray, r_nodes, w_r) -> dict:
    a, big_r, rho, xi0 = cfg["inner_radius_m"], cfg["outer_radius_m"], cfg["density_kg_m3"], cfg["displacement_m"]
    e = np.asarray(cfg["direction"], dtype=float)
    e = e / np.linalg.norm(e)
    centre = np.zeros((1, 3))
    # bulk: volume elements r^2 dr dOmega
    pos = (r_nodes[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    dv = (r_nodes[:, None] ** 2 * w_r[:, None] * w_ang[None, :]).reshape(-1)
    phase = np.exp(1j * k * pos @ e)
    bulk_w = -1j * k * rho * xi0 * phase * dv
    out = {}
    out["bulk"] = point_acceleration(WeightedPointSource(pos, bulk_w), centre)[0]
    for name, radius, sign in (("inner_wall", a, -1.0), ("outer_boundary", big_r, +1.0)):
        spos = radius * dirs
        xi_dot_n = sign * xi0 * np.exp(1j * k * spos @ e) * (dirs @ e)
        sw = rho * xi_dot_n * radius**2 * w_ang
        out[name] = point_acceleration(WeightedPointSource(spos, sw), centre)[0]
    out["total"] = out["bulk"] + out["inner_wall"] + out["outer_boundary"]
    return out


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    q = cfg["quadrature"]
    a, big_r = cfg["inner_radius_m"], cfg["outer_radius_m"]
    ka = np.geomspace(cfg["ka_min"], cfg["ka_max"], cfg["n_ka"])
    k = ka / a
    x, wx = np.polynomial.legendre.leggauss(q["radial_gauss_legendre"])
    r_nodes = 0.5 * (big_r - a) * x + 0.5 * (big_r + a)
    w_r = 0.5 * (big_r - a) * wx
    dirs, w_ang = angular_nodes(q["polar_gauss_legendre"], q["azimuthal_uniform"])

    num = {t: np.zeros((k.size, 3), dtype=complex) for t in TERMS}
    for i, kk in enumerate(k):
        res = numerical_terms(cfg, kk, dirs, w_ang, r_nodes, w_r)
        for t in TERMS:
            num[t][i] = res[t]
    ana = spherical_shell_p_acceleration_components(
        a, big_r, k, cfg["density_kg_m3"], cfg["displacement_m"], cfg["direction"]
    )
    ana_d = {t: np.asarray(getattr(ana, t)).reshape(k.size, 3) for t in TERMS}
    rel = {t: np.linalg.norm(num[t] - ana_d[t], axis=-1) / np.linalg.norm(ana_d[t], axis=-1) for t in TERMS}
    for t in TERMS:
        print(f"{t}: max rel err {rel[t].max():.3e}")

    prov = provenance(
        generator="scripts/simulations/validation_shell_pwave.py",
        config=str(CONFIG.relative_to(ROOT)),
        units={"ka": "dimensionless", "k_rad_m": "rad/m", "num_*/ana_*": "m/s^2 (complex phasor)",
               "rel_*": "dimensionless"},
        result_class="new computation with v0.2.0",
    )
    arrays = {"ka": ka, "k_rad_m": k}
    for t in TERMS:
        arrays[f"num_{t}"] = num[t]
        arrays[f"ana_{t}"] = ana_d[t]
        arrays[f"rel_{t}"] = rel[t]
    np.savez(RESULTS_DIR / "validation_shell_pwave.npz", provenance=np.array(prov), **arrays)
    print("-> data/results/validation_shell_pwave.npz")


if __name__ == "__main__":
    main()

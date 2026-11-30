"""Static closed-form validation: discretized bodies vs GraGra's analytic solutions.

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/validation_static.npz; plotted by
scripts/plotting/plot_validation_static.py.

Sphere: gravity_sources.discretize (cell-centre inclusion, no mass renormalization)
        -> point_potential / point_acceleration / point_gravity_gradient,
        compared with observables.uniform_sphere_observables.
Cuboid: a cell-centre grid built here as a WeightedPointSource (the grid fills the
        cuboid exactly, so only the midpoint-quadrature error remains), compared
        with the closed form observables.cuboid_observables.
Errors: relative error of the potential, of |a| (vector norm of the difference
        over the reference norm) and of Gamma (Frobenius norm, same definition).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from astropy import units as u

from gragra import WeightedPointSource, point_acceleration, point_gravity_gradient, point_potential
from gragra.geometry import Frame, Sphere
from gragra.gravity_sources import discretize
from gragra.observables import cuboid_observables, uniform_sphere_observables

from _provenance import RESULTS_DIR, ROOT, provenance

CONFIG = ROOT / "configs" / "validation_static.yaml"


def rel_errors(source: WeightedPointSource, targets: np.ndarray, ref) -> np.ndarray:
    """Return (M, 3) relative errors [potential, acceleration, gradient]."""
    phi = np.asarray(point_potential(source, targets))
    acc = np.asarray(point_acceleration(source, targets))
    gam = np.asarray(point_gravity_gradient(source, targets))
    e_phi = np.abs(phi / np.asarray(ref.potential) - 1.0)
    e_acc = np.linalg.norm(acc - ref.acceleration, axis=-1) / np.linalg.norm(ref.acceleration, axis=-1)
    e_gam = np.linalg.norm(gam - ref.gradient, axis=(-2, -1)) / np.linalg.norm(ref.gradient, axis=(-2, -1))
    return np.stack([e_phi, e_acc, e_gam], axis=-1)


def sphere_sweep(cfg: dict) -> dict[str, np.ndarray]:
    frame = Frame("world")
    r = cfg["radius_m"]
    sphere = Sphere(cfg["center_m"] * u.m, r * u.m, frame)
    targets = np.asarray(cfg["targets_m"], dtype=float)
    ref = uniform_sphere_observables(cfg["center_m"], r, cfg["density_kg_m3"], targets)
    mass_exact = 4.0 / 3.0 * np.pi * r**3 * cfg["density_kg_m3"]
    spacing, errors, n_src, mass_rel = [], [], [], []
    for n in cfg["cells_per_radius"]:
        h = r / n
        disc = discretize(sphere, cfg["density_kg_m3"] * u.kg / u.m**3, h * u.m, max_points=None)
        src = WeightedPointSource(np.asarray(disc.positions_m), np.asarray(disc.weights_kg))
        spacing.append(h)
        n_src.append(len(disc.weights_kg))
        mass_rel.append(np.sum(disc.weights_kg) / mass_exact - 1.0)
        errors.append(rel_errors(src, targets, ref))
        print(f"sphere h=R/{n}: N={n_src[-1]} err={errors[-1].tolist()}")
    return {
        "sphere_spacing_m": np.array(spacing),
        "sphere_errors": np.array(errors),  # (n_spacing, M, 3)
        "sphere_n_sources": np.array(n_src),
        "sphere_mass_rel_error": np.array(mass_rel),
        "sphere_targets_m": targets,
    }


def cuboid_grid(center: np.ndarray, lengths: np.ndarray, h_target: float, rho: float):
    counts = np.maximum(1, np.round(lengths / h_target)).astype(int)
    cell = lengths / counts
    axes = [center[i] - lengths[i] / 2 + cell[i] * (np.arange(counts[i]) + 0.5) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.full(len(grid), rho * np.prod(cell))
    return WeightedPointSource(grid, weights), float(np.max(cell))


def cuboid_sweep(cfg: dict) -> dict[str, np.ndarray]:
    center = np.asarray(cfg["center_m"], dtype=float)
    lengths = np.asarray(cfg["lengths_m"], dtype=float)
    targets = np.asarray(cfg["targets_m"], dtype=float)
    ref = cuboid_observables(center, lengths, cfg["density_kg_m3"], targets)
    spacing, errors, n_src = [], [], []
    for n in cfg["cells_per_shortest_edge"]:
        src, h = cuboid_grid(center, lengths, lengths.min() / n, cfg["density_kg_m3"])
        spacing.append(h)
        n_src.append(len(src.weights_kg))
        errors.append(rel_errors(src, targets, ref))
        print(f"cuboid n={n}: N={n_src[-1]} err={errors[-1].tolist()}")
    return {
        "cuboid_spacing_m": np.array(spacing),
        "cuboid_errors": np.array(errors),
        "cuboid_n_sources": np.array(n_src),
        "cuboid_targets_m": targets,
    }


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    out = {**sphere_sweep(cfg["sphere"]), **cuboid_sweep(cfg["cuboid"])}
    prov = provenance(
        generator="scripts/simulations/validation_static.py",
        config=str(CONFIG.relative_to(ROOT)),
        units={"*_spacing_m": "m", "*_targets_m": "m", "*_errors": "dimensionless [phi, a, Gamma]"},
        result_class="new computation with v0.2.0",
    )
    path = RESULTS_DIR / "validation_static.npz"
    np.savez(path, provenance=np.array(prov), **out)
    print("->", Path(path).relative_to(ROOT))


if __name__ == "__main__":
    main()

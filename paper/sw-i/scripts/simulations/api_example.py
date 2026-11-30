"""Usage examples quoted in Section 4 of the manuscript.

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/api_example.npz. The code between the START/END markers is
the listing printed in the paper; keep it short and runnable as is.
"""
from __future__ import annotations

from _provenance import RESULTS_DIR, provenance

# ---- START listing ----
import numpy as np
from astropy import units as u
from gragra import WeightedPointSource, point_acceleration
from gragra.geometry import Frame, Sphere
from gragra.gravity_sources import discretize
from gragra.observables import (spherical_shell_p_acceleration_components,
                                uniform_sphere_observables)

# (1) Static body: discretize a uniform sphere, sum, compare with the closed form.
sphere = Sphere([0, 0, 0] * u.m, 1.0 * u.m, Frame("world"))
mesh = discretize(sphere, 1000 * u.kg / u.m**3, 0.05 * u.m, max_points=None)
src = WeightedPointSource(np.asarray(mesh.positions_m), np.asarray(mesh.weights_kg))
target = np.array([[2.7, 0.3, -0.4]])
a_num = point_acceleration(src, target)                       # m s^-2, G applied once
a_ref = uniform_sphere_observables([0, 0, 0], 1.0, 1000.0, target).acceleration
print(np.linalg.norm(a_num - a_ref) / np.linalg.norm(a_ref))

# (2) Displacement field: bulk term of a P wave around a spherical cavity (a < r < R).
a_in, R, rho, xi0, k = 10.0, 50.0, 2700.0, 1e-9, 0.2           # SI units, e = z
x, wx = np.polynomial.legendre.leggauss(64)
r = 0.5 * (R - a_in) * x + 0.5 * (R + a_in)
mu, wmu = np.polynomial.legendre.leggauss(64)
phi = 2 * np.pi * (np.arange(8) + 0.5) / 8
r_, mu_, phi_ = np.meshgrid(r, mu, phi, indexing="ij")
s = np.sqrt(1 - mu_**2)
pos = np.stack([r_ * s * np.cos(phi_), r_ * s * np.sin(phi_), r_ * mu_], -1).reshape(-1, 3)
wr = 0.5 * (R - a_in) * wx
dV = (r_**2 * wr[:, None, None] * wmu[None, :, None] * 2 * np.pi / 8).reshape(-1)
w = -1j * k * rho * xi0 * np.exp(1j * k * pos[:, 2]) * dV     # delta_rho dV (phasor)
bulk = point_acceleration(WeightedPointSource(pos, w), np.zeros((1, 3)))
bulk_ref = spherical_shell_p_acceleration_components(a_in, R, k, rho, xi0, [0, 0, 1]).bulk
print(np.linalg.norm(bulk - bulk_ref) / np.linalg.norm(bulk_ref))
# ---- END listing ----

rel1 = float(np.linalg.norm(a_num - a_ref) / np.linalg.norm(a_ref))
rel2 = float(np.linalg.norm(bulk - np.asarray(bulk_ref).reshape(bulk.shape)) / np.linalg.norm(bulk_ref))
print(f"(1) N={len(src.weights) if hasattr(src, 'weights') else mesh.weights_kg.size} rel err |a| = {rel1:.3e}")
print(f"(2) N={pos.shape[0]} rel err bulk = {rel2:.3e}")
prov = provenance("scripts/simulations/api_example.py", "(none; parameters inline)",
                  {"a_num/a_ref": "m/s^2", "bulk/bulk_ref": "m/s^2 (complex phasor)"},
                  "new computation with v0.2.0")
np.savez(RESULTS_DIR / "api_example.npz", provenance=np.array(prov), n_sphere=mesh.weights_kg.size,
         n_shell=pos.shape[0], rel_sphere=rel1, rel_shell_bulk=rel2,
         a_num=np.asarray(a_num), a_ref=np.asarray(a_ref),
         bulk=np.asarray(bulk), bulk_ref=np.asarray(bulk_ref))

"""Compare TOBA finite-sphere point sums with the continuum response.

Standalone diagnostic using PyPI GraGra. Midpoint radial shells and Lebedev
spatial angles match the ENIGMA construction. Complex128 arithmetic.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import spherical_jn
from gragra import G_SI, coherent_point_gravity_gradient
from gragra.adapters import lebedev_grid
from gragra.coherent import plane_wave_bulk_mass_weights

ROOT = Path(__file__).resolve().parents[2]
R = 2500.0
RHO = 3000.0
TARGET = np.array([[0., 0., -200.]])


def calculate(shells, order, directions, k):
    angle, weights = lebedev_grid(order)
    edges = np.linspace(0, R, shells + 1)
    r = (edges[1:] + edges[:-1]) / 2
    pos = TARGET + (r[:, None, None] * angle[None, :, :]).reshape(-1, 3)
    volume = (4 * np.pi * r[:, None]**2 * np.diff(edges)[:, None] * weights[None, :]).ravel()
    mass = plane_wave_bulk_mass_weights(volume, pos, RHO, directions, k, wave_type="P")
    return coherent_point_gravity_gradient(pos, mass, TARGET)[0, :, :, 0, 1]


def main():
    directions = np.array([[1, 1, 0], [1, 1, 1], [1, 2, 3]], dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    freq = np.array([1., 3., 10.])
    k = 2 * np.pi * freq / 6011
    infinite = (1j * k[None, :] * 4 * np.pi * G_SI * RHO * directions[:, 0, None] * directions[:, 1, None]
                * np.exp(1j * (directions @ TARGET[0])[:, None] * k[None, :]))
    finite = infinite * (1 - 3 * spherical_jn(1, k * R) / (k * R))[None, :]
    output = {"frequency_hz": freq, "directions": directions, "analytic_finite": finite, "analytic_infinite": infinite}
    for shells, order in ((25, 11), (50, 11), (100, 11), (25, 19), (25, 29), (50, 29), (100, 41)):
        response = calculate(shells, order, directions, k)
        output[f"response_{shells}_{order}"] = response
        err = np.abs(response - finite) / np.abs(infinite)
        print(f"shells={shells}, angular order={order}: max normalized error at 1,3,10 Hz: {np.max(err, axis=0)}")
    output["provenance"] = np.array(json.dumps({"generator": "scripts/simulations/evaluate_toba_quadrature.py", "config": "parameters in generator; ENIGMA TOBA geometry", "gragra": "0.2.0", "result_class": "new computation with v0.2.0", "units": {"frequency_hz": "Hz", "response_*": "s^-2 per m displacement", "analytic_*": "s^-2 per m displacement", "directions": "dimensionless"}, "radius_m": R, "density_kg_m3": RHO, "speed_m_s": 6011}))
    np.savez(ROOT / "data/results/toba_quadrature_diagnostic.npz", **output)


if __name__ == "__main__":
    main()

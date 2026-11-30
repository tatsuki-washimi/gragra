"""Compare Lebedev plane-wave averages with the isotropic analytic CSD.

Standalone analytic diagnostic for the ENIGMA four-mirror geometry. Float64.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn
from gragra.adapters import lebedev_grid

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/input/external/enigma2026/kagra_exterior_trial_20261110/kagra_exterior_trial_spectra_64f.npz"
OUTPUT = ROOT / "data/results/darm_direction_convergence.npz"
POSITIONS = np.array([[25, 0, -200], [3025, 0, -200], [0, 25, -200], [0, 3025, -200]], dtype=float)
Q = np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)


def main():
    with np.load(SOURCE, allow_pickle=False) as data:
        freq = data["frequency_hz"].copy()
        old = data["1km_fine_7300__ratio_ext"].copy()
    k = 2 * np.pi * freq / 6011.0
    d = POSITIONS[:, None, :] - POSITIONS[None, :, :]
    length = np.linalg.norm(d, axis=-1)
    unit = np.divide(d, length[..., None], out=np.zeros_like(d), where=length[..., None] != 0)
    x = k[:, None, None] * length
    j0, j2 = spherical_jn(0, x), spherical_jn(2, x)
    tensor = ((j0 + j2)[..., None, None] * np.eye(3) / 3
              - j2[..., None, None] * unit[None, ..., :, None] * unit[None, ..., None, :])
    psd = np.einsum("mi,fmlij,lj->f", Q, tensor, Q)
    diagonal = np.sum(Q * Q) / 3
    ratio = np.sqrt(psd / diagonal)
    output = {"frequency_hz": freq, "analytic_ratio": ratio, "saved_ratio": old}
    for order in (15, 19, 29, 41, 59, 83, 131):
        directions, weights = lebedev_grid(order)
        phase = np.exp(1j * k[:, None, None] * (POSITIONS @ directions.T)[None, :, :])
        amp = np.einsum("mi,di,fmd->fd", Q, directions, phase)
        p = np.sum(np.abs(amp)**2 * weights[None, :], axis=1) / np.sum(weights)
        numeric = np.sqrt(p / diagonal)
        output[f"ratio_order_{order}"] = numeric
        print(f"order {order}, {len(weights)} directions: max ratio error {np.max(np.abs(numeric / ratio - 1)):.6g}")
    print(f"saved numerical ratio: max deviation {np.max(np.abs(old / ratio - 1)):.6g}")
    output["provenance"] = np.array(json.dumps({"generator": "scripts/simulations/evaluate_darm_directions.py", "config": "mirror positions and quadrature orders in generator", "input": str(SOURCE.relative_to(ROOT)), "gragra": "0.2.0", "result_class": "dev or standalone script", "units": {"frequency_hz": "Hz", "*_ratio": "dimensionless"}, "wave_speed_m_s": 6011}))
    np.savez(OUTPUT, **output)


if __name__ == "__main__":
    main()

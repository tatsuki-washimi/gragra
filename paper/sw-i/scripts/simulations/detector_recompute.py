"""GraGra point sums and independent analytic references for Fig. 6.

All complex responses are per metre of P-wave displacement. Exterior and
detector corrections are standalone, not GraGra v0.2.0 functionality.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import spherical_jn
from gragra import G_SI, coherent_point_acceleration, coherent_point_gravity_gradient
from gragra.adapters import lebedev_grid
from gragra.coherent import plane_wave_bulk_mass_weights
from _provenance import ROOT, RESULTS_DIR, provenance
from evaluate_darm_directions import POSITIONS, Q

CONFIG = ROOT / "configs/detector_recompute.json"


def grid(radius, shells, order):
    directions, weights = lebedev_grid(order)
    edges = np.linspace(0, radius, shells + 1)
    r = (edges[:-1] + edges[1:]) / 2
    pos = (r[:, None, None] * directions[None, :, :]).reshape(-1, 3)
    volume = (4 * np.pi * r[:, None]**2 * np.diff(edges)[:, None] * weights).ravel()
    return pos, volume


def calculate(kind, cfg, freq):
    radius, shells, angular = cfg["radius_m"], cfg["shells"], cfg["spatial_order"]
    pos, vol = grid(radius, shells, angular)
    dirs, weights = lebedev_grid(cfg["wave_order"])
    weights = weights / weights.sum()
    rho, speed = 3000., 6011.
    scale = 4 * np.pi * G_SI * rho
    k = 2 * np.pi * freq / speed
    shape = (4, 4, len(freq), 3, 3) if kind == "darm" else (len(freq),)
    raw = np.zeros(shape, dtype=complex)
    corrected = np.zeros(shape, dtype=complex)
    for start in range(0, len(dirs), cfg["direction_batch"]):
        ds = dirs[start:start + cfg["direction_batch"]]
        ws = weights[start:start + cfg["direction_batch"]]
        for fi, ki in enumerate(k):
            masses = plane_wave_bulk_mass_weights(vol, pos, rho, ds, np.array([ki]), wave_type="P")
            if kind == "darm":
                a = coherent_point_acceleration(pos, masses, np.zeros((1, 3)))[0, :, 0, :]
                phase = np.exp(1j * ki * (POSITIONS @ ds.T))
                a = phase[:, :, None] * a[None, :, :]
                exterior = scale * spherical_jn(0, ki * radius) * phase[:, :, None] * ds[None, :, :]
                for target, values in ((raw, a), (corrected, a + exterior)):
                    target[:, :, fi] += np.einsum("mdi,ldj,d->mlij", values, values.conj(), ws)
            else:
                gamma = coherent_point_gravity_gradient(pos, masses, np.zeros((1, 3)))[0, :, 0, 0, 1]
                infinite = 1j * ki * scale * ds[:, 0] * ds[:, 1]
                exterior = infinite * 3 * spherical_jn(1, ki * radius) / (ki * radius)
                raw[fi] += np.sum(ws * abs(gamma)**2)
                corrected[fi] += np.sum(ws * abs(gamma + exterior)**2)
        print(kind, start + len(ds), "/", len(dirs), flush=True)
    return raw, corrected


def main():
    config = json.loads(CONFIG.read_text())
    freq = np.geomspace(1, 10, 64)
    k = 2 * np.pi * freq / 6011
    sz = (np.sqrt((2e-8 * freq**-4)**2 + (1.5e-9 * freq**-0.6)**2 + (1.5e-10 * freq / 40)**2) / (2 * np.pi * freq))**2
    sxi = 3 * sz
    raw, corrected = calculate("darm", config["darm"], freq)
    delta = POSITIONS[:, None, :] - POSITIONS[None, :, :]
    dist = np.linalg.norm(delta, axis=-1)
    u = np.divide(delta, dist[..., None], out=np.zeros_like(delta), where=dist[..., None] != 0)
    x = k[:, None, None] * dist
    j0, j2 = spherical_jn(0, x), spherical_jn(2, x)
    tensor = (j0 + j2)[..., None, None] * np.eye(3) / 3 - j2[..., None, None] * u[None, ..., :, None] * u[None, ..., None, :]
    analytic = np.transpose(tensor, (1, 2, 0, 3, 4)) * (4 * np.pi * G_SI * 3000)**2
    out = {"frequency_hz": freq, "input_displacement_psd": sxi, "csd_raw": raw, "csd_corrected": corrected, "csd_analytic": analytic}
    for name, csd in (("raw", raw), ("corrected", corrected), ("analytic", analytic)):
        p = np.real(np.einsum("mi,mlfij,lj->fml", Q, csd, Q)) * sxi[:, None, None] / ((2*np.pi*freq)**4 * 3000**2)[:, None, None]
        corr = np.sqrt(np.sum(p, axis=(1, 2)))
        uncorr = np.sqrt(np.trace(p, axis1=1, axis2=2))
        out[f"darm_{name}_corr_asd"] = corr
        out[f"darm_{name}_uncorr_asd"] = uncorr
        out[f"darm_{name}_ratio"] = corr / uncorr
    traw, tcorr = calculate("toba", config["toba"], freq)
    tanalytic = (k * 4 * np.pi * G_SI * 3000)**2 / 15
    for name, power in (("raw", traw.real), ("corrected", tcorr.real), ("analytic", tanalytic)):
        out[f"toba_{name}_gradient_asd"] = np.sqrt(power * sxi)
        out[f"toba_{name}_strain_asd"] = out[f"toba_{name}_gradient_asd"] * 2 / (2*np.pi*freq)**2
    out["provenance"] = np.array(provenance("scripts/simulations/detector_recompute.py", "configs/detector_recompute.json", {"frequency_hz": "Hz", "input_displacement_psd": "m^2/Hz", "csd_*": "s^-4 per m^2 displacement", "darm_*_asd": "Hz^-1/2", "toba_*_gradient_asd": "s^-2 Hz^-1/2", "toba_*_strain_asd": "Hz^-1/2", "*_ratio": "dimensionless"}, "new computation with v0.2.0"))
    if not all(np.all(np.isfinite(v)) for v in out.values() if np.asarray(v).dtype.kind in "fc"):
        raise ValueError("non-finite output")
    np.savez_compressed(RESULTS_DIR / "detector_recompute.npz", **out)
    print("DARM maximum corrected ASD fractional error:", np.max(abs(out["darm_corrected_corr_asd"] / out["darm_analytic_corr_asd"] - 1)))
    print("TOBA corrected ASD fractional error at 10 Hz:", out["toba_corrected_strain_asd"][-1] / out["toba_analytic_strain_asd"][-1] - 1)


if __name__ == "__main__":
    main()

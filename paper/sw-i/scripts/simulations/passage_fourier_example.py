"""Passing point mass: direct finite-window Fourier transform (review item 4.2).

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/passage_fourier_example.npz.

A point mass m moves along a straight line x = v t, y = b, z = 0 past a target at
the origin. ``rigid_motion`` with a callable pose and ``fourier_transform``
evaluates the one-sided, undoubled finite-window transform

    a~(f) = int_{t_start}^{t_stop} a(t) exp[-2 pi i f (t - tref)] dt   [m s^-1],

with tref = epoch (pose time zero). Two references are computed outside GraGra:

1. the same finite-window integral of the exact acceleration
   a(t) = G m (v t, b, 0) / (v^2 t^2 + b^2)^(3/2), by scipy.integrate.quad with
   cosine/sine weights (independent quadrature, shares no code with GraGra);
2. the infinite-window closed form, q = 2 pi f / v:
   a~_x = -2 i G m q K0(q b) / v,  a~_y = 2 G m q K1(q b) / v  (a~_y(0) = 2 G m / (v b)),
   which differs from the finite window by the truncated tails.
"""
from __future__ import annotations

import numpy as np
from astropy import units as u
from scipy import integrate, special
from scipy.spatial.transform import Rotation

from _provenance import RESULTS_DIR, provenance
from gragra.constants import G_SI
from gragra.geometry import Frame
from gragra.gravity_sources import PointMassCloud, rigid_motion
from gragra.targets import TargetPoints

EPOCH = (1_400_000_000, 0)          # GPS time of pose time zero; also tref
MASS = 1000.0                       # point mass [kg]
SPEED = 2.0                         # speed along x [m/s]
OFFSET = 5.0                        # closest-approach distance b along y [m]
T_HALF = 50.0                       # window [-T_HALF, T_HALF] in pose time [s]
FREQS = np.linspace(0.0, 0.5, 26)   # frequencies [Hz]
TAU_MIN = 0.1                       # minimum structure scale [s]
ATOL_G = 1e-6                       # absolute tolerance / G  [kg m^-1 s]
RTOL = 1e-10


def pose(times: u.Quantity):
    t = times.to_value(u.s)
    translation = np.stack([SPEED * t, np.full_like(t, OFFSET), np.zeros_like(t)], axis=1)
    return Rotation.identity(len(t)), translation * u.m


def exact_acceleration(t: float) -> np.ndarray:
    r3 = (SPEED**2 * t**2 + OFFSET**2) ** 1.5
    return G_SI * MASS * np.array([SPEED * t, OFFSET, 0.0]) / r3


def quad_reference(freq: float) -> np.ndarray:
    """Finite-window transform of the exact acceleration, x and y components."""
    omega = 2.0 * np.pi * freq
    out = np.zeros(2, dtype=complex)
    for comp in range(2):
        def g(t, c=comp):
            return exact_acceleration(t)[c]
        # epsabs ~ 1e-16 of the largest transform (~1e-8 m/s); components that
        # vanish (a~_x(0)) would otherwise trigger round-off warnings.
        kw = dict(limit=2000, epsabs=1e-24, epsrel=1e-12)
        if omega == 0.0:
            re = integrate.quad(g, -T_HALF, T_HALF, points=[0.0], **kw)[0]
            im = 0.0
        else:
            re = integrate.quad(g, -T_HALF, T_HALF, weight="cos", wvar=omega, **kw)[0]
            im = -integrate.quad(g, -T_HALF, T_HALF, weight="sin", wvar=omega, **kw)[0]
        out[comp] = re + 1j * im
    return out


def infinite_window(freq: np.ndarray) -> np.ndarray:
    q = 2.0 * np.pi * freq / SPEED
    ax = np.zeros(freq.shape, dtype=complex)
    ay = np.full(freq.shape, 2.0 * G_SI * MASS / (SPEED * OFFSET), dtype=complex)
    pos = q > 0
    ax[pos] = -2j * G_SI * MASS * q[pos] * special.k0(q[pos] * OFFSET) / SPEED
    ay[pos] = 2.0 * G_SI * MASS * q[pos] * special.k1(q[pos] * OFFSET) / SPEED
    return np.stack([ax, ay])


def main() -> None:
    world = Frame("world")
    cloud = PointMassCloud(np.array([MASS]), np.array([[0.0, 0.0, 0.0]]))
    targets = TargetPoints(np.zeros((1, 3)) * u.m, ids=("T",), frame=world)
    passage = rigid_motion(cloud, pose, frame=world, epoch=EPOCH)
    spectrum = passage.at(targets, observables=("acceleration",)).fourier_transform(
        t_start=-T_HALF * u.s, t_stop=T_HALF * u.s, frequencies=FREQS * u.Hz,
        tref=EPOCH, tau_min=TAU_MIN * u.s, atol=ATOL_G * G_SI * u.m / u.s, rtol=RTOL)
    a_ft = np.asarray(spectrum.acceleration.value)[0]               # (3, n_freq)
    rep = str(spectrum.context.representation)

    ref = np.stack([quad_reference(f) for f in FREQS], axis=1)        # (2, n_freq)
    inf = infinite_window(FREQS)
    scale = np.max(np.abs(ref))
    err_quad = np.max(np.abs(a_ft[:2] - ref)) / scale
    err_z = np.max(np.abs(a_ft[2])) / scale
    rel_trunc = np.max(np.abs(ref - inf)) / scale
    print(f"representation: {rep}")
    print(f"GraGra fourier_transform vs scipy quad (same window): max|diff|/max|ref| {err_quad:.2e}")
    print(f"z component (vanishes by symmetry): {err_z:.2e}")
    print(f"finite window vs infinite-window closed form: {rel_trunc:.2e}")
    print(f"a~_y(0) GraGra {a_ft[1, 0].real:.6e}, infinite window {inf[1, 0].real:.6e} m/s")

    out = RESULTS_DIR / "passage_fourier_example.npz"
    np.savez(
        out, frequencies_hz=FREQS, A_gragra=a_ft, A_quad=ref, A_infinite=inf,
        err_quad=err_quad, err_z=err_z, rel_truncation=rel_trunc,
        representation=np.array(rep),
        params=np.array([MASS, SPEED, OFFSET, T_HALF, TAU_MIN, ATOL_G, RTOL]),
        params_names=np.array(["mass_kg", "speed_m_s", "offset_m", "t_half_s",
                               "tau_min_s", "atol_over_G", "rtol"]),
        convention=np.array("a~(f)=int_{-T}^{T} a(t) exp[-2 pi i f (t-tref)] dt, one-sided, "
                            "not doubled; tref=epoch=GPS 1400000000; t in pose time"),
        provenance=provenance("scripts/simulations/passage_fourier_example.py",
                              "constants in script",
                              {"frequencies_hz": "Hz", "A": "m s^-1"},
                              "new computation with v0.2.0"),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

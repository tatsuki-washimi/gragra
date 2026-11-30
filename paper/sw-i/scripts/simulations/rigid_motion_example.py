"""Rigid rotor: sampled time series versus direct Fourier series (task-18).

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/rigid_motion_example.npz.

A two-mass rotor (two equal point masses on a bar) spins about the z axis with
rotation frequency f_rot. Its acceleration at an off-axis target is periodic
with period T = 1/f_rot and contains only even harmonics of f_rot. Three GraGra
routes are compared at the same target:

1. ``rigid_motion`` with a sampled ``PrescribedRigidTransform`` (time series);
2. ``rigid_motion`` with a callable pose and ``fourier_series`` (direct,
   adaptive quadrature over one period, no sampling grid supplied by the user);
3. ``fixed_axis_rotation``, the exact constant-angular-velocity model (time
   series), used as an independent reference for the samples.

Convention (shared by both Fourier routes): coefficients are
C_n = (1/T) * int_0^T a(t) exp[-2 pi i n t / T] dt with the time origin
t = 0 at tref = epoch, and one-sided amplitudes A_0 = C_0, A_n = 2 C_n (n > 0),
as documented for ``fourier_series``. The sampled series is converted with the
same definition: C_n ~= (1/N) sum_k a(t_k) exp[-2 pi i n k / N], t_k = k T / N.
"""
from __future__ import annotations

import numpy as np
from astropy import units as u
from scipy.spatial.transform import Rotation

from _provenance import RESULTS_DIR, provenance
from gragra.analytic.objects import fixed_axis_rotation
from gragra.constants import G_SI
from gragra.geometry import Frame
from gragra.gravity_sources import PointMassCloud, rigid_motion
from gragra.gravity_sources.trajectory import PrescribedRigidTransform
from gragra.results import TimeSampling
from gragra.targets import TargetPoints

EPOCH = (1_400_000_000, 0)          # GPS time of pose time zero; also tref
F_ROT = 0.5                         # rotation frequency [Hz]
PERIOD = 1.0 / F_ROT                # period of the motion [s]
MASS = 100.0                        # each point mass [kg]
HALF_LENGTH = 1.0                   # distance of each mass from the axis [m]
TARGET = [3.0, 0.5, 0.2]            # target position [m]
N_SAMPLES = 64                      # samples per period for the time series
ORDERS = np.arange(0, 9)            # harmonic orders of f_rot
ATOL_G = 1e-10                      # absolute quadrature tolerance / G [kg m^-2]


def rotor() -> PointMassCloud:
    return PointMassCloud(np.array([MASS, MASS]),
                          np.array([[-HALF_LENGTH, 0, 0], [HALF_LENGTH, 0, 0]]))


def pose(times: u.Quantity):
    angle = 2.0 * np.pi * F_ROT * times.to_value(u.s)
    rot = Rotation.from_rotvec(np.outer(angle, [0.0, 0.0, 1.0]))
    return rot, np.zeros((angle.size, 3)) * u.m


def main() -> None:
    world = Frame("world")
    targets = TargetPoints(np.array([TARGET]) * u.m, ids=("T",), frame=world)
    t = np.arange(N_SAMPLES) * PERIOD / N_SAMPLES
    sampling = TimeSampling(epoch=EPOCH, dt=(PERIOD / N_SAMPLES) * u.s, count=N_SAMPLES)

    # (1) sampled rigid transform -> time series
    angle = 2.0 * np.pi * F_ROT * t
    transform = PrescribedRigidTransform(
        time_s=EPOCH[0] + t, translations_m=np.zeros((N_SAMPLES, 3)),
        rotation_matrices=Rotation.from_rotvec(np.outer(angle, [0, 0, 1])).as_matrix())
    sampled = rigid_motion(rotor(), transform, frame=world, sampling=sampling)
    a_ts = np.asarray(sampled.at(targets).run().acceleration.value)

    # (3) exact fixed-axis rotation model, same sampling
    exact = fixed_axis_rotation(rotor(), [0, 0, 1], 2 * np.pi * F_ROT * u.rad / u.s,
                                frame=world, origin=[0, 0, 0] * u.m, angle0=0 * u.rad,
                                angle_epoch=EPOCH, sampling=sampling)
    a_exact = np.asarray(exact.at(targets).run().acceleration.value)

    # (2) direct Fourier series from the callable pose
    continuous = rigid_motion(rotor(), pose, frame=world, epoch=EPOCH)
    series = continuous.at(targets, observables=("acceleration",)).fourier_series(
        period=PERIOD * u.s, orders=ORDERS.tolist(), tref=EPOCH,
        tau_min=PERIOD / 64 * u.s, atol=ATOL_G * G_SI * u.m / u.s**2)
    a_fs = np.asarray(series.acceleration.value)[0]               # (3, n_orders)

    # One-sided coefficients of the sampled series with the same convention.
    c_ts = np.fft.fft(a_ts[0], axis=-1)[:, ORDERS] / N_SAMPLES
    a_from_ts = np.where(ORDERS == 0, 1.0, 2.0) * c_ts

    scale = np.max(np.abs(a_fs))
    err_fourier = np.max(np.abs(a_from_ts - a_fs)) / scale
    err_samples = np.max(np.abs(a_ts - a_exact)) / np.max(np.abs(a_exact))
    odd = ORDERS % 2 == 1
    odd_max = np.max(np.abs(a_fs[:, odd])) / scale
    print(f"time series vs exact model: max rel. deviation {err_samples:.2e}")
    print(f"DFT of samples vs direct Fourier series: max deviation / max|A| {err_fourier:.2e}")
    print(f"odd harmonics (should vanish): max|A_odd| / max|A| {odd_max:.2e}")
    for n, ax in zip(ORDERS, a_fs[0]):
        print(f"  n={n}  A_x={ax:+.6e}")

    out = RESULTS_DIR / "rigid_motion_example.npz"
    np.savez(
        out, t_s=t, a_timeseries=a_ts[0], a_exact=a_exact[0], orders=ORDERS,
        frequencies_hz=ORDERS * F_ROT, A_direct=a_fs, A_from_timeseries=a_from_ts,
        err_fourier=err_fourier, err_samples=err_samples, odd_max=odd_max,
        params=np.array([F_ROT, MASS, HALF_LENGTH, *TARGET, N_SAMPLES, ATOL_G]),
        params_names=np.array(["f_rot_hz", "mass_kg", "half_length_m", "x_m", "y_m",
                               "z_m", "n_samples", "atol_over_G"]),
        convention=np.array("C_n=(1/T) int a(t) exp[-2 pi i n f_rot (t-tref)] dt; "
                            "A_0=C_0, A_n=2C_n; tref=epoch=GPS 1400000000"),
        provenance=provenance("scripts/simulations/rigid_motion_example.py",
                              "constants in script",
                              {"t_s": "s", "a": "m s^-2", "A": "m s^-2",
                               "frequencies_hz": "Hz"},
                              "new computation with v0.2.0"),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

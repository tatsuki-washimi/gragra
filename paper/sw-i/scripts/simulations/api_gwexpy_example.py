"""High-level API, result records and GWexpy output (Listing 2, task-13).

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/api_gwexpy_example.npz. The code between the START/END
markers is printed in the paper as Listing 2 (scripts/extract_listing.py).
"""
from __future__ import annotations

from _provenance import RESULTS_DIR, provenance

# ---- START listing ----
import numpy as np
from astropy import units as u
from gragra.analytic.objects import fixed_axis_rotation, uniform_sphere
from gragra.geometry import Frame, Sphere
from gragra.gravity_sources import PointMassCloud, discretize, point_sum
from gragra.results import TimeSampling
from gragra.targets import TargetPoints

world = Frame("world")
targets = TargetPoints([[2.7, 0.3, -0.4], [0.0, 0.0, 3.0]] * u.m, ("A", "B"), world)

# (1) One target set, two models: closed form and discretized point sum.
sphere = Sphere([0, 0, 0] * u.m, 1.0 * u.m, world)
rho = 1000 * u.kg / u.m**3
exact = uniform_sphere(sphere, rho).at(targets).run()
numeric = point_sum(discretize(sphere, rho, 0.05 * u.m, max_points=None)).at(targets).run()
print(exact.acceleration - numeric.acceleration)    # Quantity [m/s2], rows A, B
print(exact.record)                    # backend, versions, G value, g_applications=1
print(exact.evaluation.formulas, exact.evaluation.references)  # pandas tables

# (2) Time series: a two-mass rotor at 0.5 Hz, returned as a GWexpy matrix.
rotor = PointMassCloud(np.array([100.0, 100.0]), np.array([[-1.0, 0, 0], [1.0, 0, 0]]))
epoch = (1_400_000_000, 0)                                      # GPS s, ns
rotation = fixed_axis_rotation(
    rotor, [0, 0, 1], np.pi * u.rad / u.s, frame=world, origin=[0, 0, 0] * u.m,
    angle0=0 * u.rad, angle_epoch=epoch,
    sampling=TimeSampling(epoch=epoch, dt=(1 / 32) * u.s, count=1024))
series = rotation.at(targets).run().acceleration   # TimeSeriesMatrix (target, xyz, t)
asd = series[0, 0].asd(fftlength=8)                # GWexpy/GWpy spectral methods
# ---- END listing ----

rel = np.max(np.abs((exact.acceleration - numeric.acceleration).to_value(u.m / u.s**2)),
             axis=1) / np.linalg.norm(exact.acceleration.to_value(u.m / u.s**2), axis=1)
peak = float(asd.frequencies.value[np.argmax(asd.value[1:]) + 1])
record = exact.record
print(f"relative max-component deviation per target: {rel}")
print(f"series shape {series.shape}, rows {list(series.rows.keys())}, "
      f"cols {list(series.cols.keys())}, ASD peak at {peak} Hz")
np.savez(
    RESULTS_DIR / "api_gwexpy_example.npz",
    rel_dev=rel, a_exact=exact.acceleration.to_value(u.m / u.s**2),
    a_numeric=numeric.acceleration.to_value(u.m / u.s**2),
    g_applications=np.array(record.g_applications), backend=np.array(record.backend),
    versions=np.array(str(dict(record.versions))),
    series_shape=np.array(series.shape), series_type=np.array(type(series).__name__),
    asd_f_hz=np.asarray(asd.frequencies.value), asd=np.asarray(asd.value),
    asd_peak_hz=np.array(peak),
    provenance=provenance("scripts/simulations/api_gwexpy_example.py",
                          "(none; parameters inline)",
                          {"a": "m s^-2", "asd": "m s^-2 Hz^-1/2", "f": "Hz"},
                          "new computation with v0.2.0"),
)

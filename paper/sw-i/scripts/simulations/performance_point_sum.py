"""Wall-clock time of GraGra's NumPy reference point summation.

Result class: new computation with v0.2.0 (PyPI gragra==0.2.0).
Writes data/results/performance_point_sum.npz; plotted/tabulated by
scripts/plotting/plot_performance_point_sum.py.
Best-of-`repeats` wall time per (observable, N sources, M targets) at a fixed chunk_size.
"""
from __future__ import annotations

import os
import time

import numpy as np
import yaml

import gragra
from gragra import WeightedPointSource

from _provenance import RESULTS_DIR, ROOT, provenance

CONFIG = ROOT / "configs" / "performance_point_sum.yaml"


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])
    obs_names = cfg["observables"]
    n_src, n_tgt = cfg["n_sources"], cfg["n_targets"]
    times = np.full((len(obs_names), len(n_src), len(n_tgt)), np.nan)
    for i, name in enumerate(obs_names):
        func = getattr(gragra, name)
        for j, n in enumerate(n_src):
            pos = rng.uniform(-100.0, 100.0, size=(n, 3))
            src = WeightedPointSource(pos, rng.uniform(1.0, 2.0, size=n))
            for k, m in enumerate(n_tgt):
                tgt = rng.uniform(200.0, 300.0, size=(m, 3))  # outside the source cube
                best = np.inf
                for _ in range(cfg["repeats"]):
                    t0 = time.perf_counter()
                    func(src, tgt, backend=cfg["backend"], chunk_size=cfg["chunk_size"])
                    best = min(best, time.perf_counter() - t0)
                times[i, j, k] = best
                print(f"{name} N={n} M={m}: {best:.4g} s ({n * m / best:.3g} pairs/s)")
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    prov = provenance(
        generator="scripts/simulations/performance_point_sum.py",
        config=str(CONFIG.relative_to(ROOT)),
        units={"wall_time_s": "s", "n_sources": "count", "n_targets": "count"},
        result_class="new computation with v0.2.0",
    )
    np.savez(
        RESULTS_DIR / "performance_point_sum.npz",
        provenance=np.array(prov),
        observables=np.array(obs_names),
        n_sources=np.array(n_src),
        n_targets=np.array(n_tgt),
        wall_time_s=times,
        cpu=np.array(cpu),
        cpu_count=np.array(os.cpu_count()),
        omp_num_threads=np.array(os.environ.get("OMP_NUM_THREADS", "unset")),
    )
    print("-> data/results/performance_point_sum.npz;", cpu)


if __name__ == "__main__":
    main()

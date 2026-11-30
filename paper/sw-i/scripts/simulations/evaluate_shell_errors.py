"""Evaluate saved finite-shell errors without repeating the point sums.

Result class: new computation with v0.2.0, post-processed saved result.
All operations use float64/complex128; normalisation is 4 pi G rho |xi|.
"""
import json
from pathlib import Path

import numpy as np
import yaml
from gragra import G_SI

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/results/validation_shell_pwave.npz"
CONFIG = ROOT / "configs/validation_shell_pwave.yaml"
OUTPUT = ROOT / "data/results/validation_shell_errors.npz"
TERMS = ("bulk", "inner_wall", "outer_boundary", "total")


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    scale = 4 * np.pi * G_SI * cfg["density_kg_m3"] * abs(cfg["displacement_m"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalisation must be finite and positive")
    with np.load(SOURCE, allow_pickle=False) as source:
        result = {"ka": source["ka"].copy()}
        for term in TERMS:
            error = np.linalg.norm(source[f"num_{term}"] - source[f"ana_{term}"], axis=-1)
            ref = np.linalg.norm(source[f"ana_{term}"], axis=-1)
            if not np.all(np.isfinite(error)) or not np.all(np.isfinite(ref)):
                raise ValueError(f"non-finite data: {term}")
            result[f"norm_{term}"] = error / scale
            result[f"rel_{term}"] = np.divide(error, ref, out=np.full_like(error, np.nan), where=ref != 0)
            i = np.argmin(ref)
            print(f"{term}: max normalized={np.max(error / scale):.6g}; "
                  f"smallest reference at ka={result['ka'][i]:.6g}, "
                  f"normalized error={error[i] / scale:.6g}, relative={result[f'rel_{term}'][i]:.6g}")
    result["provenance"] = np.array(json.dumps({
        "generator": "scripts/simulations/evaluate_shell_errors.py",
        "input": "data/results/validation_shell_pwave.npz",
        "config": "configs/validation_shell_pwave.yaml", "gragra": "0.2.0",
        "result_class": "new computation with v0.2.0",
        "units": {"ka": "dimensionless", "norm_*": "dimensionless", "rel_*": "dimensionless"},
        "zero_reference": "relative error is NaN", "scale_m_s2": scale,
    }))
    np.savez(OUTPUT, **result)


if __name__ == "__main__":
    main()

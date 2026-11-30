"""Provenance helpers shared by the paper's computation scripts.

Every result file records its generator, config, GraGra version, units and the
result class required by AGENTS.md.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results"

RESULT_CLASSES = (
    "re-plot of saved ENIGMA output",
    "new computation with v0.2.0",
    "dev or standalone script",
    "schematic",
)


def gragra_version_pypi() -> str:
    """Return the installed gragra version and require the PyPI 0.2.0 release."""
    version = md.version("gragra")
    if version != "0.2.0":
        raise RuntimeError(f"expected PyPI gragra==0.2.0, found {version}")
    return version


def provenance(generator: str, config: str, units: dict[str, str], result_class: str) -> str:
    """Return a JSON provenance string to store inside a result file."""
    if result_class not in RESULT_CLASSES:
        raise ValueError(f"unknown result class: {result_class}")
    record = {
        "generator": generator,
        "config": config,
        "gragra": gragra_version_pypi(),
        "result_class": result_class,
        "units": units,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    return json.dumps(record, sort_keys=True)

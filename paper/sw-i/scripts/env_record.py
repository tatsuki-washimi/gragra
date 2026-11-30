"""Record interpreter / key package versions and confirm gragra is the PyPI release."""
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

import gragra

PKGS = ["gragra", "gwexpy", "numpy", "scipy", "matplotlib", "astropy", "h5py", "pyyaml", "jupyterlab", "ipykernel"]
dist = md.distribution("gragra")
direct_url = dist.read_text("direct_url.json")  # present for editable / VCS / local installs
site = str(Path(gragra.__file__).resolve())
info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "versions": {p: md.version(p) for p in PKGS},
    "gragra_file": site,
    "gragra_is_pypi_release": direct_url is None and "site-packages" in site,
}
assert info["versions"]["gragra"] == "0.2.0", info["versions"]["gragra"]
assert info["gragra_is_pypi_release"], f"gragra is not a plain PyPI install: {site} {direct_url}"
out = Path(__file__).resolve().parents[1] / "data" / "results" / "env_record.json"
# gragra_file is machine-local; keep only the relative tail in the committed record
info["gragra_file"] = "site-packages/" + site.split("site-packages/")[-1]
out.write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info, indent=2))

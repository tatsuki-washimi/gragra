# GraGra SW-I paper reproduction assets

This directory contains paper-specific scripts, configurations and selected
saved results. No new scientific calculation was performed to assemble it.

## Environment

The results labelled as new computations use the PyPI release `gragra==0.2.0`.
The environment used for those calculations is recorded in the result provenance;
the lockfile records the paper environment. From this directory, one possible
setup is:

```sh
uv venv --python 3.12 .venv
uv sync --locked
.venv/bin/python scripts/env_record.py
```

The last command checks that the installed GraGra is the PyPI release and writes
an environment record under `data/results/`. Do not use a GraGra development
checkout to reproduce the v0.2.0 calculations.

## Saved results and figures

| Figure or table | Plotter or use | Saved inputs |
|---|---|---|
| Fig. 1 | `scripts/plotting/plot_architecture.py` | schematic |
| Fig. 2 | `scripts/plotting/plot_feature_examples.py` | `data/results/diagnostics_example.npz` |
| Fig. 3 | `scripts/plotting/plot_feature_examples.py` | `data/results/rigid_motion_example.npz`, `passage_fourier_example.npz` |
| Fig. 4 | `scripts/plotting/plot_schematics.py` | configurations; schematic |
| Fig. 5 | `scripts/plotting/plot_validation_static.py` | `data/results/validation_static.npz` |
| Fig. 6 | `scripts/plotting/plot_validation_shell_pwave.py` | `data/results/validation_shell_pwave.npz` |
| Figs. 7 and 8 | `scripts/plotting/plot_saved_enigma.py` | ENIGMA saved outputs; see below |
| Fig. 9 | `scripts/plotting/plot_detector_applications.py` | `data/results/detector_recompute.npz` |
| Table 10 | performance measurements | `data/results/performance_point_sum.npz` |

To redraw the figures with available saved inputs, create `figures/` and invoke
the appropriate plotter with `.venv/bin/python`, for example:

```sh
mkdir -p figures
.venv/bin/python scripts/plotting/plot_feature_examples.py
```

Plotters write PDFs and provenance JSON files under `figures/`. The files in
`data/results/` identify their generator, configuration, GraGra version and units.
Text-width artwork uses 390 TeX pt (approximately 137.2 mm) in the provisional preprint layout.
The detector calculation uses standalone exterior corrections and detector
conversions outside GraGra v0.2.0. The configurations describe idealized cases.

## ENIGMA-dependent inputs

Figs. 7 and 8 re-plot saved ENIGMA output from GraGra commit `566e324`; the library
code matches the v0.2.0 PyPI code except for a docstring. Their plotting script
expects these files in `data/input/external/enigma2026/results/`:

- `seismic_rayleigh_surface__flat_validation__prod.npz`
- `seismic_rayleigh_surface__case_asds__prod.npz`
- `acoustic__transfer_functions__v2__prod.npz`

These three files are included; they contain results generated from mock inputs,
not measured observations. Their generating notebooks are not included. The earlier
ENIGMA residual discussed in the paper depends on a separate saved external result
which is not included. Thus, these assets do not reproduce every claim in the paper.
`evaluate_darm_directions.py` additionally reads an external ENIGMA file when run
as a script; it is also imported for detector geometry constants.

## Scope

Credentials, restricted KAGRA data, private Drive configuration and the ENIGMA
archive are not included. The scripts and data are provided to document the
published calculations; a separate licence for these paper assets has not been
specified by the author.

"""Shared plotting helpers: apply the paper style and save PDF (+ optional PNG).

Figure widths (inches) use Elsevier's usual artwork widths (90 / 140 / 190 mm).
PROVISIONAL: the Astronomy and Computing guide for authors could not be fetched
(HTTP 403), so these are not verified against it. Change them here only.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDTH_SINGLE = 90 * MM
WIDTH_ONE_HALF = 140 * MM
WIDTH_DOUBLE = 190 * MM
# \textwidth of the current elsarticle preprint 12pt build (390 pt = 137.2 mm). All
# figures are included at this width. A figure drawn WIDTH_SINGLE wide is enlarged by
# about 1.5 (the reference layout of Figs. 6 and 8); schematics are drawn at this
# width so that their font sizes are the printed sizes. Provisional, like the widths above.
WIDTH_TEXT = 390 / 72.27 * 25.4 * MM
STYLE = Path(__file__).with_name("paper.mplstyle")
FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"


def use_style():
    plt.style.use(STYLE)


def figure(width=WIDTH_SINGLE, aspect=0.75, **kw):
    use_style()
    return plt.subplots(figsize=(width, width * aspect), **kw)


def panel_tag(ax, label, x=0.02, y=0.96, ha="left", va="top", **kw):
    """Panel label inside the axes (used instead of a title on stacked panels)."""
    kw.setdefault("fontsize", 9)
    kw.setdefault("bbox", dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
    return ax.text(x, y, label, transform=ax.transAxes, ha=ha, va=va, zorder=6, **kw)


RESULT_CLASSES = (
    "re-plot of saved ENIGMA output",
    "new computation with v0.2.0",
    "dev or standalone script",
    "schematic",
)


def save(fig, name, png=False, outdir=FIGURES_DIR, meta=None):
    """Save <outdir>/<name>.pdf (and .png if requested). Returns the PDF path.

    If `meta` is given it must contain `result_class` (one of RESULT_CLASSES),
    `plotter` and `inputs`; it is written to <outdir>/<name>.json next to the PDF.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / f"{name}.pdf"
    fig.savefig(pdf)
    if png:
        fig.savefig(outdir / f"{name}.png")
    if meta is not None:
        if meta.get("result_class") not in RESULT_CLASSES:
            raise ValueError(f"bad result_class in meta for {name}: {meta.get('result_class')}")
        for key in ("plotter", "inputs"):
            if key not in meta:
                raise ValueError(f"meta for {name} lacks {key}")
        (outdir / f"{name}.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return pdf

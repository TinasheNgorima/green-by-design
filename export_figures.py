"""Export the chapter's two figures in Springer submission formats.

Run from the exp1_energy folder, in the exp1 environment, with e1_05_figures.py and
e2_04_breakeven.py in the same folder (as when you made the figures):

    python export_figures.py --exp1-cells results/exp1/cells.csv

It redraws the figures from the existing result CSVs (nothing is re-measured) using the plotting
functions of those two scripts unchanged, and writes to results/figures_springer/:

    Fig1.eps / Fig1.pdf   energy vs accuracy (e1_05 "fig2_energy_accuracy"), vector, fonts embedded
    Fig1.tif / Fig1.png   same figure, 1200 dpi, RGB, white background
    Fig2.eps / Fig2.pdf   break-even (e2_04 "fig_breakeven"), vector, fonts embedded
    Fig2.tif / Fig2.png   same figure, 1200 dpi

Springer's book guidelines ask for EPS with embedded fonts for line graphics; TIFF is the bitmap
format (colour diagrams >= 600 dpi, line art >= 1200 dpi). Submit the EPS (or PDF) first; the
TIFF/PNG are for the Word file and as a fallback.
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
import importlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

DPI = 1200
_orig_savefig = Figure.savefig


def make_exporter(out: Path, stem: str):
    """Replace Figure.savefig for one call of a plotting function: the script's own png/pdf calls
    are swallowed, and on its pdf call the figure is written in the Springer formats instead."""

    def savefig(self, fname, *args, **kw):
        if not str(fname).lower().endswith(".pdf"):
            return  # the script saves png then pdf; export once, on the pdf call
        kw.pop("dpi", None)
        kw.pop("format", None)
        with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
            _orig_savefig(self, out / f"{stem}.pdf", *args, format="pdf", **kw)
            _orig_savefig(self, out / f"{stem}.eps", *args, format="eps", **kw)
            buf = io.BytesIO()
            _orig_savefig(self, buf, *args, format="png", dpi=DPI, facecolor="white", **kw)
        buf.seek(0)
        im = Image.open(buf)
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        rgb.save(out / f"{stem}.png", dpi=(DPI, DPI))
        rgb.save(out / f"{stem}.tif", dpi=(DPI, DPI), compression="tiff_lzw")
        w_mm = rgb.size[0] / DPI * 25.4
        print(f"  {stem}: pdf, eps, png, tif  ({rgb.size[0]} x {rgb.size[1]} px at {DPI} dpi = {w_mm:.0f} mm wide)")

    return savefig


def fig1(results_exp1: Path, out: Path, k: int):
    import pandas as pd
    e1 = importlib.import_module("e1_05_figures")
    e1.STAT = "median"  # chapter uses medians of the three repeats
    summ = pd.read_csv(results_exp1 / "summary.csv")
    acc = pd.read_csv(results_exp1 / "accuracy_summary.csv")
    acc["primary"] = acc["primary"].astype(str).str.lower().eq("true")
    Figure.savefig = make_exporter(out, "Fig1")
    try:
        e1.fig2(summ, acc, out, "energy", k)
    finally:
        Figure.savefig = _orig_savefig


def fig2(summary_exp2: Path, cells: Path | None, out: Path):
    e2 = importlib.import_module("e2_04_breakeven")
    d = e2.load_runs(summary_exp2)
    C = e2.load_c(summary_exp2)
    c = e2.load_cells(cells, None) if cells else None
    r = e2.per_run(d, C)
    fits = e2.fits_from_cells(c) if c is not None else e2.fits_fallback()
    Figure.savefig = make_exporter(out, "Fig2")
    try:
        e2.figure(c, fits, r, [1, 5, 10], out)
    finally:
        Figure.savefig = _orig_savefig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1", default="results/exp1")
    ap.add_argument("--exp2-summary", default="results/exp2/summary")
    ap.add_argument("--exp1-cells", default="results/exp1/cells.csv",
                    help="Exp 1 per-repeat cells (as used for the chapter's Fig. 2)")
    ap.add_argument("--out", default="results/figures_springer")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = Path(a.exp1_cells)
    if not cells.is_file():
        raise SystemExit(f"{cells} not found: pass --exp1-cells with the file used for the chapter's Fig. 2")
    print("Writing to", out)
    fig1(Path(a.exp1), out, a.k)
    fig2(Path(a.exp2_summary), cells, out)


if __name__ == "__main__":
    main()

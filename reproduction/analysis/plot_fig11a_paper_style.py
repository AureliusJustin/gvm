#!/usr/bin/env python3
"""Draw our Fig 11a in the paper's exact style, using the artifact's own
plots/draw_performance_bar.py, so it can sit next to the published figure.

The artifact assigns hatches by position, so with TGS/xsched absent every
method would get a different hatch than in the paper. This wrapper pins the
paper's hatch per method and gives static GVM (not in the paper) its own color.

Usage:
  plot_fig11a_paper_style.py --input <dir named vllm+diffusion> --output <out dir> \
      [--plots-dir repos/gvm-main/plots]
Writes <out dir>/vllm+diffusion_performance_bar.pdf and .png.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402

# Hatches as in the paper's Fig 11 legend; GVM (static) is extra.
PAPER_HATCH = {"MIG": "-", "TGS": "/", "GPreempt": "\\", "xsched": "x",
               "GVM": ".", "GVMFT": "o", "GVMAC": "+"}

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--plots-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plots"))
a = ap.parse_args()

sys.path.insert(0, os.path.abspath(a.plots_dir))
import draw_performance_bar as d  # noqa: E402

_, _, order, _ = d.load_data(a.input)
d.HATCH_PATTERNS = [PAPER_HATCH[m] for m in order if m != "exclusive"]
d.METHOD_COLORS["GVM"] = "tab:purple"

_save = matplotlib.figure.Figure.savefig
def savefig_with_png(self, fname, *args, **kw):  # also write a PNG next to the PDF
    _save(self, fname, *args, **kw)
    if str(fname).endswith(".pdf"):
        _save(self, str(fname)[:-4] + ".png", *args, **{**kw, "dpi": 200})
matplotlib.figure.Figure.savefig = savefig_with_png

os.makedirs(a.output, exist_ok=True)
sys.argv = ["draw_performance_bar.py", "--input", a.input, "--output", a.output]
d.main()

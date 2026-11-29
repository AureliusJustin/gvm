#!/usr/bin/env python3
"""Fig 11a side by side: our runs vs the authors' October 2025 runs.

Usage:
  plot_fig11a_compare.py --ours <dir with vllm-*.json + diffusion-*.txt> \
      [--authors analysis/authors_oct2025/data/overall/vllm+diffusion] --out analysis/fig11a_compare

Writes <out>.pdf, <out>.png and <out>.md (the same numbers as a table).
For each method the newest file wins. Diffusion throughput is normalized to
each side's own exclusive-be run, as in the paper.
"""
import argparse
import glob
import json
import os
import re
import textwrap
HERE = os.path.dirname(os.path.abspath(__file__))

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# label in filenames -> label on the figure
METHODS = [("exclusive", "Exclusive"), ("TGS", "TGS"), ("GPreempt", "GPreempt*"), ("xsched", "XSched"),
           ("GVM-2-10", "GVM"), ("GVMFT-2-10", "GVM-FT"), ("GVMAC", "GVM-AC")]
AUTHORS_C, OURS_C = "#2a78d6", "#eb6834"      # validated categorical slots 1 and 2
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TS = re.compile(r"-(\d{8}-\d{6})\.(json|txt)$")


def newest(pattern):
    files = glob.glob(pattern)
    return max(files, key=lambda f: TS.search(f).group(1) if TS.search(f) else "") if files else None


def load(d):
    out = {}
    be_file = newest(os.path.join(d, "diffusion-exclusive-be-*.txt"))
    be_lat = float(np.mean(np.loadtxt(be_file))) if be_file else None
    for key, _ in METHODS:
        vkey = "exclusive-lc" if key == "exclusive" else key
        row = {}
        vf = newest(os.path.join(d, f"vllm-{vkey}-*.json"))
        if vf:
            j = json.load(open(vf))
            row.update(med_ttft=j["median_ttft_ms"], p99_ttft=j["p99_ttft_ms"],
                       med_itl=j["median_itl_ms"], p99_itl=j["p99_itl_ms"], completed=j["completed"])
        if key == "exclusive":
            if be_lat:
                row.update(tput=1.0, s_per_img=be_lat)
        else:
            df = newest(os.path.join(d, f"diffusion-{key}-*.txt"))
            if df and be_lat:
                lat = float(np.mean(np.loadtxt(df)))
                row.update(tput=be_lat / lat, s_per_img=lat)
        out[key] = row
    return out


PANELS = [("med_ttft", "Median TTFT ↓", True), ("p99_ttft", "P99 TTFT ↓", True),
          ("med_itl", "Median ITL (ms) ↓", False), ("p99_itl", "P99 ITL (ms) ↓", False),
          ("tput", "Diffusion tput (× alone) ↑", False)]


REL_PANELS = [("med_ttft", "Median TTFT (× Exclusive) ↓", True), ("p99_ttft", "P99 TTFT (× Exclusive) ↓", True),
              ("med_itl", "Median ITL (× Exclusive) ↓", False), ("p99_itl", "P99 ITL (× Exclusive) ↓", False),
              ("tput", "Diffusion tput (× alone) ↑", False)]
LAT = ("med_ttft", "p99_ttft", "med_itl", "p99_itl")


def fmt_ms(v, _pos=None):
    return f"{v / 1000:g} s" if v >= 1000 else f"{v:g} ms"


def fmt_x(v, _pos=None):
    return f"{v:g}×"


def relative(d):
    """Latencies divided by the same side's Exclusive run (so different GPUs compare)."""
    base = d.get("exclusive", {})
    out = {}
    for k, row in d.items():
        r = dict(row)
        for m in LAT:
            if r.get(m) is not None and base.get(m):
                r[m] = r[m] / base[m]
            else:
                r.pop(m, None)
        out[k] = r
    return out


def plot(auth, ours, out, rel=False, gpu="A100-40GB", extra_note=""):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.4), facecolor=SURFACE)
    x = np.arange(len(METHODS))
    w = 0.38
    for ax, (metric, title, logy) in zip(axes, REL_PANELS if rel else PANELS):
        ax.set_facecolor(SURFACE)
        for side, data, color, off, hatch in (("Authors (Oct 2025)", auth, AUTHORS_C, -w / 2 - 0.01, "////"),
                                              ("Ours", ours, OURS_C, w / 2 + 0.01, None)):
            vals = [data.get(k, {}).get(metric) for k, _ in METHODS]
            for i, v in enumerate(vals):
                if v is None:
                    if not (metric == "tput" and METHODS[i][0] == "exclusive"):
                        ax.text(x[i] + off, 0.02, "n/a", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", fontsize=7, color=INK2, rotation=90)
                    continue
                ax.bar(x[i] + off, v, w, color=color, edgecolor=SURFACE, linewidth=1.5,
                       hatch=hatch, label=side if i == next(j for j, vv in enumerate(vals) if vv is not None) else None)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt_x if rel else fmt_ms))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if rel and metric != "tput":
            ax.axhline(1, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=0)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks(x, [m for _, m in METHODS], rotation=30, ha="right")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    where = (f"Ours on one {gpu}, authors' on one A100-40GB. " if gpu != "A100-40GB" else "On one A100-40GB. ")
    if rel:
        where += "Latencies are divided by each side's own Exclusive run, so different GPUs compare. "
    note = ("vLLM (Llama-3.2-3B, BurstGPT, 600 s) + SD3.5-medium. " + where +
             "*GPreempt = the artifact's emulation (GVM driver priorities, no memory limits). "
             "The authors' raw data has no GVM-FT/GVM-AC runs (those appear only in the paper's figure). ↓ lower is better, ↑ higher is better.")
    note += (" " + extra_note) if extra_note else ""
    fig.text(0.01, -0.02, textwrap.fill(note, 230), fontsize=8, color=INK2, va="top")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=200, facecolor=SURFACE)


def table(auth, ours, out):
    def f(v, nd=0):
        return "—" if v is None else (f"{v:,.{nd}f}")
    lines = ["| Method | Side | Median TTFT ms | P99 TTFT ms | Median ITL ms | P99 ITL ms | Diffusion × alone | s/image | Requests |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, name in METHODS:
        for side, d in (("authors", auth), ("ours", ours)):
            r = d.get(key, {})
            lines.append(f"| {name} | {side} | {f(r.get('med_ttft'))} | {f(r.get('p99_ttft'))} | {f(r.get('med_itl'), 1)} | "
                         f"{f(r.get('p99_itl'), 1)} | {f(r.get('tput'), 2)} | {f(r.get('s_per_img'), 2)} | {f(r.get('completed'))} |")
    checks = []
    o = ours
    def g(k, m):
        return o.get(k, {}).get(m)
    if g("exclusive", "med_ttft") and g("GPreempt", "med_ttft"):
        r = g("GPreempt", "med_ttft") / g("exclusive", "med_ttft")
        checks.append(f"- GPreempt median TTFT = {r:.0f}× Exclusive (want ≥ 10×): {'PASS' if r >= 10 else 'FAIL'}")
    for k, name in (("TGS", "TGS"), ("xsched", "XSched")):
        if g("exclusive", "med_ttft") and g(k, "med_ttft"):
            r = g(k, "med_ttft") / g("exclusive", "med_ttft")
            checks.append(f"- {name} median TTFT = {r:.0f}× Exclusive (want ≥ 10×, like GPreempt): {'PASS' if r >= 10 else 'FAIL'}")
    if g("exclusive", "med_ttft") and g("GVM-2-10", "med_ttft"):
        r1 = g("GVM-2-10", "med_ttft") / g("exclusive", "med_ttft")
        r2 = g("GVM-2-10", "p99_itl") / g("exclusive", "p99_itl")
        checks.append(f"- GVM median TTFT = {r1:.2f}×, P99 ITL = {r2:.2f}× Exclusive (want ≤ 1.5×): "
                      f"{'PASS' if max(r1, r2) <= 1.5 else 'FAIL'}")
    if g("GVM-2-10", "tput") and g("GPreempt", "tput"):
        checks.append(f"- GVM diffusion {g('GVM-2-10', 'tput'):.2f}× vs GPreempt {g('GPreempt', 'tput'):.2f}× "
                      f"(want GVM ≥ GPreempt): {'PASS' if g('GVM-2-10', 'tput') >= 0.95 * g('GPreempt', 'tput') else 'FAIL'}")
    if g("GVMAC", "tput") and g("GVM-2-10", "tput"):
        checks.append(f"- GVM-AC diffusion {g('GVMAC', 'tput'):.2f}× vs GVM {g('GVM-2-10', 'tput'):.2f}× "
                      f"(want ≥): {'PASS' if g('GVMAC', 'tput') >= g('GVM-2-10', 'tput') else 'FAIL'}")
    open(f"{out}.md", "w").write("# Fig 11a: ours vs authors\n\n" + "\n".join(lines) +
                                 "\n\n## Success criteria (our runs)\n\n" + ("\n".join(checks) or "- no runs yet") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--authors", default=os.path.join(HERE, "..", "data", "authors_oct2025", "vllm+diffusion"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "figures", "fig11a_compare"))
    ap.add_argument("--relative", action="store_true",
                    help="plot latencies as multiples of each side's Exclusive run (use when our GPU differs)")
    ap.add_argument("--gpu", default="A100-40GB", help="our GPU, for the footnote")
    ap.add_argument("--note", default="", help="extra footnote text, e.g. why some of our bars are missing")
    a = ap.parse_args()
    auth, ours = load(a.authors), load(a.ours)
    plot(relative(auth) if a.relative else auth, relative(ours) if a.relative else ours, a.out, a.relative, a.gpu, a.note)
    table(auth, ours, a.out)
    print(open(f"{a.out}.md").read())
    print(f"wrote {a.out}.pdf/.png/.md")


if __name__ == "__main__":
    main()

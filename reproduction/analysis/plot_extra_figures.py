#!/usr/bin/env python3
"""Extra figures for the GVM Fig 11a reproduction, from data already collected.

  fig14_slo_vs_throughput   the paper's Fig 14 (vLLM SLO attainment vs diffusion throughput),
                            authors' raw data and ours, computed like plots/draw_pareto.py
  ttft_over_trace           median TTFT along the trace window, authors vs ours
  dynamic_policy_timeline   GVM-FT / GVM-AC scheduler state and vLLM TTFT over time (ours)
  latency_cdfs              TTFT and inter-token latency CDFs, authors vs ours
  diffusion_image_times     per-image diffusion time per configuration, authors vs ours
  mechanism_probes          compute-priority shares, memory-limit enforcement, freeze

Result files are found by name (vllm-<label>-<ts>.json[.gz], diffusion-<label>-<ts>.txt) in the
directories given; each --ours/--authors option takes several directories, searched in order.

Our benchmark stored per-request results in completion order, so each request is placed on the
trace by its prompt length (and output length when needed); requests that can't be placed uniquely
(~13%; ~32% for XSched) are left out of the time-resolved figures only.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Method identity follows the paper's figures (tab10 order, plots/draw_*.py).
PAL = plt.get_cmap("tab10").colors
M = {  # file label -> (display, color, marker)
    "exclusive": ("Exclusive", "#d62728", None),
    "TGS": ("TGS", PAL[0], "o"),
    "GPreempt": ("GPreempt", PAL[1], "s"),
    "xsched": ("XSched", PAL[2], "^"),
    "GVM-2-10": ("GVM", "tab:purple", "D"),
    "GVMFT-2-10": ("GVM-FT", "tab:pink", "D"),
    "GVMAC": ("GVM-AC", "tab:brown", "D"),
}
ORDER = ["exclusive", "TGS", "GPreempt", "xsched", "GVM-2-10", "GVMFT-2-10", "GVMAC"]
AUTH_C, OURS_C = "#2a78d6", "#eb6834"  # same two slots as fig11a_compare_relative
INK2, GRID = "#52514e", "#e4e3df"
TS = re.compile(r"-(\d{8}-\d{6})\.(json|json\.gz|txt)$")

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def find(dirs, app, label):
    """Newest result file for app/label across dirs (first dir that has one wins)."""
    for d in dirs:
        pats = [f"{app}-{label}-*.json", f"{app}-{label}-*.json.gz"] if app == "vllm" else [f"{app}-{label}-*.txt"]
        files = [f for p in pats for f in glob.glob(os.path.join(d, p))]
        files = [f for f in files if TS.search(os.path.basename(f)) and
                 re.fullmatch(rf"{app}-{re.escape(label)}-\d{{8}}-\d{{6}}\.(json|json\.gz|txt)", os.path.basename(f))]
        if files:
            return max(files, key=lambda f: TS.search(f).group(1))
    return None


def load_json(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return json.load(f)


def vllm(dirs, label, need_itls=False):
    lab = "exclusive-lc" if label == "exclusive" else label
    for d in dirs:
        f = find([d], "vllm", lab)
        if not f:
            continue
        j = load_json(f)
        if need_itls and "itls" not in j:
            continue
        return j
    return None


def diffusion(dirs, label):
    lab = "exclusive-be" if label == "exclusive" else label
    f = find(dirs, "diffusion", lab)
    return np.loadtxt(f, ndmin=1) if f else None


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def footnote(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=8.5, color=INK2, ha="left", va="top", wrap=True)


# ---------------------------------------------------------------- trace placement
class Trace:
    def __init__(self, path, n=4000):
        rows = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["Model"] != "GPT-4" or int(r["Response tokens"]) <= 0:
                    continue
                rows.append((float(r["Timestamp"]), int(r["Request tokens"]), int(r["Response tokens"])))
                if len(rows) >= n:
                    break
        rows.sort()
        self.ts = np.array([r[0] for r in rows]) - rows[0][0]
        self.rows = rows
        self.by_in = defaultdict(list)
        for i, (_, a, _b) in enumerate(rows):
            self.by_in[a].append(i)

    def place(self, j):
        """(trace index, ttft s) for requests placed uniquely; failed requests (ttft 0) dropped."""
        s = j.get("scheduled_s") or []
        if len(s) == len(j["ttfts"]) and all(a <= b for a, b in zip(s, s[1:])):
            return self.in_order(j)  # fixed benchmark: results are already in arrival order
        out = []
        for a, b, t in zip(j["input_lens"], j["output_lens"], j["ttfts"]):
            c = self.by_in.get(a, [])
            if len(c) > 1:
                c = [i for i in c if self.rows[i][2] == b]
            if len(c) == 1 and t > 0:
                out.append((c[0], t))
        return np.array(sorted(out))

    def in_order(self, j):
        """Authors' benchmark kept arrival order: request k is trace index k."""
        t = np.array(j["ttfts"])
        idx = np.arange(len(t))
        keep = t > 0
        return np.column_stack([idx[keep], t[keep]])


# ---------------------------------------------------------------- F1: paper Fig 14
def slo_attainment(j, slo_s):
    """plots/draw_pareto.py: share of requests whose TTFT <= slo; failed requests count as misses."""
    t = np.array(j["ttfts"])
    return float(np.sum((t > 0) & (t <= slo_s)) / max(len(t), 1))


def gvm_static_system(label):
    # same filter as draw_pareto.get_system for static GVM points
    if not label.startswith("GVM-"):
        return None
    if label.startswith("GVM-2") and label.endswith("16G"):
        return None
    if label.endswith("10-2") or label.endswith("8-2") or "-28G" in label:
        return None
    return "GVM"


def fig14(args):
    have_paper = bool(args.paper_fig14 and os.path.exists(args.paper_fig14))
    fig, all_axes = plt.subplots(1, 3 if have_paper else 2, figsize=(15.5 if have_paper else 10.5, 4.9),
                                 gridspec_kw={"width_ratios": [1.05, 1, 1] if have_paper else [1, 1]})
    if have_paper:
        a0 = all_axes[0]
        a0.imshow(plt.imread(args.paper_fig14))
        a0.axis("off")
        a0.set_title("(a) Paper, Figure 14 (as published)", loc="left")
        axes = all_axes[1:]
    else:
        axes = all_axes
    panels = [("(b) Authors' raw data, recomputed (A100-40GB)", args.authors_pareto + args.authors, True),
              (f"(c) Ours (RTX 6000 Ada, 40 GB, replay speed {args.ours_speed:g})", args.ours, False)]
    rows = []
    for ax, (title, dirs, authors) in zip(axes, panels):
        ex = vllm(dirs, "exclusive")
        slo = ex["p99_ttft_ms"] / 1000
        be = float(np.mean(diffusion(dirs, "exclusive")))
        pts = {}
        for lab in ["TGS", "GPreempt", "xsched", "GVM-2-10", "GVMFT-2-10", "GVMAC"]:
            j, d = vllm(dirs, lab), diffusion(dirs, lab)
            if j is not None and d is not None:
                pts[lab] = (100 * slo_attainment(j, slo), be / float(np.mean(d)))
        curve = []
        sweep_dirs = args.authors_pareto if authors else dirs
        for sd in sweep_dirs:  # static GVM configurations (priority / memory sweep)
            files = glob.glob(os.path.join(sd, "vllm-GVM-*.json*"))
            for f in files:
                lab = re.sub(r"^vllm-|-\d{8}-\d{6}\.json(\.gz)?$", "", os.path.basename(f))
                if gvm_static_system(lab) and lab not in [c[2] for c in curve]:
                    j, d = vllm([sd], lab), diffusion([sd], lab)
                    if j is not None and d is not None:
                        curve.append((100 * slo_attainment(j, slo), be / float(np.mean(d)), lab))
            if files:
                break
        if not authors and len(curve) < 2:
            curve = []
        if curve and not authors:
            for x, y, lab in curve:
                pr = lab.split("-", 1)[1].replace("-", "/")
                ax.annotate(pr, (x, y), xytext=(0, -13), textcoords="offset points", fontsize=8,
                            color="#4b2a7a", ha="center")
        if not authors and args.ours_repeats:
            for lab in ["TGS", "GPreempt", "xsched", "GVM-2-10", "GVMFT-2-10", "GVMAC"]:
                for rd in args.ours_repeats:
                    j, d = vllm([rd], lab), diffusion([rd], lab)
                    if j is not None and d is not None:
                        x_, y_ = 100 * slo_attainment(j, slo), be / float(np.mean(d))
                        ax.scatter([x_], [y_], facecolors="white", edgecolors=M[lab][1], marker=M[lab][2],
                                   s=70, linewidths=1.6, zorder=3)
                        rows.append((title, M[lab][0] + " (repeat)", x_, y_))
        if curve:
            c = sorted(curve)
            ax.plot([p[0] for p in c], [p[1] for p in c], color="tab:purple", lw=1.8, alpha=0.6, zorder=1)
            ax.scatter([p[0] for p in c], [p[1] for p in c], color="tab:purple", marker="D", s=55,
                       edgecolors="black", linewidths=0.8, alpha=0.85, zorder=2)
        for lab, (x, y) in pts.items():
            name, col, mk = M[lab]
            rows.append((title, name, x, y))
            if lab == "GVM-2-10" and curve:
                continue  # already on the static-GVM curve
            ax.scatter([x], [y], color=col, marker=mk, s=80, edgecolors="black", linewidths=0.9, zorder=3)
            if not authors and lab in args.label_points:  # label only where points cluster
                off = {"GVMAC": (-10, -6), "GPreempt": (-2, 16), "GVMFT-2-10": (8, 12), "GVM-2-10": (6, -14),
                       "TGS": (8, -4), "xsched": (8, -4)}.get(lab, (6, 6))
                ax.annotate(f"{name}\n{x:.0f}%, {y:.2f}×", (x, y), xytext=off, textcoords="offset points",
                            fontsize=8.5, color="#333333", ha="right" if off[0] < 0 else "left",
                            va="bottom" if off[1] > 0 else "top")
        ax.set_title(f"{title}\nSLO = vLLM-alone P99 TTFT = {slo:.2f} s", loc="left")
        ax.set_xlim(0, 101)
        ax.set_ylim(0, 1)
        ax.set_xlabel("vLLM SLO attainment (%)")
        ax.set_ylabel("Diffusion throughput (× alone)")
        ax.grid(True, linestyle="--", alpha=0.6)
    handles = [Line2D([], [], color=M[k][1], marker=M[k][2], ls="None", ms=8, mec="black", label=M[k][0])
               for k in ["TGS", "GPreempt", "xsched", "GVM-2-10", "GVMFT-2-10", "GVMAC"]]
    handles.append(Line2D([], [], color="tab:purple", lw=1.8, alpha=0.6, label="GVM, static sweep"))
    if args.ours_repeats:
        handles.append(Line2D([], [], color=INK2, marker="o", mfc="white", ls="None", ms=8, label="repeat run (hollow)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.07))
    footnote(fig, "Computed like the artifact's plots/draw_pareto.py: a request meets the SLO if its TTFT is at most "
             "vLLM-alone's P99 TTFT; failed requests count as misses; throughput is normalized to diffusion alone. "
             "The authors' raw data has no GVM-FT/GVM-AC runs (only the paper's figure has them). "
             + args.fig14_note + " Paper figure: CC BY 4.0, Liu et al., ASPLOS '27.")
    fig.tight_layout()
    save(fig, args.out, "fig14_slo_vs_throughput")
    return rows


# ---------------------------------------------------------------- F2: TTFT along the trace
def ttft_over_trace(args, trace):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    nb = 20
    for ax, (title, dirs, authors, scale) in zip(axes, [
            ("Authors (A100, replay speed 200)", args.authors, True, 200.0),
            (f"Ours (RTX 6000 Ada, replay speed {args.ours_speed:g})", args.ours, False, args.ours_speed)]):
        span = None
        for lab in ORDER:
            j = vllm(dirs, lab)
            if j is None:
                continue
            p = trace.in_order(j) if authors else trace.place(j)
            n_req = 3256
            span = trace.ts[n_req - 1]
            pos = 100 * trace.ts[p[:, 0].astype(int)] / span
            edges = np.linspace(0, 100, nb + 1)
            k = np.clip(np.digitize(pos, edges) - 1, 0, nb - 1)
            med = [np.median(p[k == b, 1]) * 1000 if np.any(k == b) else np.nan for b in range(nb)]
            mid = (edges[:-1] + edges[1:]) / 2
            name, col, _ = M[lab]
            ax.plot(mid, med, color=col, lw=2.2 if lab == "exclusive" else 1.6,
                    ls="--" if lab == "exclusive" else "-", label=name, marker="o", ms=3)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Position in the trace window (%)")
        ax.set_xlim(0, 100)
    axes[0].set_ylabel("Median TTFT per 5% of the window (ms)")
    axes[0].axhline(1000, color=INK2, lw=0.8, ls=":")
    axes[1].axhline(1000, color=INK2, lw=0.8, ls=":")
    axes[1].text(1, 1150, "1 s", color=INK2, fontsize=9)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
    footnote(fig, "Both runs replay the same 3,256-request BurstGPT window. Ours: requests are placed on the trace by "
             "prompt/output length (87% placed; 62% for XSched, which also left ~1,250 requests unfinished). "
             "Gaps = windows with no finished requests.")
    fig.tight_layout()
    save(fig, args.out, "ttft_over_trace")


# ---------------------------------------------------------------- F3: dynamic policies over time
STATE_C = {"UNLIMITED": "#f4b183", "LIMITED": "#ffe699", "PREEMPTED": "#c9c9c9"}


def read_sched(path):
    with open(path) as f:
        r = list(csv.DictReader(f))
    t = np.array([float(x["time_s"]) for x in r])
    sub = np.array([float(x["submitted"]) for x in r])
    return r, t, sub


def policy_timeline(args, trace):
    runs = [("GVM-FT", "GVMFT-2-10"), ("GVM-AC", "GVMAC")]
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.2), sharex="col",
                             gridspec_kw={"height_ratios": [2.4, 0.55, 1.2]})
    for c, (name, lab) in enumerate(runs):
        ts = re.search(r"(\d{8}-\d{6})", os.path.basename(find(args.ours, "vllm", lab))).group(1)
        sched = glob.glob(os.path.join(args.sched, f"scheduler-{lab}-{ts}.csv"))
        if not sched:
            print("no scheduler log for", lab)
            continue
        r, t, sub = read_sched(sched[0])
        # vLLM's first kernel after warm-up marks the first request; align the trace there
        idle = sub[np.searchsorted(t, 5.0)] if len(sub) else 0
        t0 = t[np.argmax(sub > idle)] if np.any(sub > idle) else 0.0
        j = vllm(args.ours, lab)
        p = trace.place(j)
        arr = trace.ts[p[:, 0].astype(int)] / 120.0 + t0
        ax = axes[0, c]
        slo = vllm(args.ours, "exclusive")["p99_ttft_ms"]
        ok = p[:, 1] * 1000 <= slo
        ax.scatter(arr[ok], p[ok, 1] * 1000, s=5, color=M[lab][1], alpha=0.55, lw=0, label="request (meets SLO)")
        ax.scatter(arr[~ok], p[~ok, 1] * 1000, s=9, color="#d62728", alpha=0.8, lw=0, label="request (misses SLO)")
        ax.axhline(slo, color=INK2, lw=0.8, ls="--")
        ax.text(t[-1], slo * 1.15, f"SLO {slo:.0f} ms", ha="right", color=INK2, fontsize=9)
        ax.set_yscale("log")
        ax.set_title(name, loc="left", fontsize=13, fontweight="bold")
        if c == 0:
            ax.set_ylabel("vLLM TTFT (ms)")
        lim_ = np.array([int(x["lc_limit_high"]) for x in r])
        ch = np.nonzero(np.diff(lim_))[0]
        if len(ch):
            tc = t[ch[0] + 1]
            ax.axvline(tc, color="tab:purple", lw=1, ls=":")
            ax.annotate(f"vLLM limit raised {lim_[ch[0]] / 1e9:.0f} → {lim_[ch[0] + 1] / 1e9:.0f} GB as the\n"
                        f"first burst arrives, then switched {len(ch)} times;\nworst TTFT {p[:, 1].max():.0f} s",
                        (tc, slo * 1.05), xytext=(0.52, 0.30), textcoords="axes fraction",
                        fontsize=9, color="#333333", va="top",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID),
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
        # state band
        ax = axes[1, c]
        st = [x["state"] for x in r]
        start = 0
        for i in range(1, len(st) + 1):
            if i == len(st) or st[i] != st[start]:
                ax.axvspan(t[start], t[i - 1], color=STATE_C.get(st[start], "white"), lw=0)
                start = i
        ax.set_yticks([])
        ax.grid(False)
        if c == 0:
            ax.set_ylabel("diffusion", rotation=0, ha="right", va="center")
        # memory limit
        ax = axes[2, c]
        lim = np.array([int(x["lc_limit_high"]) for x in r]) / 1e9
        ax.step(t, lim, where="post", color="tab:purple", lw=1.8)
        ax.set_ylim(0, 45)
        ax.set_xlabel("Time since the scheduler started (s)")
        if c == 0:
            ax.set_ylabel("vLLM memory\nlimit (GB)")
        for a in axes[:, c]:
            a.set_xlim(0, t[-1])
    handles = [Line2D([], [], marker="o", ls="None", color=INK2, alpha=0.6, ms=4, label="vLLM request (meets SLO)"),
               Line2D([], [], marker="o", ls="None", color="#d62728", ms=5, label="misses SLO"),
               Line2D([], [], color=INK2, ls="--", lw=0.8, label="SLO (vLLM-alone P99 TTFT)")]
    handles += [Patch(color=STATE_C[k], label=f"diffusion {k.lower()}") for k in STATE_C]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.035))
    footnote(fig, "From the scheduler's own trace (exp/launch_scheduler.py, 10 Hz). vLLM requests are placed on the "
             "scheduler's clock at the first kernel vLLM submitted after warm-up (alignment within a few seconds). "
             + args.timeline_note)
    fig.tight_layout()
    save(fig, args.out, "dynamic_policy_timeline")


# ---------------------------------------------------------------- F4: CDFs
def cdf(ax, v, **kw):
    v = np.sort(np.asarray(v))
    if len(v) > 20000:
        v = v[np.linspace(0, len(v) - 1, 20000).astype(int)]
    ax.plot(v, np.linspace(0, 100, len(v)), **kw)


def latency_cdfs(args):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for c, (title, dirs) in enumerate([("Authors (A100)", args.authors), ("Ours (RTX 6000 Ada)", args.ours)]):
        for lab in ORDER:
            j = vllm(dirs, lab, need_itls=True)
            if j is None:
                continue
            name, col, _ = M[lab]
            kw = dict(color=col, lw=2.2 if lab == "exclusive" else 1.5, ls="--" if lab == "exclusive" else "-", label=name)
            t = np.array(j["ttfts"])
            cdf(axes[0, c], t[t > 0] * 1000, **kw)
            itl = np.concatenate([np.asarray(x) for x in j["itls"] if len(x)]) * 1000
            cdf(axes[1, c], itl, **kw)
        axes[0, c].set_title(f"{title}: time to first token", loc="left")
        axes[1, c].set_title(f"{title}: inter-token latency", loc="left")
        for r in (0, 1):
            axes[r, c].set_xscale("log")
            axes[r, c].set_ylim(0, 100)
            axes[r, c].axhline(99, color=INK2, lw=0.7, ls=":")
        axes[0, c].set_xlabel("TTFT (ms)")
        axes[1, c].set_xlabel("ITL (ms)")
        axes[0, c].set_xlim(10, 1e6)
        axes[1, c].set_xlim(1, 1e5)
    axes[0, 0].set_ylabel("Requests (%)")
    axes[1, 0].set_ylabel("Generated tokens (%)")
    axes[0, 0].text(12, 95, "P99", color=INK2, fontsize=9)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.03))
    footnote(fig, "Finished requests only (XSched: ours finished 2,005 of 3,255). Log x-axis.")
    fig.tight_layout()
    save(fig, args.out, "latency_cdfs")


# ---------------------------------------------------------------- F5: diffusion image times
def diffusion_times(args):
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    labs = ORDER
    pos, data, cols = [], [], []
    for i, lab in enumerate(labs):
        for k, (dirs, col) in enumerate([(args.authors, AUTH_C), (args.ours, OURS_C)]):
            d = diffusion(dirs, lab)
            if d is None or len(d) == 0:
                continue
            pos.append(i * 3 + k)
            data.append(d)
            cols.append(col)
    bp = ax.boxplot(data, positions=pos, widths=0.75, patch_artist=True, showfliers=True,
                    medianprops=dict(color="black", lw=1.4), flierprops=dict(marker="o", ms=3, alpha=0.5))
    for b, col in zip(bp["boxes"], cols):
        b.set_facecolor(col)
        b.set_alpha(0.85)
        b.set_edgecolor("white")
    for p_, d in zip(pos, data):
        ax.text(p_, 1.6, f"n={len(d)}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks([i * 3 + 0.5 for i in range(len(labs))])
    ax.set_xticklabels([M[x][0] + (" (diffusion alone)" if x == "exclusive" else "") for x in labs])
    ax.set_yscale("log")
    ax.set_ylim(1.4, 200)
    ax.set_ylabel("Time per image (s)")
    ax.legend(handles=[Patch(color=AUTH_C, label="Authors (A100)"), Patch(color=OURS_C, label="Ours (RTX 6000 Ada)")],
              loc="upper left", frameon=False)
    ax.set_title("Diffusion (SD3.5-medium) time per image, by configuration", loc="left")
    footnote(fig, "Each box covers the images finished during one run (authors: 600 s window; ours: 1,000 s). "
             "Wide boxes mean the background job's memory was being swapped back and forth. "
             "The authors' raw data has no GVM-FT/GVM-AC runs.", y=-0.04)
    fig.tight_layout()
    save(fig, args.out, "diffusion_image_times")


# ---------------------------------------------------------------- F6: probes
def probes(args):
    rep = {t["test"]: t for t in json.load(open(args.probes))}

    def data(name):
        d = rep[name]["data"]
        return d if isinstance(d, dict) else eval(d, {"__builtins__": {}}, {"None": None, "True": True, "False": False})  # noqa: S307

    t4 = data("T4 timeslice")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0, 1.15]})
    ax = axes[0]
    phases = [("no priorities", t4["default"]), ("A high, B low\n(priority 2 / 10)", t4["phases"]["2-10"]),
              ("A low, B high\n(priority 10 / 2)", t4["phases"]["10-2"])]
    x = np.arange(len(phases))
    for k, (lab, col) in enumerate([("process A", "#2a78d6"), ("process B", "#eb6834")]):
        vals = [p[1][k] for p in phases]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in phases])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Speed vs. running alone")
    ax.set_title("Compute priorities (timeslices)", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.axhline(1, color=INK2, lw=0.7, ls=":")

    t1, t2 = data("T1 accounting"), data("T2 limit.high")
    ax = axes[1]
    G = 2 ** 30
    cats = ["before limit", "after limit"]
    gpu = [t1["current"] / G, t2["current"] / G]
    host = [0, t2["swap"] / G]
    ax.bar(cats, gpu, color="#2a78d6", width=0.55, label="on GPU")
    ax.bar(cats, host, bottom=gpu, color="#9ec5f0", width=0.55, label="swapped to host")
    ax.axhline(t2["limit"] / G, color="#d62728", lw=1.2, ls="--")
    ax.text(1.32, t2["limit"] / G + 0.08, "limit 2 GiB", color="#d62728", fontsize=9, ha="right")
    for i, (g, h) in enumerate(zip(gpu, host)):
        ax.text(i, g / 2, f"{g:.2f}", ha="center", color="white", fontsize=9)
        if h:
            ax.text(i, g + h / 2, f"{h:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Process memory (GiB)")
    ax.set_ylim(0, 5.6)
    ax.set_title(f"memory.limit.high (settled in {t2['settle_s']:.1f} s)", loc="left")
    ax.legend(frameon=False, loc="upper left")

    t5 = data("T5 freeze")
    ax = axes[2]
    vals = [t5["stop_latency_s"] * 1000, t5["resume_latency_s"] * 1000]
    bars = ax.barh(["stops after\nfreeze", "resumes after\nunfreeze"], vals, color=["#7f7f7f", "#2a78d6"], height=0.5)
    for b, v in zip(bars, vals):
        ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=9)
    ax.set_xlim(0, 15)
    ax.set_xlabel("Latency (ms)")
    ax.set_title(f"Freeze ({t5['frozen_ticks']} ticks while frozen)", loc="left")
    ax.grid(axis="y", visible=False)
    footnote(fig, f"Mechanism probes on the same RTX 6000 Ada with the GVM driver (repro probes/run_phase2.py). "
             f"Accounting: memory.current {t1['current'] / G:.2f} GiB for {t1['touched'] / G:.2f} GiB touched. "
             f"Solo speed {t4['solo']:.0f} iterations/s.", y=-0.03)
    fig.tight_layout()
    save(fig, args.out, "mechanism_probes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", nargs="+", required=True, help="dirs with our vllm/diffusion results (raw first for ITLs)")
    ap.add_argument("--authors", nargs="+", required=True, help="dirs with the authors' overall results")
    ap.add_argument("--authors-pareto", nargs="+", required=True, help="dir with the authors' Pareto results")
    ap.add_argument("--sched", required=True, help="dir with scheduler-<label>-<ts>.csv")
    ap.add_argument("--probes", required=True, help="phase2_report.json")
    ap.add_argument("--trace", required=True, help="BurstGPT_adjust.csv")
    ap.add_argument("--ours-speed", type=float, default=120.0, help="our trace replay speed (for titles)")
    ap.add_argument("--ours-repeats", nargs="*", default=[], help="dirs with repeat runs (hollow markers in Fig 14)")
    ap.add_argument("--only", nargs="*", default=[], help="subset of figures to draw")
    ap.add_argument("--timeline-note", default="Only requests matched to the trace are shown (87%).")
    ap.add_argument("--label-points", nargs="*", default=["TGS", "GPreempt", "xsched", "GVM-2-10", "GVMFT-2-10", "GVMAC"],
                    help="our Fig 14 points to label directly")
    ap.add_argument("--fig14-note", default="We ran one static GVM setting, so (c) has no curve.",
                    help="footnote text about our static-GVM points")
    ap.add_argument("--paper-fig14", default=None, help="crop of the paper's Figure 14 (optional panel)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    trace = Trace(args.trace)
    want = lambda name: not args.only or name in args.only
    if want("fig14"):
        for r in fig14(args):
            print(f"  fig14 {r[0][:7]:8s} {r[1]:18s} SLO attainment {r[2]:5.1f}%  diffusion {r[3]:.2f}x")
    if want("ttft_over_trace"):
        ttft_over_trace(args, trace)
    if want("timeline"):
        policy_timeline(args, trace)
    if want("cdfs"):
        latency_cdfs(args)
    if want("diffusion"):
        diffusion_times(args)
    if want("probes"):
        probes(args)


if __name__ == "__main__":
    main()

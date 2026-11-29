# Reproduction of GVM Figure 11a

This folder holds an independent reproduction of the headline experiment of
*Breaking the Tradeoff: Elastic and Isolated GPU Sharing with GVM* (ASPLOS '27):
Fig 11a, vLLM (Llama-3.2-3B, BurstGPT trace) colocated with Stable Diffusion
3.5-medium on one GPU, under all seven configurations (Exclusive, TGS,
GPreempt, XSched, GVM, GVM-FT, GVM-AC).

**Results: [RESULTS.md](RESULTS.md).**

![Fig 11a: reproduced vs. original](figures/fig11a_compare_relative.png)

![Fig 14: published, recomputed from the authors' data, and ours](figures/extra/fig14_slo_vs_throughput.png)

## Summary

- GVM, GVM-FT and GVM-AC keep vLLM at 1.06–1.16× of its single-tenant median
  latency while diffusion keeps 0.25–0.30× of its solo throughput (paper: 0.31×).
- TGS and XSched collapse as in the paper (45× and 1,906× median TTFT).
- Fig 14 (SLO attainment vs. diffusion throughput): the paper's method on the authors' raw data reproduces the published points; ours puts GVM, GVM-FT and GVM-AC at 91–98% SLO attainment with 0.25–0.30× diffusion throughput.
- GVM-AC's tail latency comes from one moment: raising vLLM's memory limit from 27 to 38 GB when the first burst arrives (`figures/extra/dynamic_policy_timeline.png`).
- GPreempt stays near Exclusive (1.28×; paper: 66×) because our load was lighter
  relative to the GPU; see finding 2 in RESULTS.md.
- The reproduction found two bugs in GVM's driver, fixed in
  [AureliusJustin/gvm-nvidia-driver-modules@repro-fixes](https://github.com/AureliusJustin/gvm-nvidia-driver-modules/tree/repro-fixes),
  which this fork's `gvm-gpu-kernel-modules` submodule points to. The first one
  crashed every baseline without memory limits.

## Setup differences from the paper

- GPU: RTX 6000 Ada 48 GB, limited to 40 GB to match the paper's A100-40GB
  (`minimal/ballast.py` holds the extra memory; vLLM's memory fraction is scaled).
- Trace replayed at 120/200 of the artifact's speed over 1,000 s, covering the
  same trace window (`GVM_TIME_SCALE=120`).
- VM with 98 GB of host RAM.

## Layout

| Path | Contents |
|---|---|
| `RESULTS.md` | Results, setup differences and findings |
| `figures/` | Comparison figure, paper-style figure, results table; `figures/extra/` has six more (Fig 14, timelines, CDFs, probes) |
| `data/` | Run results used for the figures (slimmed) and the authors' published data |
| `raw/` | Full vLLM benchmark output for every run (gzipped JSON) |
| `logs/` | Queue summaries, per-run logs and kernel logs of each VM |
| `minimal/` | Scripts that set up a VM and run the experiment (see `minimal/README.md`) |
| `probes/` | Mechanism probes (memory accounting, limits, priorities, freeze) |
| `analysis/` | Plotting scripts |

## Re-running

On an Ubuntu 22.04 VM with an Ampere/Ada/Hopper GPU, root, and Secure Boot off:

```bash
git clone --recursive -b repro-fixes https://github.com/AureliusJustin/gvm ~/gvm
cp BurstGPT_adjust.csv ~/   # the adjusted BurstGPT trace (analysis/make_burstgpt_adjust.py)
bash ~/gvm/reproduction/minimal/setup_cpu_vm.sh      # needs a Hugging Face token with Llama-3.2 and SD3.5 access
bash ~/gvm/reproduction/minimal/gpu_bringup.sh
GVM_TIME_SCALE=120 DURATION=1000 bash ~/gvm/reproduction/minimal/run_fig11a.sh
```

Regenerate the figures from the data in this folder:

```bash
python3 analysis/plot_fig11a_compare.py --ours data/ours/vllm+diffusion --out figures/fig11a_compare_relative --relative
python3 analysis/plot_fig11a_paper_style.py --input data/ours/vllm+diffusion --output figures/
python3 analysis/plot_extra_figures.py \
  --ours raw/ours/vllm+diffusion data/ours/vllm+diffusion \
  --authors raw/authors_oct2025/vllm+diffusion data/authors_oct2025/vllm+diffusion \
  --authors-pareto data/authors_oct2025/pareto/vllm+diffusion \
  --sched logs/vm2_gvm_runs/scheduler_logs --probes logs/vm1_probes/phase2_report.json \
  --trace BurstGPT_adjust.csv --paper-fig14 figures/extra/paper_fig14_published.png --out figures/extra
```

`plot_extra_figures.py` needs the adjusted BurstGPT trace (`analysis/make_burstgpt_adjust.py`) to place requests on the trace.

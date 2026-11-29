# Reproduction of GVM Figure 11a

This folder holds an independent reproduction of the headline experiment of
*Breaking the Tradeoff: Elastic and Isolated GPU Sharing with GVM* (ASPLOS '27):
Fig 11a, vLLM (Llama-3.2-3B, BurstGPT trace) colocated with Stable Diffusion
3.5-medium on one GPU, under all seven configurations (Exclusive, TGS,
GPreempt, XSched, GVM, GVM-FT, GVM-AC).

**Results: [RESULTS.md](RESULTS.md).**

![Fig 14 at the authors' load: published, recomputed from the authors' data, and ours](figures/speed142/fig14_slo_vs_throughput.png)

![Fig 11a at the authors' load, ours in the paper's style](figures/speed142/vllm+diffusion_performance_bar.png)

## Summary

Main runs (trace replayed at speed 142, calibrated so vLLM alone is about as loaded as in the authors' run: 5.6% vs 8.8% of requests over 1 s TTFT):

- **GVM-FT reproduces the paper's claim:** vLLM stays at 1.1× of its solo median TTFT with 96% SLO attainment while diffusion keeps 0.28× of its solo throughput.
- **TGS and XSched collapse as in the paper** (TGS 190× median TTFT; paper 181×).
- **GPreempt degrades 2.7×**, far less than the paper's 66×.
- **Standard static GVM (priority 2/10) does not reproduce:** 2.2–2.7× median TTFT, about like GPreempt, against ~1.1× in the paper. A driver A/B test shows this is not caused by our driver fix, and the memory log shows vLLM is never swapped out under static GVM: the slowdown is compute sharing. Lowering diffusion's priority traces a latency/throughput curve as in the paper's Fig 14, but lower.
- **GVM-AC is unstable:** one run collapsed (its scheduler switched vLLM's memory limit 10 times during bursts), the other was fine.
- **Two bugs in GVM's driver** were found and fixed in
  [AureliusJustin/gvm-nvidia-driver-modules@repro-fixes](https://github.com/AureliusJustin/gvm-nvidia-driver-modules/tree/repro-fixes),
  which this fork's `gvm-gpu-kernel-modules` submodule points to. The first one
  crashed every baseline without memory limits.

The first runs at a lighter load (speed 120) are kept in RESULTS.md and `figures/`, `figures/extra/`.

## Setup differences from the paper

- GPU: RTX 6000 Ada 48 GB, limited to 40 GB to match the paper's A100-40GB
  (`minimal/ballast.py` holds the extra memory; vLLM's memory fraction is scaled).
- Trace replayed at 142/200 of the artifact's speed over 845 s, covering the
  same trace window (`GVM_TIME_SCALE=142`; chosen with `minimal/calibrate_speed.sh`).
  The first runs used 120/200 over 1,000 s, which left the GPU with spare capacity.
- VM with 98 GB of host RAM.

## Layout

| Path | Contents |
|---|---|
| `RESULTS.md` | Results, setup differences and findings |
| `figures/` | `figures/speed142/`: the main runs (Fig 14, Fig 11a, timelines, CDFs); `figures/` and `figures/extra/`: the first runs (speed 120) |
| `data/` | Run results (slimmed): `ours_speed142/` and `ours_speed142_repeats/` (main), `ours/` (speed 120), and the authors' published data |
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
bash ~/gvm/reproduction/minimal/calibrate_speed.sh 142    # vLLM alone at speed 142 (Exclusive)
bash ~/gvm/reproduction/minimal/run_rounds.sh 142           # all configurations, then repeats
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

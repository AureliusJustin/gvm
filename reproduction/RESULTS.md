# GVM Fig 11a reproduction: results

**Experiment.** vLLM (Llama-3.2-3B, BurstGPT trace) is the latency-critical job. It shares one GPU with Stable Diffusion 3.5-medium, the background job.
- Code: the authors' artifact (easonycliu/gvm @ 303b59c), run through the scripts in `reproduction/minimal/`.
- Fork with our fixes: [AureliusJustin/gvm@repro-fixes](https://github.com/AureliusJustin/gvm/tree/repro-fixes), which uses the fixed driver [AureliusJustin/gvm-nvidia-driver-modules@repro-fixes](https://github.com/AureliusJustin/gvm-nvidia-driver-modules/tree/repro-fixes).

**Cloud cost:** under $8 on Vast.ai (three VMs).

## Headline result

GVM keeps vLLM near its single-tenant latency while the background job still gets 25–30% of its solo throughput. Two of the three baselines without memory isolation, XSched and TGS, are 45–1,900× worse on median TTFT, as in the paper. GPreempt is the exception (see finding 2).

| Ours (RTX 6000 Ada) | Median TTFT | P99 TTFT | Median ITL | P99 ITL | Diffusion (× alone) |
|---|---|---|---|---|---|
| Exclusive (vLLM alone) | 71 ms | 381 ms | 16.8 ms | 129 ms | 1.00 (5.11 s/img) |
| TGS | 3,223 ms (45×) | 34.7 s (91×) | 51.1 ms (3.0×) | 340 ms (2.6×) | 0.16 |
| GPreempt | 91 ms (1.28×) | 616 ms (1.6×) | 20.8 ms (1.24×) | 152 ms (1.17×) | 0.31 |
| XSched | 135 s (1,906×) | 313 s (821×) | 110 ms (6.5×) | 2,605 ms (20×) | 0.43 |
| GVM (static, prio 2/10) | 82 ms (1.16×) | 497 ms (1.3×) | 21.7 ms (1.29×) | 145 ms (1.12×) | 0.25 |
| **GVM-FT** | **75 ms (1.06×)** | **444 ms (1.2×)** | **18.3 ms (1.09×)** | **130 ms (1.01×)** | **0.30** |
| GVM-AC | 80 ms (1.12×) | 7,845 ms (20.6×) | 18.3 ms (1.08×) | 154 ms (1.19×) | 0.30 |

XSched completed only 2,005 of the 3,255 requests in the window. All other runs completed them all.

Authors (A100), as multiples of their own Exclusive run:

| Authors | Median TTFT | Diffusion |
|---|---|---|
| TGS | 181× | 0.18 |
| GPreempt | 66× | 0.28 |
| XSched | 330× | 0.31 |
| GVM | 1.12× | 0.31 |

**Run-to-run check.** We reran GVM on the fixed driver on a fresh VM. It gave 85 ms median TTFT, 145 ms P99 ITL and 0.247× diffusion, against 82 ms, 145 ms and 0.251× before. The fix does not change GVM's numbers, and the results repeat.

## Figures

- `figures/fig11a_compare_relative.png` / `.pdf`: our bars beside the authors', as multiples of each side's own Exclusive run. The table is in `figures/fig11a_compare_relative.md`.
- `figures/fig11a_paper_style.png` / `.pdf`: all seven of our runs, drawn with the artifact's own plotting script (`plots/draw_performance_bar.py`) in the paper's Fig 11a style.

## How the setup differs from the paper (and why)

1. **GPU: RTX 6000 Ada 48 GB instead of A100 40 GB.** No cloud offered an A100 as a VM within budget. GVM must replace the NVIDIA kernel driver, which needs a VM.
   - A helper process holds the extra ~7 GB of memory, so the card looks like a 40 GB A100.
   - vLLM's memory fraction is scaled (0.8 → 0.667), so vLLM gets the A100's bytes.
2. **Trace replayed at 120/200 of the artifact's speed, over 1,000 s.**
   - Why: at the original speed even Exclusive was overloaded (17 s median TTFT).
   - The longer run covers the same trace window: 3,255 requests vs the authors' 3,256.
   - Side effect: our load is lighter relative to the GPU than the authors' was (finding 2).
3. **VM with 98 GB RAM.** GVM's driver needs host RAM about equal to the GPU memory it manages.
4. **GVM driver bugs fixed** (findings 1 and 3). GPreempt, XSched, TGS and the GVM rerun ran on the fully fixed driver. GVM, GVM-FT and GVM-AC ran with fix 3 only.

## Findings

1. **Why the baselines crashed before: memory corruption in GVM's released driver.**
   - GVM adds a global list of in-use GPU memory blocks to pick eviction victims from.
   - A block that is freed and handed back to NVIDIA's allocator stays on that list. The assert that would catch this is compiled out of release builds.
   - Only the configs without memory limits (GPreempt, XSched, TGS) really oversubscribe the GPU and reach that list. There the driver can "evict" memory that NVIDIA has since given to someone else, such as page tables.
   - Result: Xid 13 "Out Of Range Address" in the diffusion process while it loads its model, after which the GPU stays faulty until a reboot. This happened in 3 of 3 attempts.
   - The fix (`272f7d5`) removes the stale entries and validates every victim.
   - With it, all three baselines ran to completion with zero GPU errors, under real oversubscription (GPU full; each job about 20 GB resident).
2. **GPreempt stays near Exclusive in our setup (paper: 66× worse).** This is a load effect, not a bug.
   - The run itself is valid: priorities were applied (vLLM 0, diffusion 15), there was no memory limit, all requests completed, and diffusion thrashed (16.5 s/image).
   - The authors' Exclusive run was already near saturation in the busy middle of the trace: medians of 600–840 ms there, and 8.8% of all requests over 1 s.
   - GPreempt's extra paging pushed that section over the edge, and their median TTFT rose to 16–28 s from there on.
   - Our Exclusive peaks at 90 ms median in the busiest tenth of the trace, with 0% of requests over 1 s. So with strict priority, GPreempt adds tens of milliseconds (its worst tenth: 184 ms). See `figures/extra/ttft_over_trace.png`.
   - XSched has no such priority protection, so it collapses anyway.
   - A fair GPreempt comparison needs a faster replay (around 140–160) with Exclusive, GPreempt and GVM rerun at that speed. That did not fit the budget.
   - So against GPreempt specifically, we do not reproduce GVM's latency advantage at our load. GVM still adds memory isolation, which this test does not stress.
3. **Kernel crash in GVM's driver during GVM-AC (fixed, `b2b6b18`).**
   - Eviction dereferenced an allocated chunk with no owner. The result was a NULL Oops, a GPU hang and a locked-up VM.
   - Probably a symptom of the same stale list as finding 1. The crash log is in `logs/vm2_gvm_runs/kernel_prevboot.log`.
4. **GVM-AC tail latency.** GVM-AC's P99 TTFT (7.8 s) is much worse than GVM-FT's (0.44 s), at equal diffusion throughput (0.30×). We don't reproduce the paper's claim that GVM-AC beats GVM-FT.
   - Where the tail comes from (`figures/extra/dynamic_policy_timeline.png`): GVM-AC starts vLLM at a 27 GB limit and raises it to 38 GB when the first traffic burst arrives (~340 s into the run). The requests arriving at that moment wait up to 12 s; outside that window GVM-AC behaves like GVM-FT.
   - GVM-FT keeps vLLM at 40 GB throughout and has no such spike. So the tail is the cost of growing vLLM's memory (and KV cache) only once the burst is already there.

## Extra figures (`figures/extra/`)

- `fig14_slo_vs_throughput.png`: the paper's Fig 14 (published), the same computation on the authors' raw data (matches the published points), and ours. Ours: GVM 97% SLO attainment at 0.25×, GVM-FT 98% at 0.30×, GVM-AC 91% at 0.30×, GPreempt 96% at 0.31×, TGS 41% at 0.16×, XSched 9% at 0.43×.
- `ttft_over_trace.png`: median TTFT along the trace window, authors vs ours.
- `dynamic_policy_timeline.png`: GVM-FT and GVM-AC scheduler state, vLLM's memory limit and per-request TTFT over time.
- `latency_cdfs.png`: TTFT and inter-token latency distributions, authors vs ours.
- `diffusion_image_times.png`: time per diffusion image per configuration.
- `mechanism_probes.png`: the probe results below as a chart.

Script: `analysis/plot_extra_figures.py`. Our benchmark stored per-request results in completion order, so for the time-resolved figures each request is placed on the trace by its prompt and output length (87% placed uniquely; XSched 62%).

## Also verified (mechanism probes, same GPU)

- Per-process memory accounting works.
- `memory.limit.high` brings usage down to the limit within 6 s, with data intact.
- Compute priorities 2/10 give 1.08× and 0.02× of solo speed.
- Freeze stops a process within one tick.

Report: `logs/vm1_probes/phase2_report.md`.

## Data and logs

- `data/ours/vllm+diffusion/`: the seven runs plotted above. vLLM results are slimmed (all summary metrics and per-request TTFTs; per-token ITLs and generated text dropped); the full benchmark output is in `raw/` (gzipped).
- `data/ours_gvm_rerun_fixed_driver/`: the GVM rerun on the fixed driver (run-to-run check).
- `data/authors_oct2025/vllm+diffusion/`: the authors' published raw data for Fig 11a (from the artifact), slimmed the same way.
- `logs/vm2_gvm_runs/`: Exclusive, GVM, GVM-FT and GVM-AC: queue summary, per-run logs, kernel logs (`kernel_prevboot.log` has the NULL-dereference Oops), and the failed baseline attempts.
- `logs/vm3_baselines_fixed_driver/`: GPreempt, XSched, TGS and the GVM rerun on the fixed driver, with the kernel log (0 Xid).
- `logs/vm1_probes/`: the mechanism-probe report.
- `logs/vm2_gvm_runs/scheduler_logs/`: GVM-FT/GVM-AC scheduler traces (10 Hz).
- `data/authors_oct2025/pareto/`: the authors' Pareto runs behind the paper's Fig 14 (summary metrics and per-request TTFTs).
- `raw/authors_oct2025/`: the authors' full benchmark output for Fig 11a (gzipped), used for the latency CDFs.

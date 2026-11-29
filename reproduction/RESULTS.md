# GVM Fig 11a reproduction: results

**Experiment.** vLLM (Llama-3.2-3B, BurstGPT trace) is the latency-critical job. It shares one GPU with Stable Diffusion 3.5-medium, the background job.
- Code: the authors' artifact (easonycliu/gvm @ 303b59c), run through the scripts in `reproduction/minimal/`.
- Fork with our fixes: [AureliusJustin/gvm@repro-fixes](https://github.com/AureliusJustin/gvm/tree/repro-fixes), which uses the fixed driver [AureliusJustin/gvm-nvidia-driver-modules@repro-fixes](https://github.com/AureliusJustin/gvm-nvidia-driver-modules/tree/repro-fixes).

**Cloud cost:** about $13 on Vast.ai (four VMs; the speed-142 rerun cost $4.94).

## Main result: rerun at the authors' load (replay speed 142, 2026-11-29)

The first runs (speed 120, later sections) left our GPU with spare capacity, which flattered every configuration. We reran everything on the same RTX 6000 Ada with the trace replayed at **142/200** of the artifact's speed (845 s, same 3,255-request window). Three full-window calibration runs of vLLM alone picked that speed:

| Replay speed | Requests over 1 s TTFT | Median TTFT | P99 TTFT | Median ITL |
|---|---|---|---|---|
| 135 | 0.0% | 91 ms | 0.7 s | 20.9 ms |
| **142 (used)** | **5.6%** | **119 ms** | **2.4 s** | **25.8 ms** |
| 150 | 36.6% | 278 ms | 12.4 s | 46.5 ms |
| Authors (A100) | 8.8% | 103 ms | 5.0 s | 26.1 ms |

All runs use the fixed driver, and the benchmark now records requests in arrival order. Ratios are against Exclusive (119 ms median TTFT, 25.8 ms median ITL). SLO attainment is computed as in the artifact's Fig 14 script (TTFT at most vLLM-alone's P99, 2.45 s). Where a configuration ran twice, both runs are shown.

| Configuration | Median TTFT | Requests over 1 s | Median ITL | Diffusion (× alone) | SLO attainment | Authors' median TTFT |
|---|---|---|---|---|---|---|
| Exclusive | 119 / 129 ms | 5.6 / 7.3% | 25.8 / 28.6 ms | n/a | n/a | 103 ms |
| **GVM-FT** | **134 ms (1.1×)** | **10.4%** | **29.9 ms (1.2×)** | **0.28** | **96%** | n/a (paper figure only) |
| GVM, priority 0/15 | 194 ms (1.6×) | 25.9% | 43.9 ms (1.7×) | 0.22 | 83% | n/a |
| GVM, priority 2/10 (standard) | 325 / 262 ms (2.2–2.7×) | 38.4 / 36.0% | 50.7 / 50.5 ms (2.0×) | 0.24 / 0.23 | 63 / 68% | 116 ms (1.1×) |
| GVM-AC | 13,684 / 185 ms | 70.3 / 23.4% | 52.9 / 40.7 ms | 0.27 / 0.29 | 31 / 80% | n/a |
| GPreempt | 316 / 333 ms (2.7×) | 40.5 / 38.7% | 47.4 / 48.4 ms (1.8×) | 0.30 / 0.29 | 61 / 64% | 6,858 ms (66×) |
| TGS | 22.6 s (190×) | 77.9% | 59.5 ms | 0.32 | 24% | 18.7 s (181×) |
| XSched | 111 s (930×), 1,655 of 3,255 finished | 78.5% | 110 ms | 0.44 | 17% | 34.0 s (330×) |
| GVM, priority 2/6 | 4.5 s | 55.4% | 64.7 ms | 0.30 | 47% | n/a |
| GVM, priority 2/2 | 104 s | 77.4% | 176 ms | 0.44 | 19% | n/a |

**What this shows**
- **GVM-FT reproduces the paper's claim:** at the authors' load it keeps vLLM within 1.1× of running alone (96% SLO attainment) while diffusion gets 0.28× of its solo throughput. In the paper GVM-FT reaches 85% at 0.37×.
- **TGS and XSched collapse, matching the paper:** TGS is 190× worse on median TTFT (paper: 181×).
- **GPreempt now degrades (2.7×), but far less than the paper's 66×.**
- **Standard static GVM (priority 2/10) does not reproduce:** it is about as slow as GPreempt (2.2–2.7×), while the paper has it near 1.1×. The stricter priority 0/15 helps (1.6×, 83% SLO) but doesn't close the gap. Lowering diffusion's priority further trades latency for throughput along a curve (see Fig 14), as in the paper, but the whole curve sits lower than the authors'.
- **GVM-AC is unstable:** one run collapsed (13.7 s median), the other did fine (185 ms). Its scheduler switches vLLM's memory limit between 27 and 38 GB repeatedly during bursts (10 switches in the bad run, against 1 at the lighter load), and each switch makes vLLM resize its KV cache.

**Why static GVM is slow here: compute sharing, not our driver fix, and not swapping.**
- *Driver A/B test:* GVM 2/10 on the original driver (only the NULL-crash patch) gave 287 ms median TTFT, 37.2% over 1 s and 49.7 ms median ITL, the same as on the fixed driver (325 / 262 ms, 38.4 / 36.0%, 50.7 / 50.5 ms). The eviction fix does not change GVM's results.
- *Memory:* a sampler logged each process's GPU memory every 15 s. Under static GVM (every priority setting, both drivers) vLLM had **0 GB swapped out**. vLLM was swapped out only in configurations that let diffusion grow: GPreempt (median 5.8 GB, up to 13.6 GB), GVM-AC (5.5 GB, up to 13.7 GB), TGS and XSched, and GVM-FT (11–12.5 GB in a live sample).
- *So the slowdown is GPU time:* static GVM shares compute by timeslice priority, and diffusion still runs between vLLM's steps. vLLM's per-token time doubles at this load (1.3× at the lighter load). GVM-FT does better despite vLLM being partly swapped out, because it preempts diffusion entirely while vLLM is busy (its scheduler shows diffusion "preempted" through the bursts).
- *Remaining explanation:* the GPU. On the A100 the paper's static GVM kept per-token time at 1.17× of vLLM alone at the same relative load. We can't test an A100, so this stays an open difference.

**Figures (`figures/speed142/`)**
- `fig14_slo_vs_throughput.png`: the paper's Fig 14, the authors' raw data recomputed, and ours with our static-GVM priority sweep and the repeats.
- `vllm+diffusion_performance_bar.png`: our Fig 11a in the paper's style (first run of each configuration).
- `fig11a_compare_relative.png`: ours beside the authors', as multiples of each side's Exclusive.
- `dynamic_policy_timeline.png`: GVM-FT and GVM-AC over time (GVM-AC's memory limit flips 10 times).
- `ttft_over_trace.png`, `latency_cdfs.png`, `diffusion_image_times.png`.

**Data:** `data/ours_speed142/` (raw output in `raw/ours_speed142/`) (first run of each configuration plus the static sweep), `data/ours_speed142_repeats/` (repeats; `olddriver/` has the driver A/B run), `logs/vm4_speed142/` (run logs, calibration runs, scheduler logs, the memory sampler log `memlog.csv`, and the kernel log: 0 Xid).

**Scripts:** `minimal/calibrate_speed.sh` (calibration), `minimal/run_rounds.sh` (all configurations, then repeats), `minimal/driver_test.sh` (driver A/B and repeats), `minimal/extras.sh` (priority sweep), `minimal/gpu_mem_sampler.py` (memory log); figures from `analysis/plot_extra_figures.py --ours-speed 142` and the two Fig 11a plot scripts.

## Earlier runs at replay speed 120 (2026-11-26/27)

The sections below are the first reproduction. Their latency numbers come from a lighter load than the authors' and should be read with that in mind; the driver bugs and their fixes are unchanged.

### Headline result (speed 120)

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

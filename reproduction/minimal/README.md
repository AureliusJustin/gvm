# Minimal Fig 11a run: step by step

Three scripts and one plot, for the plan in `REPRODUCTION_PLAN.md`. Run the commands below from the Mac, in `~/Documents/Research/GVM`, with `gcloud` installed and logged in. Replace `ZONE` with a zone that has A100s and where you have spot A100 quota (e.g. `us-central1-a`).

| Script | Where | Time | What it does |
|---|---|---|---|
| `setup_cpu_vm.sh` | CPU VM | ~3.5–4.5 h, unattended | Freezes the kernel, installs CUDA 12.9.1 and the 575.57.08 user-space driver, compiles the GVM modules, builds the interception layer, creates the 4 venvs (incl. the adapted-vLLM compile), builds the xsched and TGS baselines and pulls TGS's Docker image (12 GB), downloads both models, installs the trace. Re-runnable. `SKIP_BASELINES=1` skips xsched/TGS. |
| `gpu_bringup.sh` | A100 VM, every boot | ~2 min (+3 with `PROBES=1`) | Loads the GVM driver; checks kernel match, Secure Boot, driver version, debugfs, THP and the artifact's `run_check.sh`. |
| `run_fig11a.sh` | A100 VM, in tmux | ~2–2.5 h, unattended | Runs exclusive-lc, exclusive-be, GPreempt, GVM, GVMFT, GVMAC, then the baselines xsched and TGS (skipped if not built). It skips methods that already have results, so it resumes after a spot preemption. Packs `~/fig11a_results.tgz`. |
| `analysis/plot_fig11a_compare.py` | Mac | seconds | Our bars beside the authors', plus a table with PASS/FAIL against the plan's success criteria. |

## 0. Before you start (once)

- Accept the Hugging Face licenses for `meta-llama/Llama-3.2-3B` and `stabilityai/stable-diffusion-3.5-medium`, and create a read token.
- In GCP: create a project with billing enabled and a **$10 budget alert**. Request quota "Preemptible NVIDIA A100 GPUs" = 1 in your region (IAM & Admin → Quotas).

## 1. CPU VM: prepare everything (≈ $1)

```bash
gcloud compute instances create gvm-prep --zone=ZONE --machine-type=e2-standard-8 \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=200GB --boot-disk-type=pd-balanced
```

```bash
gcloud compute scp --zone=ZONE --recurse repro data/burstgpt/BurstGPT_adjust.csv gvm-prep:~
```

```bash
gcloud compute ssh gvm-prep --zone=ZONE
```

On the VM:

```bash
tmux new -s setup 'HF_TOKEN=hf_xxx bash ~/gvm/reproduction/minimal/setup_cpu_vm.sh 2>&1 | tee ~/setup.log; bash'
```

Detach with `Ctrl-b d`, come back later with `tmux attach -t setup`. When it prints "Done", make the image (from the Mac):

```bash
gcloud compute instances stop gvm-prep --zone=ZONE
```

```bash
gcloud compute images create gvm-fig11a --source-disk=gvm-prep --source-disk-zone=ZONE
```

```bash
gcloud compute instances delete gvm-prep --zone=ZONE
```

## 2. A100 spot VM: run (≈ $3–5)

```bash
gcloud compute instances create gvm-a100 --zone=ZONE --machine-type=a2-highgpu-1g \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --image=gvm-fig11a --boot-disk-size=200GB --boot-disk-type=pd-balanced
```

```bash
gcloud compute ssh gvm-a100 --zone=ZONE
```

On the VM:

```bash
PROBES=1 bash ~/gvm/reproduction/minimal/gpu_bringup.sh
```

If it ends with `STOP …`, fix that before anything else. A failure here costs minutes; a failure later costs runs. Then:

```bash
tmux new -s fig11a 'bash ~/gvm/reproduction/minimal/run_fig11a.sh; bash'
```

Check progress with `cat ~/fig11a_results/summary.txt`. **If the spot VM is preempted:** start it again with `gcloud compute instances start gvm-a100 --zone=ZONE`, ssh in, and re-run `gpu_bringup.sh` and `run_fig11a.sh`; finished methods are skipped.

When `summary.txt` says "finished" (from the Mac):

```bash
gcloud compute scp --zone=ZONE gvm-a100:~/fig11a_results.tgz results/
```

```bash
gcloud compute instances delete gvm-a100 --zone=ZONE
```

```bash
gcloud compute images delete gvm-fig11a
```

## 3. Mac: the figure

```bash
mkdir -p results && tar -C results -xzf results/fig11a_results.tgz
```

```bash
.venv-analysis/bin/python analysis/plot_fig11a_compare.py --ours results/fig11a_results/data/vllm+diffusion --out results/fig11a_compare
```

This writes `results/fig11a_compare.{pdf,png,md}`. The `.md` has the numbers and the PASS/FAIL checks.

The same figure in the paper's exact style (to put next to the paper's Fig 11a):

```bash
.venv-analysis/bin/python analysis/plot_fig11a_paper_style.py --input results/fig11a_results/data/vllm+diffusion --output results/fig11a_paper_style
```

A preview of both, made from simulated numbers, is in `results/preview/fig11a_preview.html`.

## Vast.ai VM (the plan as run: RTX 6000 Ada 48GB, ≤ $9 of credit)

No Vast host offers an A100 as a VM (checked 2026-11-25/26), and Docker rentals can't load GVM's modules, so this uses a VM-capable **RTX 6000 Ada 48GB** (~$0.89/h with a 200 GB disk). The scripts make it look like an A100-40GB to the experiment:
- `setup_cpu_vm.sh` reads the GPU's PCI ID and compiles for it (sm_89 here; override with `TORCH_CUDA_ARCH_LIST`).
- `run_fig11a.sh` sees 49 GB and (a) scales vLLM's `--gpu-memory-utilization` (0.8→0.667, 0.65→0.542) so vLLM gets the A100's bytes, and (b) starts `ballast.py`, which holds the extra ~8 GB outside GVM so free memory matches an idle A100. GVM's byte limits stay as in the artifact.
- Compare with the authors as **ratios to Exclusive** (the Ada has ~40% less memory bandwidth, so absolute latencies differ): `plot_fig11a_compare.py --relative --gpu "RTX 6000 Ada (48 GB, limited to 40 GB)"`.

Steps:
1. SSH key in Vast account settings first (can't be changed on a running VM).
2. Launch with Vast's own image, **not** a community template (one popular "Ubuntu 22.04 VM" template runs `curl …|bash` at boot):
   `vastai create instance <offer_id> --image docker.io/vastai/kvm:ubuntu_cli_22.04-2025-05-16 --disk 200 --ssh --direct`
3. On the Mac, right away: `START_CREDIT=<credit before renting> caffeinate -i bash reproduction/minimal/vast_guard.sh <instance_id> 8.50`. It copies results back and **destroys** the instance when the runs finish or before spend reaches the cap.
4. On the VM: `mokutil --sb-state` (must not be enabled); remove the preinstalled driver and reboot if the setup script asks; log in to Hugging Face (`huggingface-cli login`); then `MAX_JOBS=10 bash ~/gvm/reproduction/minimal/setup_cpu_vm.sh` (64 GB RAM: keep MAX_JOBS ≤ 10), `PROBES=1 bash ~/gvm/reproduction/minimal/gpu_bringup.sh`, and `run_fig11a.sh` in tmux.

## Alternative: Verda (ex-DataCrunch), everything on one GPU VM

Live price at checkout (2026-11-24): **$1.733/h** for 1× A100 40GB. Choose **Ubuntu 24.04** and a **≥200 GB** OS volume. Run setup with all cores: `MAX_JOBS=16 HF_TOKEN=... bash setup_cpu_vm.sh`. Budget ≈ $9 with GVM-AC, ≈ $7 with `SKIP_AC=1`. **The xsched/TGS baselines don't fit the $10 cap here** (+~1 h ≈ $1.75): use `SKIP_BASELINES=1` for setup and `METHODS="exclusive-lc exclusive-be GPreempt GVM GVMFT GVMAC"` for the queue.

1. Pick the plain Ubuntu 24.04 image. If `nvidia-smi` already works on first boot, a driver is preinstalled: run `sudo apt-get purge -y '*nvidia*' && sudo reboot` first.
2. First 5 minutes, before anything else: `mokutil --sb-state` must not say "enabled". If it does, the GVM modules can't load; delete the VM.
3. `scp` the `repro/` folder and `BurstGPT_adjust.csv` to the VM.
4. `setup_cpu_vm.sh` (same script, works on the GPU VM) → `gpu_bringup.sh` → `run_fig11a.sh`.
5. Copy `~/fig11a_results.tgz` back and **delete the VM**.

Use on-demand rather than spot for the setup: a preemption during the vLLM compile wastes more than spot saves.

## Notes

- **Not on GCP / not an A100:** the scripts don't depend on GCP. On Lambda, run `setup_cpu_vm.sh` directly on the GPU VM after removing the preinstalled driver (`sudo apt-get purge -y '*nvidia*' && sudo reboot`). On an A6000, set `TORCH_CUDA_ARCH_LIST=8.6` and read §2 of the plan first.
- **Kernel must not change** between setup and the GPU runs. The setup script disables unattended upgrades and holds the kernel; `gpu_bringup.sh` stops if the modules don't match.
- **TGS** runs in the authors' Docker image (`easonliu12138/gvm_cuda_12_9`) and pins its containers to CPUs 0-11, so the VM needs ≥ 12 vCPUs. Its launch scripts set `TGS_WORKER_IP=10.128.0.122` (the authors' machine), but the libraries the harness uses talk over a Unix socket and never read it.
- **Untested on real hardware.** If a step fails, `~/setup.log` and `~/fig11a_results/logs/<method>.log` are what to look at (or paste to me).

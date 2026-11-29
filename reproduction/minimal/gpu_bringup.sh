#!/bin/bash
# Run on the A100 VM booted from the gvm-fig11a image, once per boot
# (also after a spot preemption/restart). Loads the GVM driver and checks it.
#   bash ~/gvm/reproduction/minimal/gpu_bringup.sh            # load + checks
#   PROBES=1 bash ~/gvm/reproduction/minimal/gpu_bringup.sh   # + 3-min mechanism probes
set -uo pipefail

GVM=$HOME/gvm
KM=$GVM/gvm-gpu-kernel-modules
REPRO=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
ok() { printf 'OK    %s\n' "$*"; }
die() { printf 'STOP  %s\n' "$*" >&2; exit 1; }

lspci | grep -qi nvidia || die "no NVIDIA GPU visible (is this the GPU VM?)"
ok "GPU: $(lspci | grep -i nvidia | head -1 | cut -d: -f3-)"

vm=$(modinfo -F vermagic "$KM/kernel-open/nvidia.ko" | awk '{print $1}')
[ "$vm" = "$(uname -r)" ] || die "modules built for $vm but running $(uname -r); rebuild: (cd $KM && make modules -j\$(nproc))"
ok "kernel $(uname -r) matches the compiled modules"

if command -v mokutil >/dev/null && mokutil --sb-state 2>/dev/null | grep -q enabled; then
	die "Secure Boot is enabled; unsigned GVM modules cannot load. Recreate the VM without Secure Boot."
fi

# The debugfs tree is GVM-specific, so its absence means GVM's modules aren't loaded.
if ! sudo test -d /sys/kernel/debug/nvidia-uvm; then
	bash "$KM/scripts/deploy_modules.sh" >/dev/null || die "deploy_modules.sh failed; see sudo dmesg | tail -30"
fi
sudo test -d /sys/kernel/debug/nvidia-uvm || die "GVM debugfs missing: the stock nvidia-uvm is loaded, not GVM's"
ok "GVM modules loaded (debugfs present)"

drv=$(nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader 2>&1) || die "nvidia-smi failed: $drv"
[[ "$drv" == 575.57.08* ]] || die "driver/user-space mismatch: $drv"
ok "nvidia-smi: $drv"

echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null
echo always | sudo tee /sys/kernel/mm/transparent_hugepage/defrag >/dev/null
ok "host THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"

# The artifact's check also tests LLaMA-Factory, which this plan does not
# install, so that failure (and GVMAC's, when it was skipped) is tolerated.
out=$(cd "$GVM/exp" && ./run_check.sh 2>&1); echo "$out" | sed 's/^/      /'
bad=$(echo "$out" | grep '^FAIL' | grep -v 'LLaMA-Factory' || true)
if [ ! -d "$GVM/venv/VllmACVenv" ]; then bad=$(echo "$bad" | grep -vE 'adapted vLLM|GVMAC|gvm-notify' || true); fi
[ -z "$bad" ] || die "run_check failures above"
echo "$out" | grep -q 'PASS  GVM CUDA allocation interception' || die "interception-layer allocation test did not pass"
ok "run_check (LLaMA-Factory not installed: expected)"

# Optional baselines: report only, the queue skips whatever isn't ready.
if [ -x "$GVM/3rdparty/xsched/output/bin/xserver" ]; then ok "xsched built"; else echo "WARN  xsched not built: its run will be skipped"; fi
if sudo docker image inspect easonliu12138/gvm_cuda_12_9 >/dev/null 2>&1; then
	if g=$(sudo docker run --rm --gpus device=0 easonliu12138/gvm_cuda_12_9 nvidia-smi -L 2>&1); then
		ok "TGS container sees the GPU: $(echo "$g" | head -1)"
	else
		echo "WARN  TGS container can't use the GPU (TGS run will fail): $(echo "$g" | tail -2 | tr '\n' ' ')"
	fi
	[ "$(nproc)" -ge 12 ] || echo "WARN  TGS pins its containers to CPUs 0-11 but this VM has $(nproc)"
else
	echo "WARN  TGS Docker image missing: its run will be skipped"
fi

if [ "${PROBES:-0}" = 1 ]; then
	sudo -E "$GVM/venv/DiffusionVenv/bin/python" "$REPRO/probes/run_phase2.py" --gvm-root "$GVM" \
		--python "$GVM/venv/DiffusionVenv/bin/python" --only T0 T1 T4 T5 --out "$HOME/fig11a_results/probes" \
		|| echo "WARN  some probes failed: read ~/fig11a_results/probes/phase2_report.md before spending more GPU time"
fi
echo
echo "Ready. Start the runs inside tmux so an SSH drop doesn't stop them:"
echo "  tmux new -s fig11a 'bash $REPRO/minimal/run_fig11a.sh; bash'"

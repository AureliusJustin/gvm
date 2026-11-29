#!/bin/bash
# Prepare everything for the minimal Fig 11a reproduction. Works on a CPU-only
# VM (then make a disk image and boot the GPU VM from it) or directly on the
# GPU VM (Vast.ai, Verda).
#
# Run as the normal user (needs passwordless sudo), from anywhere:
#   bash setup_cpu_vm.sh 2>&1 | tee ~/setup.log
# after logging in to Hugging Face once (`huggingface-cli login`), or with
# HF_TOKEN set in your own shell.
# The HF account must have accepted the licenses of
#   meta-llama/Llama-3.2-3B  and  stabilityai/stable-diffusion-3.5-medium
# Copy BurstGPT_adjust.csv to ~/BurstGPT_adjust.csv first (scp from the Mac).
#
# Safe to re-run: every step skips work that is already done.
# SKIP_AC=1 skips the adapted-vLLM build (drops the GVMAC and xsched runs).
# SKIP_BASELINES=1 skips the xsched/TGS builds and the 12 GB TGS image.
set -euo pipefail

GVM=$HOME/gvm
CUDA_HOME=/usr/local/cuda-12.9
JOBS=${MAX_JOBS:-6}   # README default; lower it if the vLLM build runs out of RAM
log() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

HF_TOKEN_FILE=$HOME/.cache/huggingface/token
hf_token() { if [ -n "${HF_TOKEN:-}" ]; then echo "$HF_TOKEN"; elif [ -s "$HF_TOKEN_FILE" ]; then cat "$HF_TOKEN_FILE"; fi; }
hf_check() {  # both gated repos must be readable with the token
	local t r code; t=$(hf_token); [ -n "$t" ] || return 2
	command -v curl >/dev/null || return 3   # checked again before the downloads, after apt installs curl
	for r in meta-llama/Llama-3.2-3B/resolve/main/config.json stabilityai/stable-diffusion-3.5-medium/resolve/main/model_index.json; do
		code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $t" "https://huggingface.co/$r")
		[ "$code" = 200 ] || { echo "Hugging Face: HTTP $code for ${r%%/resolve*} (license not accepted, or bad token)"; return 1; }
	done
}
rc=0; hf_check || rc=$?
if [ $rc = 0 ]; then echo "Hugging Face access OK"
elif [ $rc = 3 ]; then echo "Hugging Face token found (checked before the downloads)"
elif [ $rc = 2 ]; then echo "No Hugging Face token yet: setup continues and waits for it before downloading models."
	echo "  Put it in $HF_TOKEN_FILE (e.g. from your laptop: ssh <vm> 'mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token', paste, Ctrl-D)"
else exit 1; fi

# GPU architecture to compile CUDA code for (default: the A100's 8.0).
# Read from the PCI device ID, since no NVIDIA driver is loaded during setup.
gpu_id=
for d in /sys/bus/pci/devices/*; do
	[ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] && [[ "$(cat "$d/class" 2>/dev/null)" == 0x03* ]] \
		&& { gpu_id=$(cat "$d/device"); break; }
done
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
	case "$gpu_id" in
		0x20*) TORCH_CUDA_ARCH_LIST=8.0 ;;            # GA100: A100, A30
		0x22*|0x24*|0x25*) TORCH_CUDA_ARCH_LIST=8.6 ;; # GA102-107: A6000, A40, A10, RTX 30xx
		0x26*|0x27*|0x28*) TORCH_CUDA_ARCH_LIST=8.9 ;; # AD102-107: RTX 6000 Ada, L40(S), L4, RTX 40xx
		0x23*) TORCH_CUDA_ARCH_LIST=9.0 ;;             # GH100: H100
		*) TORCH_CUDA_ARCH_LIST=8.0 ;;
	esac
fi
export TORCH_CUDA_ARCH_LIST
CUDA_GEN_CODE=${TORCH_CUDA_ARCH_LIST//./}
echo "Compiling CUDA code for compute capability $TORCH_CUDA_ARCH_LIST (PCI device ${gpu_id:-none}; override with TORCH_CUDA_ARCH_LIST)"
[ -f "$HOME/BurstGPT_adjust.csv" ] || [ -f "$HOME/BurstGPTDataset/burstgpt/BurstGPT_adjust.csv" ] || {
	echo "Copy BurstGPT_adjust.csv to ~/ first (from the Mac: data/burstgpt/BurstGPT_adjust.csv)"; exit 1; }

# A preinstalled NVIDIA driver (GPU-VM images, e.g. Vast.ai's "Ubuntu 22.04 VM")
# conflicts with GVM's 575.57.08 modules: remove it and reboot first.
# (A loaded 575.57.08 module is GVM's own, e.g. when re-running on the GPU VM.)
loaded=$(cat /sys/module/nvidia/version 2>/dev/null || true)
if { [ -n "$loaded" ] && [ "$loaded" != 575.57.08 ]; } || dpkg -l 2>/dev/null | grep -qE '^ii  (nvidia-driver|nvidia-kernel|libnvidia-compute)' \
	|| { command -v nvidia-uninstall >/dev/null && ! [ -e /usr/lib/x86_64-linux-gnu/libcuda.so.575.57.08 ]; }; then
	echo "A different NVIDIA driver is installed or loaded. Remove it, reboot, then re-run this script:"
	echo "  sudo nvidia-uninstall --silent 2>/dev/null; sudo apt-get purge -y '*nvidia*' 'libcuda*' 'cuda-*'; sudo apt-get autoremove -y; sudo reboot"
	exit 1
fi

log "1/8 Freeze the kernel (modules are compiled for exactly this kernel)"
# An automatic kernel upgrade before the GPU VM boots would make the GVM
# modules unloadable, so stop unattended upgrades and hold the kernel.
sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
sudo apt-get update -q
# Ubuntu 22.04 (Vast.ai VMs) has no python3.12 in its own archive: use deadsnakes.
if ! apt-cache show python3.12-venv >/dev/null 2>&1; then
	sudo apt-get install -y -q software-properties-common
	sudo add-apt-repository -y ppa:deadsnakes/ppa
	sudo apt-get update -q
fi
sudo apt-get install -y -q build-essential "linux-headers-$(uname -r)" python3.12-venv python3.12-dev python3-dev \
	patchelf git wget curl unzip pkg-config
sudo apt-mark hold "linux-image-$(uname -r)" "linux-headers-$(uname -r)" \
	$(dpkg -l | awk '/^ii  linux-(image|headers|modules)-(gcp|generic|virtual)/{print $2}') >/dev/null
echo "Kernel: $(uname -r) (held)"

# The fork = easonycliu/gvm @ 303b59c + the fixed GVM driver (stale eviction
# list entries corrupted GPU memory in the no-memory-limit baselines).
# GVM_REPO=https://github.com/easonycliu/gvm GVM_BRANCH=main gives the original.
GVM_REPO=${GVM_REPO:-https://github.com/AureliusJustin/gvm}
GVM_BRANCH=${GVM_BRANCH:-repro-fixes}
log "2/8 Clone $GVM_REPO ($GVM_BRANCH)"
[ -d "$GVM/.git" ] || git clone --recursive -b "$GVM_BRANCH" "$GVM_REPO" "$GVM"
git -C "$GVM" submodule sync --recursive
git -C "$GVM" submodule update --init --recursive
echo "gvm @ $(git -C "$GVM" rev-parse --short HEAD), driver @ $(git -C "$GVM/gvm-gpu-kernel-modules" rev-parse --short HEAD)"

log "3/8 CUDA 12.9.1 toolkit + 575.57.08 user-space driver (no kernel modules)"
# Same end state as the artifact's install_cuda.sh + install_nv_driver.sh, but
# non-interactive and without building NVIDIA's stock kernel modules.
cd "$GVM/gvm-gpu-kernel-modules/scripts"
[ -f cuda_12.9.1_575.57.08_linux.run ] || wget -q https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda_12.9.1_575.57.08_linux.run
[ -f NVIDIA-Linux-x86_64-575.57.08.run ] || wget -q https://us.download.nvidia.com/XFree86/Linux-x86_64/575.57.08/NVIDIA-Linux-x86_64-575.57.08.run
[ -x "$CUDA_HOME/bin/nvcc" ] || sudo sh cuda_12.9.1_575.57.08_linux.run --silent --toolkit --override
if ! [ -e /usr/lib/x86_64-linux-gnu/libcuda.so.575.57.08 ]; then
	sudo sh NVIDIA-Linux-x86_64-575.57.08.run --silent --no-kernel-modules --no-questions --ui=none
fi
ls /lib/firmware/nvidia/575.57.08/gsp_*.bin >/dev/null 2>&1 || echo "WARNING: GSP firmware for 575.57.08 not found in /lib/firmware/nvidia/575.57.08"
grep -q cuda-12.9 ~/.bashrc || echo "export PATH=$CUDA_HOME/bin:\$PATH" >> ~/.bashrc
export PATH=$CUDA_HOME/bin:$PATH
# Remove the downloads (~4.5 GB) so they don't end up in the image.
rm -f cuda_12.9.1_575.57.08_linux.run NVIDIA-Linux-x86_64-575.57.08.run

log "4/8 Compile the GVM kernel modules"
if ! [ -f "$GVM/gvm-gpu-kernel-modules/kernel-open/nvidia-uvm.ko" ]; then
	(cd "$GVM/gvm-gpu-kernel-modules" && make modules -j"$JOBS")
fi
ls -la "$GVM"/gvm-gpu-kernel-modules/kernel-open/nvidia{,-uvm,-modeset,-drm}.ko

log "5/8 Build the CUDA interception layer (gvm-cuda-driver)"
if ! [ -e "$GVM/gvm-cuda-driver/install/libcuda.so.1" ]; then
	cd "$GVM/gvm-cuda-driver"
	python3.12 -m venv .build-venv
	.build-venv/bin/pip install -q lief
	# No GPU here, so point the build at the installed user-space libcuda explicitly.
	PATH=$PWD/.build-venv/bin:$PATH make CUDA=/usr/lib/x86_64-linux-gnu/libcuda.so.575.57.08
	PATH=$PWD/.build-venv/bin:$PATH make install INSTALL=install CUDA=/usr/lib/x86_64-linux-gnu/libcuda.so.575.57.08
fi
ls "$GVM/gvm-cuda-driver/install"

log "6/8 Python environments (VllmVenv, DiffusionVenv, BenchmarkVenv)"
cd "$GVM"
mkvenv() { [ -x "venv/$1/bin/python" ] || { python3.12 -m venv "venv/$1" && "venv/$1/bin/pip" install -q --upgrade pip; }; }
mkvenv VllmVenv
venv/VllmVenv/bin/python -c 'import vllm' 2>/dev/null || venv/VllmVenv/bin/pip install -q transformers==4.57.6 vllm==0.10.1.1
mkvenv DiffusionVenv
venv/DiffusionVenv/bin/python -c 'import diffusers' 2>/dev/null || {
	venv/DiffusionVenv/bin/pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
	venv/DiffusionVenv/bin/pip install -q diffusers==0.34.0 transformers==4.55.4 accelerate sentencepiece protobuf; }
mkvenv BenchmarkVenv
venv/BenchmarkVenv/bin/python -c 'import aiohttp' 2>/dev/null || venv/BenchmarkVenv/bin/pip install -q aiohttp numpy tqdm transformers==4.55.4

log "7/8 Adapted vLLM for GVMAC and xsched (VllmACVenv; precompiled kernels, VLLM_COMPILE=1 builds them: 1-2 h)"
if [ "${SKIP_AC:-0}" = 1 ]; then
	echo "SKIP_AC=1: skipping (the GVMAC run will be dropped)"
elif ! venv/VllmACVenv/bin/python -c 'import vllm, gvm_notify' 2>/dev/null; then
	mkvenv VllmACVenv
	source venv/VllmACVenv/bin/activate
	pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
	cd apps/vllm
	python use_existing_torch.py
	pip install -q -r requirements/build.txt
	pip install -q --force-reinstall nvidia-nvtx-cu12==12.8.55
	pip install -q numpy==2.2.6 transformers==4.53.2
	export CUDA_HOME NVTOOLSEXT_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/nvtx"
	# One architecture only (detected above): cuts compile time several-fold.
	export MAX_JOBS=$JOBS
	# apps/vllm changes no csrc/ relative to upstream 396ee941, so reuse that
	# commit's compiled kernels (torch 2.7.1/cu128) instead of a 1-2 h build.
	# VLLM_COMPILE=1 forces the full build.
	if [ "${VLLM_COMPILE:-0}" != 1 ]; then
		export VLLM_USE_PRECOMPILED=1
		export VLLM_PRECOMPILED_WHEEL_LOCATION=https://wheels.vllm.ai/396ee941803d0382603f567bba41116bb3d04dda/vllm-1.0.0.dev-cp38-abi3-manylinux1_x86_64.whl
	fi
	pip install --no-build-isolation --editable .
	pip check || true
	cd "$GVM/gvm-notify" && make install-python
	python -c 'import gvm_notify, numpy, transformers; print("gvm-notify OK; numpy", numpy.__version__, "transformers", transformers.__version__)'
	deactivate
	cd "$GVM"
fi

log "7b/8 Baselines xsched and TGS (optional; SKIP_BASELINES=1 skips; failures here don't stop setup)"
# Both are other systems the paper compares against. They run last in the queue
# and are skipped there if anything below didn't build.
if [ "${SKIP_BASELINES:-0}" = 1 ]; then
	echo "SKIP_BASELINES=1: skipping (the xsched and TGS runs will be dropped)"
else
	sudo apt-get install -y -q cmake ca-certificates curl gnupg
	# xsched: its vLLM side runs from VllmACVenv (needs the adapted vLLM's hooks).
	if ! [ -x "$GVM/venv/VllmACVenv/bin/python" ]; then
		echo "xsched: VllmACVenv not built, skipping"
	elif ! [ -x "$GVM/3rdparty/xsched/output/bin/xserver" ]; then
		# Same as its `make cuda`, but with the GPU generation passed explicitly:
		# its CMake otherwise asks nvidia-smi, which can't work before GVM's
		# driver is loaded. (xsched has no sm80/sm89-specific code; both use its
		# generic path, as in the authors' A100 runs.)
		(cd "$GVM/3rdparty/xsched" && rm -rf build output \
			&& cmake -Bbuild -DCMAKE_INSTALL_PREFIX="$PWD/output" -DCMAKE_BUILD_TYPE=Release -DPLATFORM_CUDA=ON \
				-DSHIM_SOFTLINK=ON -DCONTAINER_SUPPORT=OFF -DBUILD_TEST=OFF -DCUDA_GEN_CODE="$CUDA_GEN_CODE" \
			&& cmake --build build --target install -- -j"$(nproc)") > "$HOME/xsched-build.log" 2>&1 \
			&& echo "xsched built" || echo "WARNING: xsched build failed, see ~/xsched-build.log (xsched run will be skipped)"
	fi
	# TGS: the harness only needs the CUDA interception libraries and the
	# authors' Docker image. (TGS's gRPC stubs are for its own cluster
	# scheduler, which the harness doesn't use.)
	if ! [ -f "$GVM/3rdparty/TGS/hijack/low-priority-lib/libcontroller.so" ]; then
		(cd "$GVM/3rdparty/TGS/hijack" && ./build.sh > "$HOME/tgs-build.log" 2>&1) \
			&& echo "TGS libraries built" || echo "WARNING: TGS build failed, see ~/tgs-build.log (TGS run will be skipped)"
	fi
	mkdir -p "$GVM/3rdparty/TGS/gsharing"
	tgs_docker() {  # Docker + NVIDIA container toolkit + the authors' TGS image
		command -v docker >/dev/null || sudo apt-get install -y -q docker.io || return 1
		sudo usermod -aG docker "$USER"
		if ! command -v nvidia-ctk >/dev/null; then
			curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
				| sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg || return 1
			curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
				| sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
				| sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null || return 1
			sudo apt-get update -q && sudo apt-get install -y -q nvidia-container-toolkit || return 1
		fi
		sudo nvidia-ctk runtime configure --runtime=docker >/dev/null && sudo systemctl restart docker || return 1
		# ~12 GB download, ~30 GB on disk.
		sudo docker image inspect easonliu12138/gvm_cuda_12_9 >/dev/null 2>&1 \
			|| sudo docker pull -q easonliu12138/gvm_cuda_12_9
	}
	tgs_docker && echo "TGS Docker image ready" || echo "WARNING: Docker/TGS image setup failed (TGS run will be skipped)"
fi

log "8/8 Models and trace"
for i in $(seq 360); do [ -n "$(hf_token)" ] && break; [ "$i" = 1 ] && echo "Waiting for a Hugging Face token in $HF_TOKEN_FILE ..."; sleep 10; done
hf_check || { echo "Fix Hugging Face access, then re-run this script (finished steps are skipped)"; exit 1; }
mkdir -p "$HOME/BurstGPTDataset/burstgpt"
[ -f "$HOME/BurstGPTDataset/burstgpt/BurstGPT_adjust.csv" ] || mv "$HOME/BurstGPT_adjust.csv" "$HOME/BurstGPTDataset/burstgpt/"
if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; fi
venv/VllmVenv/bin/huggingface-cli download meta-llama/Llama-3.2-3B --exclude "original/*" >/dev/null
venv/DiffusionVenv/bin/huggingface-cli download stabilityai/stable-diffusion-3.5-medium \
	--exclude "*.gguf" "sd3.5_medium.safetensors" "text_encoders/*" >/dev/null
du -sh ~/.cache/huggingface/hub/* 2>/dev/null || true
echo "BurstGPT_adjust.csv: $(( $(wc -l < "$HOME/BurstGPTDataset/burstgpt/BurstGPT_adjust.csv") - 1 )) rows (expected 1404294)"

log "Done. Disk used: $(df -h / | awk 'NR==2{print $3}')"
cat <<EOF
  On the GPU VM itself (Vast.ai, Verda): bash ~/gvm/reproduction/minimal/gpu_bringup.sh
  On a GCP CPU VM: stop it, make image gvm-fig11a from its disk, boot the A100 VM from it
  (see reproduction/minimal/README.md).
EOF

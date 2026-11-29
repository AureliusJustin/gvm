#!/bin/bash
# Minimal Fig 11a: run all configurations back to back, unattended. The
# baselines xsched and TGS go last and are skipped if they weren't built.
#   tmux new -s fig11a 'bash ~/gvm/reproduction/minimal/run_fig11a.sh; bash'
# Resumable: a method whose result files already exist is skipped, so after a
# spot preemption just run gpu_bringup.sh and this script again.
#
# Env: METHODS="exclusive-lc exclusive-be GPreempt GVM GVMFT GVMAC xsched TGS"  DURATION=600
#      (drop the baselines on a tight budget: METHODS="exclusive-lc exclusive-be GPreempt GVM GVMFT GVMAC")
set -uo pipefail

GVM=$HOME/gvm
EXP=$GVM/exp/vllm+diffusion
DATA=$GVM/data/overall/vllm+diffusion
DATASET=$HOME/BurstGPTDataset/burstgpt/BurstGPT_adjust.csv
DURATION=${DURATION:-600}
METHODS=${METHODS:-"exclusive-lc exclusive-be GPreempt GVM GVMFT GVMAC xsched TGS"}
OUT=${OUT:-$HOME/fig11a_results}   # vast_guard.sh treats "finished" in $HOME/fig11a_results/summary.txt as the end
REPRO=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
TARGET_MIB=${TARGET_MIB:-40960}   # memory.total of the paper's A100-40GB; larger GPUs imitate it
mkdir -p "$OUT/logs"
summary=$OUT/summary.txt

[ -f "$DATASET" ] || { echo "missing $DATASET"; exit 1; }
sudo test -d /sys/kernel/debug/nvidia-uvm || { echo "GVM driver not loaded: run gpu_bringup.sh first"; exit 1; }
sudo -v

TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BIGGER=0; [ "$TOTAL_MIB" -gt $((TARGET_MIB + 512)) ] && BIGGER=1
# vLLM sizes itself as a fraction of the GPU's *total* memory, so on a bigger
# GPU scale the artifact's fractions (0.8, and 0.65 for GVMAC) to get the
# A100's bytes. Always start from the original so re-runs don't compound.
SVR=$GVM/exp/start_vllm_server.sh
[ -f "$SVR.orig" ] || cp "$SVR" "$SVR.orig"
cp "$SVR.orig" "$SVR"
if [ "$BIGGER" = 1 ]; then
	u80=$(awk -v t="$TOTAL_MIB" -v g="$TARGET_MIB" 'BEGIN{printf "%.4f", 0.80*g/t}')
	u65=$(awk -v t="$TOTAL_MIB" -v g="$TARGET_MIB" 'BEGIN{printf "%.4f", 0.65*g/t}')
	sed -i -e "s/--gpu-memory-utilization 0\.8 /--gpu-memory-utilization $u80 /" \
		-e "s/--gpu-memory-utilization 0\.65 /--gpu-memory-utilization $u65 /" "$SVR"
	[ "$(grep -cE -- "--gpu-memory-utilization ($u80|$u65) " "$SVR")" -ge 2 ] \
		|| { echo "could not scale vLLM's memory fraction in $SVR"; exit 1; }
fi

# On a bigger GPU, a helper holds the extra memory (outside GVM) so the
# experiment sees an A100-40GB's free memory. See ballast.py.
BALLAST_PID=
trap '[ -n "$BALLAST_PID" ] && kill "$BALLAST_PID" 2>/dev/null' EXIT
start_ballast() {
	[ "$BIGGER" = 1 ] || return 0
	[ -n "$BALLAST_PID" ] && kill -0 "$BALLAST_PID" 2>/dev/null && return 0
	local idle; idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
	env -u LD_LIBRARY_PATH -u LD_PRELOAD "$GVM/venv/DiffusionVenv/bin/python" "$REPRO/minimal/ballast.py" \
		--target-mib "$TARGET_MIB" --idle-used-mib "$idle" > "$OUT/logs/ballast.log" 2>&1 &
	BALLAST_PID=$!
	for _ in $(seq 90); do
		grep -q '^ballast:' "$OUT/logs/ballast.log" 2>/dev/null && break
		kill -0 "$BALLAST_PID" 2>/dev/null || break
		sleep 1
	done
	kill -0 "$BALLAST_PID" 2>/dev/null || { echo "ballast failed: see $OUT/logs/ballast.log" | tee -a "$summary"; exit 1; }
	echo "      $(grep '^ballast:' "$OUT/logs/ballast.log" | tail -1)" | tee -a "$summary"
}
gpu_apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -vx "${BALLAST_PID:-none}"; }

label_of() { case $1 in GVM) echo GVM-2-10 ;; GVMFT) echo GVMFT-2-10 ;; *) echo "$1" ;; esac; }  # GVM-<lc>-<be> = static GVM with those priorities

done_already() {  # result files the plot needs for this method
	local l; l=$(label_of "$1")
	case $1 in
		exclusive-lc) ls "$DATA"/vllm-"$l"-*.json >/dev/null 2>&1 ;;
		exclusive-be) ls "$DATA"/diffusion-"$l"-*.txt >/dev/null 2>&1 ;;
		*) ls "$DATA"/vllm-"$l"-*.json "$DATA"/diffusion-"$l"-*.txt >/dev/null 2>&1 ;;
	esac
}

gpu_idle() {  # kill leftovers from a previous run, then wait for an empty GPU
	pkill -INT -f 'vllm.entrypoints|diffusion_sd3.py|benchmark_serving.py|launch_scheduler.py' 2>/dev/null
	sudo pkill -INT -f launch_scheduler.py 2>/dev/null
	sudo pkill -f 'xsched/output/bin/xserver' 2>/dev/null
	command -v docker >/dev/null && sudo docker rm -f job_1 job_2 >/dev/null 2>&1
	for _ in $(seq 60); do
		[ -z "$(gpu_apps)" ] && return 0
		sleep 2
	done
	echo "GPU still busy after 120 s; killing: $(gpu_apps | tr '\n' ' ')"
	gpu_apps | xargs -r sudo kill -9
	sleep 5
}

echo "=== Fig 11a queue started $(date) on $(nvidia-smi --query-gpu=name --format=csv,noheader) ($TOTAL_MIB MiB)" | tee -a "$summary"
[ "$BIGGER" = 1 ] && echo "      imitating a ${TARGET_MIB} MiB A100: vLLM memory fraction 0.8 -> $u80, 0.65 -> $u65, plus ballast" | tee -a "$summary"
for m in $METHODS; do
	if done_already "$m"; then echo "skip  $m (results exist)" | tee -a "$summary"; continue; fi
	if [ "$m" = GVMAC ] && ! [ -x "$GVM/venv/VllmACVenv/bin/python" ]; then
		echo "skip  GVMAC (VllmACVenv not built)" | tee -a "$summary"; continue
	fi
	if [ "$m" = xsched ] && ! { [ -x "$GVM/3rdparty/xsched/output/bin/xserver" ] && [ -x "$GVM/venv/VllmACVenv/bin/python" ]; }; then
		echo "skip  xsched (not built)" | tee -a "$summary"; continue
	fi
	if [ "$m" = TGS ] && ! { [ -f "$GVM/3rdparty/TGS/hijack/low-priority-lib/libcontroller.so" ] \
			&& sudo docker image inspect easonliu12138/gvm_cuda_12_9 >/dev/null 2>&1; }; then
		echo "skip  TGS (libraries or Docker image missing)" | tee -a "$summary"; continue
	fi
	gpu_idle
	start_ballast
	args=(--method="$m" --duration="$DURATION" --eval=overall)
	if [[ $m =~ ^GVM-([0-9]+)-([0-9]+)$ ]]; then  # static GVM with other priorities (Fig 14 sweep)
		args=(--method=GVM --lcpriority="${BASH_REMATCH[1]}" --bepriority="${BASH_REMATCH[2]}" --duration="$DURATION" --eval=overall)
	fi
	[ "$m" != exclusive-be ] && args+=(--dataset="$DATASET")
	start=$(date +%s)
	echo "--- $(date +%H:%M:%S) $m: ../run_all.sh ${args[*]}"
	# run_all.sh needs ~3-5 min of startup on top of DURATION; cap the whole run.
	cmd="cd $(printf %q "$EXP") && timeout -s INT -k 180 $((DURATION + 1500)) ../run_all.sh $(printf '%q ' "${args[@]}")"
	# The harness calls docker without sudo. If this shell predates joining
	# the docker group (setup added it), run with that group via sg.
	if [ "$m" = TGS ] && ! docker info >/dev/null 2>&1; then
		sg docker -c "$cmd" > "$OUT/logs/$m.log" 2>&1
	else
		bash -c "$cmd" > "$OUT/logs/$m.log" 2>&1
	fi
	rc=$?
	mins=$(( ($(date +%s) - start) / 60 ))
	if done_already "$m"; then
		echo "ok    $m  (${mins} min)" | tee -a "$summary"
	else
		echo "FAIL  $m  (rc=$rc, ${mins} min): see logs/$m.log" | tee -a "$summary"
		tail -5 "$OUT/logs/$m.log" | sed 's/^/      /' | tee -a "$summary"
	fi
done
gpu_idle

mkdir -p "$OUT/data/vllm+diffusion"
cp -p "$DATA"/* "$OUT/data/vllm+diffusion/" 2>/dev/null
cp -rp "$GVM/exp/scheduler_logs" "$OUT/" 2>/dev/null
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1
git -C "$GVM" rev-parse HEAD > "$OUT/gvm-commit.txt"
tar -C "$HOME" -czf "$HOME/fig11a_results.tgz" fig11a_results
echo "=== finished $(date). Copy back with:" | tee -a "$summary"
echo "  scp the file ~/fig11a_results.tgz to your laptop (vast_guard.sh does this on Vast), then DELETE the VM" | tee -a "$summary"

#!/bin/bash
# After round 1: run GVM once on the original driver (b2b6b18, NULL-crash fix
# only), switch back to the fixed driver, then run the repeats.
set -uo pipefail
S=142; DUR=$(( 120000 / S ))
H=$(dirname "$(readlink -f "$0")")
DATA=$HOME/gvm/data/overall/vllm+diffusion
SUM=$HOME/fig11a_results/summary.txt
idle() { for i in $(seq 120); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 5; done; return 1; }
swap_driver() {  # $1 = module tree
	idle || { echo "GPU not idle, aborting driver swap" >> $SUM; exit 1; }
	bash "$1/scripts/deploy_modules.sh" > $HOME/deploy_$(basename $1).log 2>&1
	sudo test -d /sys/kernel/debug/nvidia-uvm && nvidia-smi -L >/dev/null || { echo "driver load failed: $1" >> $SUM; exit 1; }
	echo "=== $(date +%H:%M:%S) driver now $(git -C $1 log --oneline -1)" >> $SUM
}
grep -q BUILD_EXIT=0 $HOME/driver_old_build.log || { echo "old driver build failed" >> $SUM; exit 1; }
mkdir -p $HOME/rounds/gvm_fixed_r1 $HOME/rounds/gvm_olddriver $HOME/rounds/r1b
swap_driver $HOME/driver_old
mv $DATA/*-GVM-2-10-2*.* $HOME/rounds/gvm_fixed_r1/
GVM_TIME_SCALE=$S DURATION=$DUR METHODS=GVM OUT=$HOME/olddrv bash $H/run_fig11a.sh
grep -E "^(ok|FAIL)" $HOME/olddrv/summary.txt | sed 's/^/olddriver: /' >> $SUM
mv $DATA/*-GVM-2-10-2*.* $HOME/rounds/gvm_olddriver/
cp $HOME/gvm/exp/scheduler_logs/* $HOME/rounds/gvm_olddriver/ 2>/dev/null
mv $HOME/rounds/gvm_fixed_r1/* $DATA/
swap_driver $HOME/gvm/gvm-gpu-kernel-modules
for l in GPreempt GVM-2-10 GVMAC; do mv $DATA/*-$l-2*.* $HOME/rounds/r1b/; done
echo "=== $(date +%H:%M:%S) repeats on the fixed driver: GPreempt GVM GVMAC" >> $SUM
GVM_TIME_SCALE=$S DURATION=$DUR METHODS="GPreempt GVM GVMAC" bash $H/run_fig11a.sh
echo ALL_DONE >> $SUM

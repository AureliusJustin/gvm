#!/bin/bash
# Spare-budget runs at speed 142: strictest-priority GVM, two more static-GVM
# priority settings (Fig 14 curve), and the Exclusive repeat.
set -uo pipefail
S=142; DUR=$(( 120000 / S ))
DATA=$HOME/gvm/data/overall/vllm+diffusion
SUM=$HOME/fig11a_results/summary.txt
echo "=== $(date +%H:%M:%S) extras: GVM-0-15 GVM-2-6 GVM-2-2, then Exclusive repeat" >> $SUM
GVM_TIME_SCALE=$S DURATION=$DUR METHODS="GVM-0-15 GVM-2-6 GVM-2-2" bash "$(dirname "$(readlink -f "$0")")"/run_fig11a.sh
mkdir -p $HOME/rounds/excl_r1 && mv $DATA/vllm-exclusive-lc-*.json $HOME/rounds/excl_r1/
GVM_TIME_SCALE=$S DURATION=$DUR METHODS="exclusive-lc" bash "$(dirname "$(readlink -f "$0")")"/run_fig11a.sh
echo EXTRAS_DONE >> $SUM

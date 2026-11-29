#!/bin/bash
# Heavier-load rerun: round 1 runs every configuration once at replay speed S
# (Exclusive comes from calibrate_speed.sh); round 2 repeats the key ones.
#   bash run_rounds.sh <speed> "<round-2 methods>"
set -uo pipefail
S=${1:?speed}
R2=${2:-"exclusive-lc GPreempt GVM GVMAC"}
DUR=$(( 120000 / S ))
H=$(dirname "$0")
DATA=$HOME/gvm/data/overall/vllm+diffusion
label() { case $1 in GVM) echo GVM-2-10;; GVMFT) echo GVMFT-2-10;; *) echo "$1";; esac; }
echo "=== $(date +%H:%M:%S) round 1 at speed $S, duration $DUR s" >> "$HOME/fig11a_results/summary.txt"
METHODS="GPreempt GVM GVMAC GVMFT exclusive-be TGS xsched" GVM_TIME_SCALE=$S DURATION=$DUR bash "$H/run_fig11a.sh"
# round 2: set round-1 results aside so run_fig11a.sh doesn't skip them
mkdir -p "$HOME/rounds/r1"
for m in $R2; do mv "$DATA"/*-"$(label "$m")"-2*.* "$HOME/rounds/r1/" 2>/dev/null; done
echo "=== $(date +%H:%M:%S) round 2 (repeats): $R2" >> "$HOME/fig11a_results/summary.txt"
METHODS="$R2" GVM_TIME_SCALE=$S DURATION=$DUR bash "$H/run_fig11a.sh"
echo ROUNDS_DONE >> "$HOME/fig11a_results/summary.txt"

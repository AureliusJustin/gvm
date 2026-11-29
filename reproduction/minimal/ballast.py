#!/usr/bin/env python3
"""Make a GPU larger than 40 GB look like an A100-40GB to the experiment.

Holds plain device memory (cudaMalloc, outside GVM's CUDA interception, so GVM
can never evict or swap it) until the GPU's free memory equals what an idle
A100-40GB has: target_mib minus the driver's own idle usage. Everything else in
the artifact (GVM's byte limits, vLLM's KV cache) then sees the same headroom
as in the paper. run_fig11a.sh starts it with LD_LIBRARY_PATH/LD_PRELOAD unset.

Usage: ballast.py --target-mib 40960 --idle-used-mib <nvidia-smi memory.used with no processes>
Prints one status line, then sleeps until SIGTERM/SIGINT.
"""
import argparse
import signal
import sys
import time

import torch

MiB = 1 << 20

ap = argparse.ArgumentParser()
ap.add_argument("--target-mib", type=int, default=40960, help="memory.total of the GPU to imitate")
ap.add_argument("--idle-used-mib", type=int, required=True, help="memory.used of this GPU with no processes")
a = ap.parse_args()

torch.cuda.init()
free, total = torch.cuda.mem_get_info()          # after this process's own context exists
target_free = (a.target_mib - a.idle_used_mib) * MiB
need = free - target_free
if need <= 0:
    print(f"ballast: not needed (free {free / MiB:.0f} MiB <= target {target_free / MiB:.0f} MiB)", flush=True)
    sys.exit(0)

buf = torch.empty(need, dtype=torch.uint8, device="cuda")
buf.fill_(0)                                       # make sure the pages are really backed
torch.cuda.synchronize()
free_after, _ = torch.cuda.mem_get_info()
print(f"ballast: holding {need / 2**30:.2f} GiB of {total / 2**30:.1f} GiB; "
      f"free now {free_after / MiB:.0f} MiB (target {target_free / MiB:.0f} MiB)", flush=True)

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
while True:
    time.sleep(3600)

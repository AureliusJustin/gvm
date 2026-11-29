#!/usr/bin/env python3
"""Allocate N GiB on the GPU through the GVM shim, fill it with a known pattern,
then keep verifying it (and optionally keep touching it).

Prints machine-readable lines:  READY pid=<pid> bytes=<n>
                                VERIFY ok=<0|1> t=<s> sweep_s=<s>
Every verify sweep reads every page, so evicted pages fault back in; a wrong
checksum means GVM's swap path corrupted data.
"""
import argparse
import os
import signal
import sys
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--gib", type=float, required=True)
p.add_argument("--chunk-mib", type=int, default=256, help="allocation granularity")
p.add_argument("--verify-interval", type=float, default=2.0, help="seconds between sweeps (0 = continuous)")
p.add_argument("--duration", type=float, default=3600.0)
args = p.parse_args()

stop = False


def on_sig(signum, frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_sig)
signal.signal(signal.SIGINT, on_sig)

chunk_elems = args.chunk_mib * (1 << 20) // 4
n_chunks = max(1, int(args.gib * 1024 // args.chunk_mib))
torch.cuda.init()
torch.cuda.synchronize()
fill_start = time.time()
chunks, expected = [], []
for i in range(n_chunks):
    # In-place fill: no temporaries, so memory.current ~= the chunks themselves
    # (cached temporaries would stay charged to the container).
    t = torch.arange(chunk_elems, dtype=torch.int32, device="cuda")
    t.bitwise_xor_(i * 2654435761 & 0x7FFFFFFF)
    chunks.append(t)
torch.cuda.synchronize()
fill_s = time.time() - fill_start


def checksum(t):
    return int(torch.sum(t, dtype=torch.int64).item())


expected = [checksum(t) for t in chunks]
print(f"FILL s={fill_s:.3f}", flush=True)
print(f"READY pid={os.getpid()} bytes={n_chunks * chunk_elems * 4}", flush=True)

t0 = time.time()
while not stop and time.time() - t0 < args.duration:
    s = time.time()
    ok = all(checksum(t) == e for t, e in zip(chunks, expected))
    print(f"VERIFY ok={int(ok)} t={time.time() - t0:.2f} sweep_s={time.time() - s:.3f}", flush=True)
    if not ok:
        sys.exit(3)
    if args.verify_interval > 0:
        time.sleep(args.verify_interval)

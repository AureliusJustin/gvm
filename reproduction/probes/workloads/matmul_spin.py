#!/usr/bin/env python3
"""Compute-bound spinner: back-to-back fp16 matmuls on one stream.

Every --sync-every iterations it synchronizes and prints
    TICK t=<unix time> iters=<cumulative>
so a controller can compute throughput over any window and see stalls
(freeze, preemption, timeslice share) with ~ms resolution.
"""
import argparse
import os
import signal
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=4096)
p.add_argument("--sync-every", type=int, default=20)
p.add_argument("--duration", type=float, default=3600.0)
args = p.parse_args()

stop = False


def on_sig(signum, frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_sig)
signal.signal(signal.SIGINT, on_sig)

a = torch.randn(args.n, args.n, device="cuda", dtype=torch.float16)
b = torch.randn(args.n, args.n, device="cuda", dtype=torch.float16)
c = torch.empty_like(a)
stream = torch.cuda.Stream()
torch.cuda.synchronize()
print(f"READY pid={os.getpid()}", flush=True)

iters = 0
t0 = time.time()
with torch.cuda.stream(stream):
    while not stop and time.time() - t0 < args.duration:
        for _ in range(args.sync_every):
            torch.matmul(a, b, out=c)
        stream.synchronize()
        iters += args.sync_every
        print(f"TICK t={time.time():.6f} iters={iters}", flush=True)

#!/usr/bin/env python3
"""Register with gvm-notify and print every memory.limit.high notice as
    NOTICE t=<unix time> limit=<bytes> current=<bytes>
A small CUDA allocation first initializes the context/UVM fd that
gvm_notify.register_notify() looks up."""
import os
import signal
import time

import torch

x = torch.ones(1 << 20, device="cuda")  # 4 MiB through the shim -> UVM initialized
torch.cuda.synchronize()

import gvm_notify  # noqa: E402

gvm_notify.register_notify()
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
print(f"READY pid={os.getpid()}", flush=True)
while True:
    n = gvm_notify.wait_notice()
    print(f"NOTICE t={time.time():.6f} limit={n['limit_memory']} current={n['current_memory']}", flush=True)

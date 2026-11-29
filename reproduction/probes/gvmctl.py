"""Tiny helper for GVM's per-process debugfs control files.

Layout (released driver): /sys/kernel/debug/nvidia-uvm/processes/<pid>/<gpu>/
  memory.limit.high  memory.limit.low  memory.current  memory.swap.current
  compute.priority   compute.freeze    gcgroup.stat
Writing requires root (debugfs).
"""
import os
import time

BASE = "/sys/kernel/debug/nvidia-uvm/processes"
UNLIMITED = (1 << 64) - 1
GiB = 1 << 30
FILES = ("memory.limit.high", "memory.limit.low", "memory.current",
         "memory.swap.current", "compute.priority", "compute.freeze", "gcgroup.stat")


def pdir(pid, gpu=0):
    return os.path.join(BASE, str(pid), str(gpu))


def wait_for_dir(pid, gpu=0, timeout=120.0):
    """Block until the driver has created the process's control directory."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.isdir(pdir(pid, gpu)):
            return True
        time.sleep(0.2)
    return False


def read(pid, name, gpu=0):
    with open(os.path.join(pdir(pid, gpu), name)) as f:
        return f.read().strip()


def read_int(pid, name, gpu=0):
    return int(read(pid, name, gpu).split()[0])


def write(pid, name, value, gpu=0):
    with open(os.path.join(pdir(pid, gpu), name), "w") as f:
        f.write(f"{value}\n")


def stat(pid, gpu=0):
    out = {}
    for line in read(pid, "gcgroup.stat", gpu).splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            out[k.strip()] = int(v.strip())
    return out


def snapshot(pid, gpu=0):
    snap = {}
    for name in FILES:
        try:
            snap[name] = read(pid, name, gpu)
        except OSError as e:
            snap[name] = f"<{e.strerror}>"
    return snap

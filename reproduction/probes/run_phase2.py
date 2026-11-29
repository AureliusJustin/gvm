#!/usr/bin/env python3
"""Phase 2: check each GVM mechanism in isolation before end-to-end runs.

Run on the GPU VM as root (debugfs writes need it), e.g.:
  sudo -E python3 run_phase2.py --gvm-root ~/gvm \
      --python ~/gvm/venv/DiffusionVenv/bin/python \
      --notify-python ~/gvm/venv/VllmACVenv/bin/python --out results/phase2

Tests (each ~10-60 s):
  T0 env         debugfs, module params (incl. repro ablation switches), shim, driver version
  T1 accounting  memory.current vs bytes actually touched
  T2 limit.high  usage drops to the limit, swap rises, data stays correct
  T3 limit.low   protected container is not evicted under device pressure
  T4 timeslice   compute.priority 2 vs 10 changes GPU share; torch launches counted
  T5 freeze      compute.freeze stops and resumes kernel progress
  T6 stat        gcgroup.stat counters vs an exact launch count
  T7 notify      each memory.limit.high write delivers a matching notice
  T8 overhead    shim vs no shim: matmul rate and alloc+first-touch time
  T9 containment a GPU fault in one process leaves another running
Writes <out>/phase2_report.json and <out>/phase2_report.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gvmctl  # noqa: E402
from gvmctl import GiB, UNLIMITED  # noqa: E402

WL = HERE / "workloads"
BIN = HERE / "bin"


# ----------------------------------------------------------------------------- processes
class Proc:
    """A workload subprocess whose stdout lines are captured with arrival times."""

    def __init__(self, cmd, shim_dir=None, name=""):
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        if shim_dir:
            env["LD_LIBRARY_PATH"] = f"{shim_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        self.name = name or Path(cmd[1] if len(cmd) > 1 else cmd[0]).name
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, env=env)
        self.lines = []  # (arrival time, line)
        self.lock = threading.Lock()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            with self.lock:
                self.lines.append((time.time(), line.rstrip("\n")))

    @property
    def pid(self):
        return self.p.pid

    def wait_line(self, prefix, timeout=300.0):
        deadline = time.time() + timeout
        seen = 0
        while time.time() < deadline:
            with self.lock:
                new = self.lines[seen:]
                seen = len(self.lines)
            for _, line in new:
                if line.startswith(prefix):
                    return line
            if self.p.poll() is not None and seen == len(self.lines):
                break
            time.sleep(0.05)
        raise RuntimeError(f"{self.name}: no '{prefix}' line (exit={self.p.poll()}); tail:\n" + self.tail())

    def matching(self, prefix):
        with self.lock:
            return [(t, l) for t, l in self.lines if l.startswith(prefix)]

    def tail(self, n=15):
        with self.lock:
            return "\n".join(l for _, l in self.lines[-n:])

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


def kv(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def ticks(proc):
    """[(t_unix_from_line, iters)] from matmul_spin TICK lines."""
    out = []
    for _, l in proc.matching("TICK"):
        d = kv(l)
        out.append((float(d["t"]), int(d["iters"])))
    return out


def rate(proc, t_start, t_end):
    """Iterations/s of a matmul_spin between two wall-clock times."""
    pts = [x for x in ticks(proc) if t_start <= x[0] <= t_end]
    if len(pts) < 2:
        return 0.0
    return (pts[-1][1] - pts[0][1]) / max(1e-9, pts[-1][0] - pts[0][0])


# ----------------------------------------------------------------------------- tests
class Runner:
    def __init__(self, args):
        self.a = args
        self.shim = str(Path(args.gvm_root) / "gvm-cuda-driver" / "install")
        self.results = []
        self.procs = []

    def spawn(self, cmd, shim=True, name=""):
        p = Proc(cmd, self.shim if shim else None, name)
        self.procs.append(p)
        return p

    def py(self, script, *argv, shim=True, python=None):
        return self.spawn([python or self.a.python, str(WL / script), *map(str, argv)], shim=shim, name=script)

    def record(self, test, status, summary, **data):
        self.results.append({"test": test, "status": status, "summary": summary, "data": data})
        print(f"[{status:4s}] {test}: {summary}", flush=True)

    def cleanup(self):
        for p in self.procs:
            p.stop()
        self.procs = []

    def ready(self, proc):
        line = proc.wait_line("READY")
        if not gvmctl.wait_for_dir(proc.pid):
            raise RuntimeError(f"{proc.name} pid {proc.pid}: no debugfs dir {gvmctl.pdir(proc.pid)}")
        return kv(line)

    def device_total_gib(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        return int(out[0]) / 1024

    # T0 ------------------------------------------------------------------
    def t0_env(self):
        checks = {
            "debugfs": os.path.isdir(gvmctl.BASE),
            "shim libcuda.so.1": os.path.exists(os.path.join(self.shim, "libcuda.so.1")),
        }
        params = {}
        for p in ("uvm_perf_promote_2m_faults", "gvm_per_pid_victims", "gvm_lazy_free"):
            path = f"/sys/module/nvidia_uvm/parameters/{p}"
            params[p] = open(path).read().strip() if os.path.exists(path) else None
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        thp = open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip()
        ok = all(checks.values()) and "575.57.08" in drv
        missing = [k for k, v in params.items() if v is None]
        self.record("T0 env", "PASS" if ok and not missing else ("WARN" if ok else "FAIL"),
                    f"driver='{drv}', params={params}, THP='{thp}'" + (f", missing params {missing}" if missing else ""),
                    checks=checks, params=params, driver=drv, thp=thp)

    # T1 + T2 -------------------------------------------------------------
    def t1_t2_memory(self):
        gib = self.a.hog_gib
        hog = self.py("mem_hog.py", "--gib", gib, "--verify-interval", 1)
        info = self.ready(hog)
        pid, nbytes = hog.pid, int(info["bytes"])
        time.sleep(2)
        cur = gvmctl.read_int(pid, "memory.current")
        ratio = cur / nbytes
        self.record("T1 accounting", "PASS" if 0.95 <= ratio <= 1.15 else "FAIL",
                    f"memory.current={cur / GiB:.2f} GiB for {nbytes / GiB:.2f} GiB touched (ratio {ratio:.3f})",
                    current=cur, touched=nbytes, snapshot=gvmctl.snapshot(pid))

        limit = nbytes // 2
        t_set = time.time()
        gvmctl.write(pid, "memory.limit.high", limit)
        deadline, settled = time.time() + 15, None
        while time.time() < deadline:
            if gvmctl.read_int(pid, "memory.current") <= limit + 128 * (1 << 20):
                settled = time.time() - t_set
                break
            time.sleep(0.1)
        time.sleep(max(4.0, 3 * self.a.sweep_wait))  # several verify sweeps under the limit
        cur2 = gvmctl.read_int(pid, "memory.current")
        swap = gvmctl.read_int(pid, "memory.swap.current")
        verifies = [kv(l) for t, l in hog.matching("VERIFY") if t > t_set]
        all_ok = bool(verifies) and all(v["ok"] == "1" for v in verifies)
        sweeps = [float(v["sweep_s"]) for v in verifies]
        # each sweep re-faults the evicted half: ~(nbytes - limit) in and out
        bw = (nbytes - limit) / (sum(sweeps) / len(sweeps)) / GiB if sweeps else 0.0
        ok = settled is not None and cur2 <= limit * 1.05 and swap >= 0.5 * (nbytes - limit) and all_ok
        self.record("T2 limit.high", "PASS" if ok else "FAIL",
                    f"limit {limit / GiB:.2f} GiB: settled in {settled}s, current={cur2 / GiB:.2f} GiB, "
                    f"swap={swap / GiB:.2f} GiB, {len(verifies)} verify sweeps all_ok={all_ok}, "
                    f"~{bw:.2f} GiB/s one-way re-fault rate",
                    limit=limit, settle_s=settled, current=cur2, swap=swap, sweeps_s=sweeps)
        gvmctl.write(pid, "memory.limit.high", UNLIMITED)
        time.sleep(3)
        self.record("T2b unlimit", "INFO",
                    f"after limit=UNLIMITED: current={gvmctl.read_int(pid, 'memory.current') / GiB:.2f} GiB, "
                    f"swap={gvmctl.read_int(pid, 'memory.swap.current') / GiB:.2f} GiB")
        self.cleanup()

    # T3 ------------------------------------------------------------------
    def t3_limit_low(self):
        total = self.device_total_gib()
        a = self.py("mem_hog.py", "--gib", self.a.protected_gib, "--verify-interval", 1)
        self.ready(a)
        gvmctl.write(a.pid, "memory.limit.low", int((self.a.protected_gib + 0.5) * GiB))
        b_gib = total - 2  # the shim refuses a single process > device total
        b = self.py("mem_hog.py", "--gib", f"{b_gib:.1f}", "--verify-interval", 0)
        self.ready(b)
        time.sleep(self.a.pressure_s)
        a_swap = gvmctl.read_int(a.pid, "memory.swap.current")
        b_swap = gvmctl.read_int(b.pid, "memory.swap.current")
        ok = a_swap < 256 * (1 << 20) and b_swap > 0
        self.record("T3 limit.low", "PASS" if ok else "FAIL",
                    f"protected A swap={a_swap / GiB:.3f} GiB, aggressor B ({b_gib:.0f} GiB) swap={b_swap / GiB:.2f} GiB",
                    a=gvmctl.snapshot(a.pid), b=gvmctl.snapshot(b.pid))
        # control: drop protection and see whether A now gets evicted
        gvmctl.write(a.pid, "memory.limit.low", 0)
        time.sleep(self.a.pressure_s)
        self.record("T3b no-protection control", "INFO",
                    f"limit.low=0: A swap={gvmctl.read_int(a.pid, 'memory.swap.current') / GiB:.2f} GiB")
        self.cleanup()

    # T4 ------------------------------------------------------------------
    def t4_timeslice(self):
        w = self.a.window_s
        a = self.py("matmul_spin.py")
        self.ready(a)
        time.sleep(2)
        t = time.time(); time.sleep(w); solo = rate(a, t, time.time())
        st0 = gvmctl.stat(a.pid)
        b = self.py("matmul_spin.py")
        self.ready(b)
        time.sleep(2)
        t = time.time(); time.sleep(w); ra, rb = rate(a, t, time.time()), rate(b, t, time.time())
        default = (ra / solo, rb / solo)
        phases = {}
        for pa, pb in ((2, 10), (10, 2)):
            gvmctl.write(a.pid, "compute.priority", pa)
            gvmctl.write(b.pid, "compute.priority", pb)
            time.sleep(2)
            t = time.time(); time.sleep(w)
            phases[f"{pa}-{pb}"] = (rate(a, t, time.time()) / solo, rate(b, t, time.time()) / solo)
        st1 = gvmctl.stat(a.pid)
        hi, lo = phases["2-10"]
        lo2, hi2 = phases["10-2"]
        ok = hi >= 0.85 and lo <= 0.15 and hi2 >= 0.85 and lo2 <= 0.15
        self.record("T4 timeslice", "PASS" if ok else "FAIL",
                    f"solo {solo:.0f} it/s; share (A,B): default {default[0]:.2f}/{default[1]:.2f}, "
                    f"prio 2/10 {hi:.2f}/{lo:.2f}, prio 10/2 {lo2:.2f}/{hi2:.2f}",
                    solo=solo, default=default, phases=phases)
        sub = st1.get("nr_submitted_kernels", 0) - st0.get("nr_submitted_kernels", 0)
        self.record("T4b torch launches visible", "PASS" if sub > 0 else "FAIL",
                    f"nr_submitted_kernels grew by {sub} during the matmul phases (GVM-FT depends on this)",
                    before=st0, after=st1)
        self.cleanup()

    # T5 ------------------------------------------------------------------
    def t5_freeze(self):
        a = self.py("matmul_spin.py")
        self.ready(a)
        time.sleep(3)
        t_f = time.time()
        gvmctl.write(a.pid, "compute.freeze", 1)
        time.sleep(self.a.freeze_s)
        t_u = time.time()
        gvmctl.write(a.pid, "compute.freeze", 0)
        time.sleep(3)
        ts = [x[0] for x in ticks(a)]
        after_f = [x for x in ts if x > t_f]
        stop_lat = (max([x for x in ts if t_f < x < t_u], default=t_f) - t_f)
        frozen_ticks = [x for x in ts if t_f + 0.5 < x < t_u]
        resumed = [x for x in ts if x > t_u]
        resume_lat = (resumed[0] - t_u) if resumed else None
        ok = not frozen_ticks and resume_lat is not None and resume_lat < 1.0 and bool(after_f)
        self.record("T5 freeze", "PASS" if ok else "FAIL",
                    f"last tick {stop_lat * 1000:.1f} ms after freeze; {len(frozen_ticks)} ticks while frozen; "
                    f"resumed after {resume_lat if resume_lat is None else f'{resume_lat * 1000:.1f} ms'}",
                    stop_latency_s=stop_lat, frozen_ticks=len(frozen_ticks), resume_latency_s=resume_lat)
        self.cleanup()

    # T6 ------------------------------------------------------------------
    def t6_stat(self):
        n, burst = self.a.launches, 1000
        p = self.spawn([str(BIN / "launch_count"), str(n), str(burst)], name="launch_count")
        self.ready(p)
        done = kv(p.wait_line("DONE"))
        launched = int(done["launched"])
        time.sleep(0.5)
        st = gvmctl.stat(p.pid)
        sub, end = st.get("nr_submitted_kernels", -1), st.get("nr_ended_kernels", -1)
        ok = launched - burst <= sub <= launched and end >= sub - burst
        self.record("T6 gcgroup.stat", "PASS" if ok else "FAIL",
                    f"launched {launched}: submitted={sub}, ended={end}, pending={st.get('nr_pending_kernels')}",
                    launched=launched, stat=st)
        self.cleanup()

    # T7 ------------------------------------------------------------------
    def t7_notify(self):
        lst = self.py("notify_listener.py", python=self.a.notify_python)
        self.ready(lst)
        sent = [8 * GiB, 4 * GiB, UNLIMITED]
        for v in sent:
            gvmctl.write(lst.pid, "memory.limit.high", v)
            time.sleep(1)
        got = [int(kv(l)["limit"]) for _, l in lst.matching("NOTICE")]
        ok = got[-len(sent):] == sent
        self.record("T7 notify", "PASS" if ok else "FAIL", f"sent {sent}, received {got}", sent=sent, received=got)
        self.cleanup()

    # T8 ------------------------------------------------------------------
    def t8_overhead(self):
        out = {}
        for shim in (False, True):
            a = self.py("matmul_spin.py", shim=shim)
            a.wait_line("READY")
            time.sleep(2)
            t = time.time(); time.sleep(self.a.window_s)
            r = rate(a, t, time.time())
            a.stop()
            h = self.py("mem_hog.py", "--gib", 8, "--duration", 1, shim=shim)
            fill = float(kv(h.wait_line("FILL"))["s"])
            h.stop()
            out["shim" if shim else "native"] = {"matmul_it_s": r, "fill_8gib_s": fill}
        ratio = out["shim"]["matmul_it_s"] / max(1e-9, out["native"]["matmul_it_s"])
        self.record("T8 overhead", "PASS" if ratio >= 0.97 else "WARN",
                    f"matmul shim/native = {ratio:.3f}; 8 GiB alloc+first-touch: native "
                    f"{out['native']['fill_8gib_s']:.2f}s vs shim {out['shim']['fill_8gib_s']:.2f}s", **out)
        self.cleanup()

    # T9 ------------------------------------------------------------------
    def t9_containment(self):
        v = self.py("matmul_spin.py")
        self.ready(v)
        time.sleep(2)
        t = time.time(); time.sleep(self.a.window_s / 2); before = rate(v, t, time.time())
        f = self.spawn([str(BIN / "fault"), "1"], name="fault")
        fl = f.wait_line("FAULTED", timeout=60)
        f.p.wait(30)
        time.sleep(1)
        t = time.time(); time.sleep(self.a.window_s / 2); after = rate(v, t, time.time())
        alive = v.p.poll() is None
        xid = subprocess.run("dmesg | grep -i xid | tail -3", shell=True, capture_output=True, text=True).stdout.strip()
        ok = alive and after >= 0.5 * before
        self.record("T9 containment", "PASS" if ok else "FAIL",
                    f"fault process: '{fl}', exit={f.p.returncode}; victim alive={alive}, "
                    f"rate before {before:.0f} / after {after:.0f} it/s", xid=xid)
        self.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gvm-root", required=True, help="easonycliu/gvm checkout (has gvm-cuda-driver/install)")
    ap.add_argument("--python", required=True, help="python with torch (e.g. venv/DiffusionVenv/bin/python)")
    ap.add_argument("--notify-python", help="python with gvm_notify (e.g. venv/VllmACVenv/bin/python)")
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--only", nargs="*", help="subset, e.g. T1 T5")
    ap.add_argument("--hog-gib", type=float, default=4.0)
    ap.add_argument("--protected-gib", type=float, default=6.0)
    ap.add_argument("--pressure-s", type=float, default=20.0)
    ap.add_argument("--window-s", type=float, default=8.0)
    ap.add_argument("--freeze-s", type=float, default=3.0)
    ap.add_argument("--sweep-wait", type=float, default=1.0)
    ap.add_argument("--launches", type=int, default=100000)
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("run as root (debugfs writes): sudo -E python3 run_phase2.py ...")
    args.notify_python = args.notify_python or args.python

    r = Runner(args)
    tests = [("T0", r.t0_env), ("T1", r.t1_t2_memory), ("T3", r.t3_limit_low), ("T4", r.t4_timeslice),
             ("T5", r.t5_freeze), ("T6", r.t6_stat), ("T7", r.t7_notify), ("T8", r.t8_overhead),
             ("T9", r.t9_containment)]
    for tid, fn in tests:
        if args.only and tid not in args.only and not (tid == "T1" and "T2" in args.only):
            continue
        try:
            fn()
        except Exception as e:  # keep going; a broken mechanism shouldn't hide the others
            r.record(tid, "ERR", f"{type(e).__name__}: {e}")
        finally:
            r.cleanup()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_report.json").write_text(json.dumps(r.results, indent=2, default=str))
    lines = ["| Test | Status | Summary |", "|---|---|---|"]
    lines += [f"| {x['test']} | {x['status']} | {x['summary']} |" for x in r.results]
    (out / "phase2_report.md").write_text("# Phase 2 mechanism probes\n\n" + "\n".join(lines) + "\n")
    print(f"\nReport: {out / 'phase2_report.md'}")
    sys.exit(0 if all(x["status"] in ("PASS", "INFO", "WARN") for x in r.results) else 1)


if __name__ == "__main__":
    main()

# Every 15 s: per GPU process, GVM's memory.current and memory.swap.current (bytes) -> ~/memlog.csv
import subprocess, time, os
out = open(os.path.expanduser("~/memlog.csv"), "a")
def rd(p, f):
    r = subprocess.run(["sudo", "cat", f"/sys/kernel/debug/nvidia-uvm/processes/{p}/0/{f}"], capture_output=True, text=True)
    return r.stdout.strip() or "NA"
while True:
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    driver = open("/sys/module/nvidia_uvm/srcversion").read().strip() if os.path.exists("/sys/module/nvidia_uvm/srcversion") else "NA"
    for line in q.strip().splitlines():
        try:
            pid, name = [x.strip() for x in line.split(",", 1)]
        except ValueError:
            continue
        out.write(f"{time.time():.0f},{driver},{pid},{name.split('/')[-1]},{rd(pid,'memory.current')},{rd(pid,'memory.swap.current')},{rd(pid,'memory.limit.high')}\n")
    out.flush()
    time.sleep(15)
